"""Supervised paragraph ranking. Run from this directory, see README.md."""
from pathlib import Path
import argparse
import json
import platform
import random
import time
import numpy as np
import torch
from torch import nn
import sklearn
from data import prepare

SEEDS = [42, 73, 101, 151, 211]
MODES = ['self', 'knn', 'local', 'section', 'dense', 'point']
K = 3
EPOCHS = 6


def adaptive_edges(z, mask):
    """Choose a per-source prefix of up to K neighbors by relative distance gaps.

    With sorted eligible distances d1,...,d(K+1), choose the earliest largest
    positive (d[j+1]-d[j])/d[j+1]. Zero denominators yield no gap. If no
    positive gap exists, use all available neighbors up to K. Equal distances
    are ordered by paragraph index. The mask marks actual edges, including
    zero eligible edges for singletons and padded sources.
    """
    n = mask.shape[1]
    d = torch.cdist(z.float(), z.float(), compute_mode='donot_use_mm_for_euclid_dist')
    invalid = ~mask[:, None, :] | torch.eye(n, dtype=torch.bool, device=z.device)[None]
    d.masked_fill_(invalid, torch.inf)
    dist, idx = d.sort(dim=-1, stable=True)
    width = min(K, n)
    idx = idx[..., :width].contiguous()
    live = dist[..., :width].isfinite() & mask[..., None]
    if n == 1:
        return idx, live
    near, far = dist[..., :K], dist[..., 1:K+1]
    near = near[..., :far.shape[-1]]
    usable = far.isfinite() & (far > 0)
    gap = torch.where(usable, (far-near)/far, 0.)
    best, cut = gap.max(dim=-1, keepdim=True)
    rank = torch.arange(width, device=z.device)
    return idx, live & ((best == 0) | (rank <= cut))


def edges(z, mask, section, mode):
    """Directed paragraph edges. Prefer earlier candidates for positional ties."""
    if mode == 'adaptive':
        return adaptive_edges(z, mask)
    b, n = mask.shape
    pos = torch.arange(n, device=z.device)
    dist = (pos[:, None] - pos[None, :]).abs()
    if mode == 'knn':
        d = torch.cdist(z.float(), z.float(), compute_mode='donot_use_mm_for_euclid_dist')
    else:
        d = (dist * (n + 1) + pos).float()[None].expand(b, n, n)
        if mode == 'section':
            d = d + (section[:, :, None] != section[:, None, :]) * float((n + 1)**2)
    d = d.masked_fill((dist == 0)[None] | ~mask[:, None, :], torch.inf)
    values, idx = d.topk(min(K, n), dim=-1, largest=False)
    return idx, values.isfinite() & mask[:, :, None]


def rewire(idx, valid, mask, rng):
    """Preserve each source outdegree and counts at gaps 1, 2-3, 4-7, 8-15, ..."""
    new = idx.clone()
    for b, n in enumerate(mask.sum(1).tolist()):
        positions = np.arange(n)
        for i, row in enumerate(idx[b, :n].tolist()):
            used = {i}
            for j, target in enumerate(row[:min(K, n-1)]):
                gap = abs(i-target)
                lo = 1 << (gap.bit_length()-1)
                options = [k for k in range(max(0,i-2*lo+1), min(n,i+2*lo))
                           if abs(k-i) >= lo and k not in used]
                t = rng.choice(options)
                new[b, i, j] = t
                used.add(t)
    return new


def pool(z, idx, valid):
    batch = torch.arange(z.size(0), device=z.device)[:, None, None]
    vals = z[batch, idx].masked_fill(~valid[..., None], 0.)
    counts = valid.sum(-1, keepdim=True)
    return torch.where(counts > 0, vals.sum(2) / counts.clamp_min(1), z)


class Ranker(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.input = nn.Sequential(nn.Linear(10, 32), nn.GELU())
        self.read = nn.Linear(32, 1)
        if mode != 'point':
            self.attn = nn.MultiheadAttention(32, 4, batch_first=True)
            self.norm1 = nn.LayerNorm(32)
            self.ff = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
            self.norm2 = nn.LayerNorm(32)
        if mode not in ('point', 'dense'):
            self.project = nn.Linear(32, 16)
            self.lift = nn.Sequential(nn.Linear(16, 32), nn.LayerNorm(32), nn.ReLU())
            self.gate = nn.Sequential(nn.Linear(64, 32), nn.Sigmoid())

    def reset_degree_stats(self):
        """Start a fresh optional histogram for adaptive inference on one split."""
        self._degree_counts = [0] * (K+1)

    def degree_stats(self):
        """Return an independent, JSON-ready snapshot pooled over valid nodes."""
        counts = list(getattr(self, '_degree_counts', [0] * (K+1)))
        nodes = sum(counts)
        total = sum(k*n for k,n in enumerate(counts))
        return dict(nodes=nodes, edges=total, mean_degree=total/max(1,nodes),
                    degree_counts=counts)

    def forward(self, features, mask, sections, replace=None, rng=None):
        h = self.input(features)
        if self.mode != 'point':
            c = self.attn(h, h, h, key_padding_mask=~mask, need_weights=False)[0]
            if self.mode != 'dense':
                z = self.project(h)
                route = replace or self.mode
                if route != 'self':
                    with torch.no_grad():
                        idx, live = edges(z, mask, sections, 'knn' if route == 'rewire' else route)
                        if route == 'adaptive' and not self.training and hasattr(self, '_degree_counts'):
                            counts = torch.bincount(live.sum(-1)[mask], minlength=K+1).tolist()
                            self._degree_counts = [x+y for x,y in zip(self._degree_counts, counts)]
                        if route == 'rewire':
                            idx = rewire(idx, live, mask, rng)
                    z = pool(z, idx, live)
                aux = self.lift(z)
                gate = self.gate(torch.cat([c, aux], -1))
                c = gate * c + (1 - gate) * aux
            h = self.norm1(h + c)
            h = self.norm2(h + self.ff(h))
        return self.read(h).squeeze(-1).masked_fill(~mask, -1e8)


def batches(rows, batch=32):
    # Fixed, length-sorted groups. Training permutes groups each epoch.
    out = []
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for start in range(0, len(order), batch):
        ids = order[start:start+batch]
        def pad(col, fill=0):
            return nn.utils.rnn.pad_sequence([torch.from_numpy(rows[i][col]) for i in ids],
                                              batch_first=True, padding_value=fill)
        sec = pad(6, -1)
        out.append((ids, pad(0), pad(1), sec >= 0, sec, pad(5)))
    return out


def fit(mode, seed, train):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Ranker(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for _ in range(EPOCHS):
        for _, x, target, mask, sec, _ in rng.sample(train, len(train)):
            logits = model(x, mask, sec)
            loss = -(logits.log_softmax(-1) * target).sum(1) / target.sum(1)
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    return model.eval()


def metrics(rows, predictions, extended=False):
    if len(rows)!=len(predictions) or not rows:
        raise ValueError("Missing scores or empty split")
    scores, choices = [], []
    for row, p in zip(rows, predictions):
        gold = row[1]
        g = int(gold.sum())
        if g < 1 or np.shape(p) != gold.shape or not np.isfinite(p).all():
            raise ValueError("Invalid scores or targets")
        order = np.random.default_rng(42).permutation(len(gold))
        rank = order[np.argsort(-p[order], kind='stable')]
        top = rank[:3]
        tp = gold[top].sum()
        scores.append([2*tp/(g+len(top)), tp/g, tp==g, tp>0,
                       1/(np.flatnonzero(gold[rank])[0]+1)])
        if extended:
            rel=gold[rank].astype(float)
            weights=1/np.log2(np.arange(min(10,len(rank)))+2.)
            dcg=rel[:10]@weights
            ideal=weights[:min(10,g)].sum()
            rr=scores[-1][4]
            scores[-1].extend([rel[0],min(1.,dcg/ideal),rel[:5].sum()/g,
                               rr if rr>=.1 else 0.,float(rel[:5].any()),float(rel[:10].any())])
        choices.append(sorted(top.tolist()))
    return np.array(scores, dtype=float), choices


@torch.inference_mode()
def predict(net, groups, rows, replace=None, shuffle=False, seed=42, extended=False):
    predictions = [None]*len(rows)
    rng = random.Random(seed)
    for ids, x, _, mask, sec, swapped in groups:
        result = net(swapped if shuffle else x, mask, sec, replace, rng).numpy()
        for j, i in enumerate(ids):
            predictions[i] = result[j, :len(rows[i][1])]
    return metrics(rows, predictions,extended=extended)


def run(data, coverage, out, seeds=SEEDS, extended_scores=None):
    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    info = dict(coverage=coverage, python=platform.python_version(), torch=str(torch.__version__),
                sklearn=sklearn.__version__, numpy=np.__version__, epochs=EPOCHS, seeds=seeds,
                k=K, parameters={})
    start = time.perf_counter()
    groups = {key: batches(rows) for key, rows in data.items()}
    splits = [s for s in data if s != 'train']
    for split in splits:
        rows = data[split]
        meta = [[pid, n, partial, y.sum(), len(y), len(set(sec[y==1]))]
                for _, y, pid, n, partial, _, sec in rows]
        arrays = {'meta': np.array(meta, dtype=np.int64)}
        for label, idx in [('tfidf', 0), ('bm25', 1)]:
            arrays[label] = metrics(rows, [r[0][:, idx] for r in rows])[0]
        np.savez_compressed(out / f'{split}.npz', **arrays)
    for seed in seeds:
        for mode in MODES:
            net = fit(mode, seed, groups['train'])
            info['parameters'][mode] = sum(p.numel() for p in net.parameters())
            for split in splits:
                args = (net, groups[split], data[split])
                score, top = predict(*args,extended=True)
                if extended_scores is not None:
                    extended_scores[split]['paper_'+mode][seed]=score
                score=score[:,:5]
                arrays = {mode: score}
                if mode == 'knn':
                    for intervention in ('self', 'local', 'section', 'rewire', 'shuffle'):
                        z, choices = predict(*args, replace=None if intervention=='shuffle' else intervention,
                                            shuffle=intervention=='shuffle', seed=seed)
                        arrays[intervention + '_swap'] = z
                        arrays[intervention + '_changed'] = np.array([a != b for a, b in zip(top, choices)])
                np.savez_compressed(out / f'{split}-{mode}-{seed}.npz', **arrays)
                print(seed, mode, split, np.round(score.mean(0), 5), int(time.perf_counter()-start), flush=True)
            info['seconds'] = round(time.perf_counter()-start, 2)
            (out/'run.json').write_text(json.dumps(info, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', default='cache')
    p.add_argument('--out', default='run')
    p.add_argument('--test', action='store_true')
    a = p.parse_args()
    splits = ['train', 'validation'] + (['test'] if a.test else [])
    run(*prepare(a.cache, splits), a.out)
