"""Fixed-budget adaptation of ParaSet (Song & Lee, arXiv:2607.05712v2).

Implements §§3.1–3.3 and Appendices A–C on the supplied frozen q/p embeddings.
The caller supplies the whole H3 candidate pool. We select the best beam member
at exactly min(budget, pool size), instead of comparing depths or using SetCE.
No passage cross-encoder, reader, metadata or lexical features enter this model.

Implementation choices where the paper does not specify details are eight
heads, pre-normalized embeddings, residual GELU feed-forward block, bounded
perturbations sampled once per fit, and the H3 six-epoch training schedule.
QASPER uses one sampled clean reference per question or one of the union
positives as a singleton when no clean group is available. Other known
positives are always excluded from the distractors.
"""
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


BUDGET = {"qasper": 3, "musique": 4}
ADJACENT = {"qasper": 0.2, "musique": 0.8}
LR, MARGIN, BEAM = 1e-5, 0.1, 2


class ParaSet(nn.Module):
    """One attention layer, computing only the CLS output (Figure 2)."""

    def __init__(self, dim, heads=8):
        super().__init__()
        if dim % heads:
            raise ValueError("Embedding width must be divisible by the number of heads")
        self.heads = heads
        self.cls = nn.Parameter(torch.randn(dim) / math.sqrt(dim))
        self.query = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim),
                                nn.GELU(), nn.Linear(2 * dim, dim))
        self.readout = nn.Linear(dim, 1, bias=False)

    def cache(self, q, p):
        """Cache [batch, query plus passages, head, ...] before subset selection."""
        x = self.norm(torch.cat((q[:, None], p), dim=1))
        keys, values = self.kv(x).unflatten(-1, (2, self.heads, -1)).unbind(2)
        query = self.query(self.norm(self.cls)).reshape(self.heads, -1)
        logits = (keys * query).sum(-1) / math.sqrt(query.size(-1))
        return logits, values

    def score(self, cache, sets):
        """Score [batch, sets, members] passage IDs. -1 is padding."""
        logits, values = cache
        # Index zero is always the query. Ignore all padding in the softmax.
        ix = F.pad(sets + 1, (1, 0))
        mask = F.pad(sets < 0, (1, 0), value=False)
        row = torch.arange(len(sets), device=sets.device)[:, None, None]
        weights = logits[row, ix].masked_fill(mask[..., None], -torch.inf).softmax(2)
        hidden = (weights[..., None] * values[row, ix]).sum(2).flatten(-2)
        hidden = self.out(hidden) + self.cls
        return self.readout(hidden + self.ff(hidden)).squeeze(-1)


def contrasts(gold, distractors, rng):
    """Generate distinct additions, deletions and substitutions (Appendix A)."""
    gold = tuple(sorted(gold))
    pool = {gold: None}
    negatives = rng.sample(distractors, min(4, len(distractors)))
    for d in negatives:
        pool[tuple(sorted((*gold, d)))] = None
    for j in range(len(gold)):
        shorter = gold[:j] + gold[j + 1:]
        if shorter:
            pool[shorter] = None
        if negatives:
            pool[tuple(sorted((*shorter, negatives[j % len(negatives)])))] = None
    if negatives:
        pool[tuple(sorted(negatives[:len(gold)]))] = None
    return list(pool)


def levels(sets):
    """Assign consecutive ranks by recall then precision, with level 0 best."""
    gold = set(sets[0])
    keys = []
    for group in sets:
        hits = len(gold.intersection(group))
        keys.append((hits, hits / len(group)))
    order = {key: i for i, key in enumerate(sorted(set(keys), reverse=True))}
    return [order[key] for key in keys]


def ranking_loss(scores, ranks, adjacent, margin=MARGIN):
    """Sum gold-vs-all and adjacent-level hinges per query. Rank -1 is padding."""
    valid = ranks >= 0
    coarse = F.relu(margin - scores[:, :1] + scores)
    fine = F.relu(margin - scores[:, :, None] + scores[:, None, :])
    neighbors = valid[:, :, None] & (ranks[:, None, :] == ranks[:, :, None] + 1)
    return ((coarse * (ranks > 0)).sum(1) + adjacent * (fine * neighbors).sum((1, 2))).mean()


def _inputs(rows, device):
    q = torch.stack([torch.as_tensor(r["q"]) for r in rows])
    p = nn.utils.rnn.pad_sequence([torch.as_tensor(r["p"]) for r in rows], batch_first=True)
    if q.ndim != 2 or p.ndim != 3 or p.size(-1) != q.size(-1):
        raise ValueError("Expected q [D] and p [N,D] per query")
    return q.to(device, torch.float32), p.to(device, torch.float32)


def _reference(row, rng):
    y = np.asarray(row["y"])
    if y.shape != (len(row["p"]),) or not np.isin(y, (0, 1)).all() or not y.any():
        raise ValueError("Expected binary training labels with positive evidence")
    groups = row.get("groups")
    if groups:
        gold = tuple(map(int, rng.choice(groups)))
        if (not gold or len(set(gold)) != len(gold) or min(gold) < 0
                or max(gold) >= len(y) or not y[list(gold)].all()):
            raise ValueError("Invalid training reference")
    else:
        gold = (rng.choice(np.flatnonzero(y).tolist()),)
    return gold, np.flatnonzero(y == 0).tolist()


def _training_batch(rows, rng, device):
    q, p = _inputs(rows, device)
    labels = [_reference(r, rng) for r in rows]
    groups = []
    # Append a different question's gold set and a random subset of its pool.
    # Skip identical queries and protect shared evidence, including duplicate
    # texts represented by the same frozen embedding in two candidate pools.
    donors = []
    for i, (gold, distractors) in enumerate(labels):
        sets = contrasts(gold, distractors, rng)
        donor = []
        if len(rows) > 1:
            j = (i + rng.randrange(1, len(rows))) % len(rows)
            other = rows[j]
            if not np.array_equal(rows[i]["q"], other["q"]):
                known = np.asarray(rows[i]["p"])[np.flatnonzero(rows[i]["y"])]
                other_p = np.asarray(other["p"])
                other_gold = labels[j][0]
                subset = rng.sample(range(len(other_p)), min(len(gold), len(other_p)))
                for candidate in (other_gold, subset):
                    x = other_p[list(candidate)]
                    if (x[:, None] == known[None]).all(-1).any():
                        continue
                    offset = p.size(1) + len(donor)
                    sets.append(tuple(range(offset, offset + len(x))))
                    donor.extend(x)
        donors.append(torch.as_tensor(np.asarray(donor).reshape(-1, p.size(-1))))
        groups.append(sets)
    donor_p = nn.utils.rnn.pad_sequence(donors, batch_first=True)
    p = torch.cat((p, donor_p.to(device, p.dtype)), dim=1)
    count = max(map(len, groups))
    width = max(len(s) for sets in groups for s in sets)
    sets_np = np.full((len(rows), count, width), -1, dtype=np.int64)
    ranks = np.full((len(rows), count), -1, dtype=np.int64)
    for i, sets in enumerate(groups):
        ranks[i, :len(sets)] = levels(sets)
        for j, s in enumerate(sets):
            sets_np[i, j, :len(s)] = s
    return q, p, torch.as_tensor(sets_np, device=device), torch.as_tensor(ranks, device=device)


def train(dataset, rows, seed=42, device="cpu", epochs=6, batch_size=64):
    if not rows or epochs < 1 or batch_size < 1:
        raise ValueError("Training requires examples, positive batch size and epochs")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    dim = len(rows[0]["q"])
    model = ParaSet(dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    ordered = rng.sample(rows, len(rows))
    ordered.sort(key=lambda r: len(r["p"]))
    batches = [_training_batch(ordered[i:i + batch_size], rng, device)
               for i in range(0, len(rows), batch_size)]
    history = []
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        rng.shuffle(batches)
        for q, p, sets, ranks in batches:
            optimizer.zero_grad(set_to_none=True)
            scores = model.score(model.cache(q, p), sets)
            loss = ranking_loss(scores, ranks, ADJACENT[dataset])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(q)
        history.append(float(total) / len(rows))
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite ParaSet training loss")
    return model.eval(), history


def _expand(beam, n):
    """Canonicalize before scoring so alternate paths never occupy two slots."""
    return sorted({tuple(sorted((*s, j))) for s in beam for j in range(n) if j not in s})


@torch.inference_mode()
def predict(model, rows, budget, batch_size=64, return_proposals=False):
    """Encode the winning fixed-size set as the first K ranks of a flat vector.

    Within the selected and remaining blocks, break ties by singleton score
    then pool order. These output values encode a ranking, not raw energies.
    Optionally also return up to ten distinct final-depth proposals per query
    as [query, rank, member] local passage IDs, padded with -1.
    """
    if budget < 1 or not rows or any(not len(r["p"]) for r in rows):
        raise ValueError("Expected nonempty pools and a positive budget")
    device = model.cls.device
    output = [None] * len(rows)
    if return_proposals:
        proposals = np.full((len(rows), 10, budget), -1, dtype=np.int32)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["p"]))
    for start in range(0, len(rows), batch_size):
        indices = order[start:start + batch_size]
        batch = [rows[i] for i in indices]
        cache = model.cache(*_inputs(batch, device))
        lengths = [len(r["p"]) for r in batch]
        beams = [[()] for _ in batch]
        for depth in range(1, min(max(lengths), budget) + 1):
            candidates = [_expand(b, n) if n >= depth else []
                          for b, n in zip(beams, lengths)]
            ids = np.full((len(batch), max(map(len, candidates)), depth), -1, dtype=np.int64)
            for j, sets in enumerate(candidates):
                if sets:
                    ids[j, :len(sets)] = sets
            scores = model.score(cache, torch.as_tensor(ids, device=device)).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite ParaSet scores")
            if depth == 1:
                singletons = scores
            for j, sets in enumerate(candidates):
                if sets:
                    best = np.argsort(-scores[j, :len(sets)], kind="stable")
                    beams[j] = [sets[k] for k in best[:BEAM]]
                    if return_proposals and depth == min(budget, lengths[j]):
                        proposals[indices[j], :min(10, len(best)), :depth] = [sets[k] for k in best[:10]]
        for j, i in enumerate(indices):
            n = lengths[j]
            selected = np.zeros(n, dtype=np.int8)
            selected[list(beams[j][0])] = 1
            ranked = np.lexsort((np.arange(n), -singletons[j, :n], -selected))
            output[i] = -np.argsort(ranked).astype(np.float32)
    scores = np.concatenate(output)
    return (scores, proposals) if return_proposals else scores


def fit_and_predict(dataset, train_rows, eval_rows, seed=42, device="cpu", epochs=6):
    """Train using only train_rows and rank eval_rows using q and p alone."""
    model, history = train(dataset, train_rows, seed, device, epochs)
    scores = predict(model, eval_rows, BUDGET[dataset])
    meta = dict(method="ParaSet fixed-budget adaptation (standalone)",
                source="https://arxiv.org/abs/2607.05712v2", dataset=dataset,
                train_queries=len(train_rows), eval_queries=len(eval_rows),
                seed=seed, epochs=epochs, batch_size=64, optimizer="AdamW",
                lr=LR, weight_decay=.01, margin=MARGIN, adjacent=ADJACENT[dataset],
                heads=model.heads, dim=len(model.cls), beam=BEAM, budget=BUDGET[dataset],
                parameters=sum(x.numel() for x in model.parameters()), losses=history,
                scores="negative zero-based ranks, winner first then singleton order",
                setce=False)
    return scores, meta
