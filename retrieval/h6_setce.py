"""Matched-input joint set scoring on MuSiQue, inspired by SetCE.

The contrast groups and two hinge terms follow our implementation of Song &
Lee (https://arxiv.org/abs/2607.05712v2). This is a new *passage-level*
control. It is neither a token cross-encoder nor a reproduction of their
pretrained system. Like TAN it uses one cached, 256-token MiniLM embedding
per passage and the same twelve scalar features, including full-text cues.

Warm up the pool scorer with listwise cross entropy for one epoch. For five
further epochs jointly score perturbed sets as well. At validation enumerate
all four-element subsets. The selector never receives a reference or a gold
cardinality. Other cutoffs use the singleton ordering within the winning set
and then within its complement, not a new search at each cutoff.
"""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from h4_paraset import contrasts, levels, ranking_loss


K, EPOCHS, LR, MARGIN, ADJACENT = 4, 6, .002, .5, .2
SEARCH_BATCH = 32


class SetScorer(nn.Module):
    """Pool self-attention followed by query attention within each proposed set."""

    def __init__(self, dim, hidden=32):
        super().__init__()
        self.heads = 4
        self.semantic = nn.Sequential(nn.Linear(dim, hidden, bias=False), nn.LayerNorm(hidden))
        self.features = nn.Linear(12, hidden)
        self.interact = nn.Linear(2 * hidden, hidden, bias=False)
        self.context = nn.MultiheadAttention(hidden, self.heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(),
                                nn.Linear(2 * hidden, hidden))
        self.norm2 = nn.LayerNorm(hidden)
        self.single = nn.Linear(hidden, 1)
        self.query = nn.Linear(hidden, hidden)
        self.kv = nn.Linear(hidden, 2 * hidden)
        self.read = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1, bias=False))

    def forward(self, x, q, p, mask):
        """Return singleton logits and cached inputs for candidate-set attention."""
        query = self.semantic(q)
        passage = self.semantic(p.masked_fill(~mask[..., None], 0.))
        z = self.interact(torch.cat((passage, passage * query[:, None]), -1))
        h = F.gelu(self.features(x.masked_fill(~mask[..., None], 0.)) + .1 * z)
        a = self.context(h, h, h, key_padding_mask=~mask, need_weights=False)[0]
        h = self.norm1(h + a)
        h = self.norm2(h + self.ff(h))
        single = self.single(h).squeeze(-1).masked_fill(~mask, -1e8)
        k, v = self.kv(h).unflatten(-1, (2, self.heads, -1)).unbind(2)
        query = self.query(query).unflatten(-1, (self.heads, -1))
        attention = (k * query[:, None]).sum(-1) / math.sqrt(k.size(-1))
        return single, attention, v

    def score(self, cache, sets):
        """Evaluate [batch, sets, members] index tuples. Negative indices pad."""
        single, logits, values = cache
        row = torch.arange(len(single), device=single.device)[:, None, None]
        valid = sets >= 0
        idx = sets.clamp_min(0)
        local = logits[row, idx].masked_fill(~valid[..., None], -1e8)
        weights = local.softmax(2).masked_fill(~valid[..., None], 0.)
        joint = (weights[..., None] * values[row, idx]).sum(2).flatten(-2)
        avg = single[row, idx].masked_fill(~valid, 0.).sum(2) / valid.sum(2).clamp_min(1)
        return avg + self.read(joint).squeeze(-1)


def perturbations(y, mask, rng):
    """One seeded draw per query per fit. Exclude all padding from negatives."""
    labels, live = y.detach().cpu().numpy(), mask.cpu().numpy()
    counts = labels.sum(1)
    if (not np.isin(labels, (0, 1)).all() or labels[~live].any()
            or np.any((counts < 1) | (counts > K))):
        raise ValueError("Expected one to four live MuSiQue training supports")
    # Gold, up to 4 additions, K deletions, K substitutions, one negative set.
    sets = np.full((len(y), 6 + 2 * K, K + 1), -1, np.int64)
    ranks = np.full(sets.shape[:2], -1, np.int64)
    for i, (flags, available) in enumerate(zip(labels, live)):
        gold = np.flatnonzero(flags).tolist()
        others = np.flatnonzero(available & (flags == 0)).tolist()
        group = contrasts(gold, others, rng)
        ranks[i, :len(group)] = levels(group)
        for j, s in enumerate(group):
            sets[i, j, :len(s)] = s
    return torch.as_tensor(sets, device=y.device), torch.as_tensor(ranks, device=y.device)


def train_one(train, dim, seed, device, epochs=EPOCHS):
    if not train or epochs < 2:
        raise ValueError("Require at least one warm-up and one joint epoch")
    torch.manual_seed(seed)
    model = SetScorer(dim).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01,
                              fused=True if torch.device(device).type == "cuda" else None)
    rng, sampler = random.Random(seed), random.Random(seed)
    prepared = [(inputs[:4], y, *perturbations(y, inputs[3], sampler))
                for _, inputs, y, *_ in train]
    history = []
    for epoch in range(epochs):
        total, size = torch.zeros((), device=device), 0
        for inputs, y, sets, ranks in rng.sample(prepared, len(prepared)):
            optim.zero_grad(set_to_none=True)
            cache = model(*inputs)
            loss = -((cache[0].log_softmax(1) * y).sum(1) / y.sum(1)).mean()
            if epoch:
                loss = loss + ranking_loss(model.score(cache, sets), ranks, ADJACENT, MARGIN)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            total += loss.detach() * len(y)
            size += len(y)
        history.append(float(total) / size)
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite set scoring loss")
    return model.eval(), history


@torch.inference_mode()
def search(model, x, q, p, mask):
    """Enumerate C(n,4) unique sets per pool and mask any padded extensions."""
    b, n = mask.shape
    if n < K or n > 20 or (mask.sum(1) < K).any():
        raise ValueError("Expected MuSiQue pools of 4 to 20 live candidates")
    candidates = torch.tensor(list(itertools.combinations(range(n), K)), device=x.device)
    cache = model(x, q, p, mask)
    single = cache[0]
    winners = []
    for start in range(0, b, SEARCH_BATCH):
        sl = slice(start, start + SEARCH_BATCH)
        valid = mask[sl][:, candidates].all(-1)
        scores = model.score(tuple(t[sl] for t in cache), candidates.expand(len(valid), -1, -1))
        best = scores.masked_fill(~valid, -torch.inf).max(1)
        if not torch.isfinite(best.values).all():
            raise ValueError("Nonfinite winning set score")
        winners.append(candidates[best.indices])
    selected = torch.zeros_like(mask).scatter_(1, torch.cat(winners), True)
    # Stable singleton ties resolve by the already shuffled pool index.
    order = single.masked_fill(~mask, -torch.inf).argsort(dim=1, descending=True, stable=True)
    blocks = selected.gather(1, order).int().argsort(dim=1, descending=True, stable=True)
    return -order.gather(1, blocks).argsort(1).float(), single


@torch.inference_mode()
def evaluate(model, val, rows):
    """Reassemble scores in original flat order, without inspecting labels."""
    lengths = np.asarray([len(r["p"]) for r in rows], np.int64)
    offsets = lengths.cumsum() - lengths
    result = {name: np.full(lengths.sum(), np.nan, np.float32)
              for name in ("scores", "singletons")}
    seen = set()
    for ids, inputs, *_ in val:
        if len(ids) != len(inputs[3]):
            raise ValueError("Validation batch IDs and inputs disagree")
        mask = inputs[3].cpu().numpy()
        if not np.array_equal(mask, np.arange(mask.shape[1]) < lengths[list(ids), None]):
            raise ValueError("Validation rows and candidate masks disagree")
        predictions = [a.cpu().numpy() for a in search(model, *inputs[:4])]
        for j, i in enumerate(ids):
            start, n = offsets[i], lengths[i]
            if i in seen:
                raise ValueError("Repeated evaluation question")
            seen.add(i)
            for target, arr in zip(result.values(), predictions):
                target[start:start+n] = arr[j, :n]
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Missing or nonfinite outputs")
    return dict(**result, lengths=lengths)


@torch.inference_mode()
def benchmark(model, val):
    """Synchronized wall time for full joint selection from device-resident features.

    The batch is fixed across seeds. Include all subset enumeration and rank
    construction. Exclude tokenization, embedding, host export and validation.
    Report incremental tensor allocation above the resident model and inputs.
    """
    if model.training:
        raise ValueError("Benchmark requires evaluation mode")
    inputs = tuple(v[:SEARCH_BATCH] for v in val[0][1][:4])
    device = inputs[0].device
    gpu = device.type == "cuda"
    for _ in range(3):
        search(model, *inputs)
    if gpu:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(10):
        start = time.perf_counter()
        search(model, *inputs)
        if gpu:
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.)
    peak = torch.cuda.max_memory_allocated(device) - baseline if gpu else None
    return dict(queries=len(inputs[0]), warmup=3, repeats=len(samples),
                median_ms=statistics.median(samples), samples_ms=samples,
                peak_extra_bytes=peak, device=str(device),
                candidates=int(inputs[3].sum()), padded_width=inputs[3].shape[1])


def fit(root, ds, mode, seed, train, val, rows, device):
    """One seed per recoverable job, using h5_run.batches and its file layout."""
    if ds != "musique" or mode != "setce":
        raise ValueError("Joint control is defined only for MuSiQue mode=setce")
    target = Path(root) / ds / "fits" / f"{mode}-{seed}"
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.with_suffix(".json").exists():
        raise FileExistsError("Fit already completed")
    start = time.monotonic()
    model, hist = train_one(train, rows[0]["p"].shape[-1], seed, device)
    trained = time.monotonic()
    result = evaluate(model, val, rows)
    scored = time.monotonic()
    weights, preds = target.with_suffix(".safetensors"), target.with_suffix(".npz")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(weights))
    np.savez_compressed(preds, **result)
    stats = dict(mode=mode, seed=seed, epochs=EPOCHS, losses=hist,
                 benchmark=benchmark(model, val),
                 parameters=sum(p.numel() for p in model.parameters()),
                 fit_seconds=trained-start, eval_seconds=scored-trained,
                 weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                 predictions_sha256=hashlib.sha256(preds.read_bytes()).hexdigest(),
                 method="SetCE-style joint attention over frozen passage representations",
                 encoder_trainable=False, token_limit=256, features=12,
                 train_queries=sum(len(b[0]) for b in train), optimizer="AdamW", lr=LR,
                 clip=1., weight_decay=.01, listwise_warmup_epochs=1, margin=MARGIN,
                 adjacent=ADJACENT, budget=K, search="exhaustive, singletons within blocks",
                 valid_sets=sum(math.comb(int(n), K) for n in result["lengths"]))
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(stats, allow_nan=False), encoding="utf8")
    tmp.replace(target.with_suffix(".json"))
    return stats
