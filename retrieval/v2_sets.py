"""Exact probability that an unordered top-three sample covers a complete reference."""
from typing import NamedTuple

import torch


class _Sets(NamedTuple):
    rows: torch.Tensor
    valid: torch.Tensor
    owner: torch.Tensor
    triples: torch.Tensor
    count: int


def prepare_sets(rows, device="cpu"):
    """Compile positive triples once per batch, preserving annotation boundaries."""
    active, sizes, owner, triples = [], [], [], []
    count = 0
    for row_id, row in enumerate(rows):
        n = len(row["y"])
        groups = {tuple(sorted(map(int, group))) for group in row["groups"]}
        if not groups:
            continue
        for g in groups:
            if len(g) not in (2, 3) or len(set(g)) != len(g) or g[0] < 0 or g[-1] >= n:
                raise ValueError("Expected two or three distinct in-range paragraph indices")
        count += 1
        if n <= 3:
            # Taking every paragraph succeeds with probability one.
            continue
        success = set()
        for g in groups:
            if len(g) == 3:
                success.add(g)
            else:
                success.update(tuple(sorted((*g, i))) for i in range(n) if i not in g)
        # A triple can cover several references. Its event counts only once.
        owner.extend([len(active)] * len(success))
        triples.extend(sorted(success))
        active.append(row_id)
        sizes.append(n)
    if not active:
        return None
    def ids(values):
        return torch.tensor(values, dtype=torch.long, device=device)
    valid = torch.arange(max(sizes), device=device)[None, :] < ids(sizes)[:, None]
    return _Sets(ids(active), valid, ids(owner), ids(triples), count)


def _partition(scores):
    """Compute sum of exp(triple score - best triple score) in linear time.

    Separate the two largest logits a, b and scale the remaining weights by
    the third largest logit c. Triples then contain both, one or neither of
    a and b. Prefix sums enumerate each combination once without subtraction.
    All exponents are nonpositive and the largest triple has weight one.
    """
    peaks, idx = scores.topk(3, dim=1)
    c = peaks[:, 2:]
    w = (scores - c).scatter(1, idx[:, :2], -torch.inf).exp()
    pairs = w[:, :-1].cumsum(1) * w[:, 1:]
    triples = pairs[:, :-1].cumsum(1) * w[:, 2:]
    u, v = (c - peaks[:, :2]).exp().unbind(1)
    total = w.sum(1) + (u + v) * pairs.sum(1) + (u * v) * triples.sum(1)
    return total, peaks


def set_loss(logits, metadata):
    """Mean negative log success probability in nats over eligible questions.

    A three-element subset S has weight exp(sum(logit[i] for i in S)).
    Singleton-only questions have no auxiliary term. Padded scores are ignored.
    """
    if metadata is None:
        return logits[:, :0].sum()
    rows, valid, owner, triples, count = metadata
    scores = logits[rows, :valid.size(1)].double().masked_fill(~valid, -torch.inf)
    total, peaks = _partition(scores)
    # A separate log-sum-exp per question keeps gradients finite even if all
    # successful triples are far below the highest-scoring triple.
    chosen = scores[owner[:, None], triples].sort(dim=1, descending=True).values
    log_mass = (chosen - peaks[owner]).sum(1)
    shift = torch.full_like(total, -torch.inf)
    shift.scatter_reduce_(0, owner, log_mass.detach(), reduce="amax")
    summed = torch.zeros_like(total).scatter_add_(0, owner, (log_mass - shift[owner]).exp())
    loss = (total.log() - shift - summed.log()).sum() / count
    return loss.to(logits.dtype)
