"""Exact negative log probability of a complete support set in four draws."""
from typing import NamedTuple

import torch


class _Sets(NamedTuple):
    valid: torch.Tensor
    gold: torch.Tensor
    extras: torch.Tensor


def prepare_sets(rows, device="cpu"):
    """Compile the single support set per MuSiQue question once per batch."""
    if not rows:
        return None
    sizes = [len(row["y"]) for row in rows]
    width = max(sizes)
    labels = []
    for row, n in zip(rows, sizes):
        groups = row["groups"]
        if len(groups) != 1 or not 1 <= len(groups[0]) <= 4:
            raise ValueError("Expected exactly one support set with 1 to 4 paragraphs")
        support = set(map(int, groups[0]))
        if len(support) != len(groups[0]) or min(support) < 0 or max(support) >= n:
            raise ValueError("Support indices must be distinct and in range")
        if any(y != int(i in support) for i, y in enumerate(row["y"])):
            raise ValueError("Support indices disagree with binary paragraph labels")
        labels.append([i in support for i in range(width)])
    lengths = torch.tensor(sizes, device=device)
    valid = torch.arange(width, device=device)[None, :] < lengths[:, None]
    gold = torch.tensor(labels, dtype=torch.bool, device=device)
    return _Sets(valid, gold, lengths.clamp_max(4) - gold.sum(1))


def _log_partitions(scores):
    """Return log elementary symmetric sums for orders 0 through 4.

    Put the four largest scores first. For a subset enumerated in this
    order its j-th score cannot exceed the j-th largest score. Subtracting
    that peak before exponentiation keeps every factor in [0, 1] and the
    best subset at unit weight. Prefix sums count each subset exactly once.
    Unavailable orders have a finite placeholder and are never selected.
    """
    peaks, indices = scores.topk(4, dim=1)
    ordered = torch.cat((peaks, scores.scatter(1, indices, -torch.inf)), dim=1)
    shifts = peaks.masked_fill(~peaks.isfinite(), 0.)
    terms = [torch.zeros_like(peaks[:, 0])]
    prefix = None
    for j in range(4):
        weights = (ordered[:, j:] - shifts[:, j:j+1]).exp()
        if prefix is not None:
            weights = weights * prefix[:, :-1]
        prefix = weights.cumsum(1)
        # For a nonexistent order the mass is zero. Avoid log(0) in backward.
        terms.append(prefix[:, -1].masked_fill(~peaks[:, j].isfinite(), 1.).log())
    return torch.stack(terms, 1) + torch.nn.functional.pad(shifts.cumsum(1), (1, 0))


def set_loss(logits, metadata):
    """Average -log P(G subset S) for unordered S weighted by exp(sum scores).

    The numerator is the product of the gold weights times the order
    4-|G| symmetric sum of the remaining candidates. For short documents
    retrieving every valid paragraph makes the loss and gradient zero.
    """
    if metadata is None or metadata.valid.size(1) <= 4:
        return logits[:, :0].sum()
    valid, gold, extras = metadata
    scores = logits[:, :valid.size(1)].masked_fill(~valid, -torch.inf)
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    scores = scores - scores.detach().amax(dim=1, keepdim=True)
    both = torch.cat((scores, scores.masked_fill(gold, -torch.inf)), 0)
    total, remaining = _log_partitions(both).chunk(2, dim=0)
    gold_sum = scores.masked_fill(~gold, 0.).sum(1)
    numerator = gold_sum + remaining.gather(1, extras[:, None]).squeeze(1)
    return (total[:, 4] - numerator).masked_fill(valid.sum(1) <= 4, 0.).mean()
