"""Training-only Phase 3 objectives for two-support candidate pools.

No type, teacher score, or target is required by the inference network.
Call sampler on the current fitting split only, before forming minibatches.
"""
import numpy as np
import torch
import torch.nn.functional as F

import p2_net

MODES = ("control", "hard", "distill", "revised")
MARGIN = 0.5
TEMP = 2.
HARD_WEIGHT = 0.25
DISTILL_WEIGHT = 0.35
CAP = 5
MASK_THRESHOLD = -5.e7  # Phase 2 and the teacher use -1e8 for invalid scores.


def sampler(types, seed):
    """Mix empirical and square-root type frequencies equally at fixed size.

    A row occurs at most five times. Use every row once whenever the class
    quota permits, then shuffle each repeat independently. Pool quotas left
    by capped classes go back to types that would otherwise be downsampled.
    """
    t = np.asarray(types)
    if t.ndim != 1 or not len(t):
        raise ValueError("Expected a nonempty vector of fitting types")
    _, cls, count = np.unique(t, return_inverse=True, return_counts=True)
    cls = cls.reshape(-1)
    delta = .5*(len(t)*np.sqrt(count)/np.sqrt(count).sum() - count)
    gains = np.minimum(np.maximum(delta, 0.), (CAP-1)*count)
    losses = np.maximum(-delta, 0.)
    if losses.sum():
        losses *= gains.sum()/losses.sum()
    quota = count + gains - losses
    n = np.floor(quota).astype(np.int64)
    n[np.argsort(-(quota-n), kind="stable")[:len(t)-int(n.sum())]] += 1
    if n.sum() != len(t) or (n > CAP*count).any() or (n < 1).any():
        raise ValueError("Invalid type quota")
    rng = np.random.default_rng(seed)
    blocks = []
    for k, size in enumerate(n):
        ids = np.flatnonzero(cls == k)
        for off in range(0, size, len(ids)):
            blocks.append(rng.permutation(ids)[:size-off])
    return rng.permutation(np.concatenate(blocks)).astype(np.int64, copy=False)


def extras(out, y, teacher, mode):
    """Mine one wrong partner and distill soft targets in both gold directions.

    Inputs follow the same exactly-two-gold convention as p2_net.pair_losses.
    A missing or incomplete teacher row receives no distillation weight. Hard
    mining always uses the student mask, independent of teacher availability.
    """
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return out["conditional"].new_zeros(())
    c = out["conditional"]
    if c.shape != (len(y), y.size(1), y.size(1)):
        raise ValueError("Expected conditional logits [batch, pool, pool]")
    anchors = y.float().topk(2, dim=1).indices
    rows = torch.arange(len(y), device=y.device)[:, None]
    s = c[rows, anchors].float()
    cols = torch.arange(y.size(1), device=y.device)
    valid = (s > MASK_THRESHOLD) & (cols != anchors[..., None])
    total = s.new_zeros(())
    if mode in ("hard", "revised"):
        positive = s.gather(2, anchors.flip(1).unsqueeze(-1)).squeeze(-1)
        wrong = valid & ~y.bool()[:, None, :]
        hardest = s.masked_fill(~wrong, -1.e8).amax(-1)
        penalty = F.softplus(MARGIN + hardest - positive)
        total = total + HARD_WEIGHT * (8.*torch.tanh(penalty/8.)).mean()
    if mode in ("distill", "revised"):
        if teacher is None or teacher.shape != c.shape:
            raise ValueError("Expected detached teacher logits with student shape")
        t = teacher.detach()[rows, anchors].float()
        present = torch.isfinite(t) & (t > MASK_THRESHOLD)
        good = (present | ~valid).all(-1) & valid.any(-1)
        mask = valid & good[..., None]
        logp = F.log_softmax((t/TEMP).masked_fill(~mask, -1.e8), dim=-1)
        logq = F.log_softmax((s/TEMP).masked_fill(~mask, -1.e8), dim=-1)
        # The cap limits the influence of a confidently wrong teacher.
        kl = ((logp-logq)*logp.exp()).sum(-1).clamp_min(0.)*TEMP**2
        bounded = 4.*torch.tanh(kl/4.)
        total = total + DISTILL_WEIGHT * (bounded*good).sum()/good.sum().clamp_min(1)
    return total


def loss(out, y, aux, groups, edge_aux, teacher, mode):
    """Preserve the exact Phase 2 objective in the control arm."""
    original = p2_net.loss(out, y, aux, groups, edge_aux)
    if mode == "control":
        return original
    return original + extras(out, y, teacher, mode)
