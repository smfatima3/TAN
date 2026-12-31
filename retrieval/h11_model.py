"""Shared destination logits with a model-wide or a question-wide scale.

Only the scope of the positive temperature varies from H10. Keep the learned
edge scores, pooling, edge loss and transfer computation identical.
"""
import math
import torch
from torch import nn
from h10_model import Temperature


class Global(Temperature):
    """Learn one scalar jointly with the ranker. Start at exactly T=1."""

    def __init__(self, dim):
        super().__init__(dim)
        self.variant = "global"
        del self.temp_head
        self.log_scale = nn.Parameter(torch.zeros(()))

    def source_temperature(self, x, base, mask):
        tau = torch.exp(math.log(4.) * torch.tanh(self.log_scale.float()))
        return tau.expand_as(base).masked_fill(~mask, 1.)


class Question(Temperature):
    """Pool the same 13 detached inputs first, then set one scale per pool.

    This is conditioned on the question in its candidate pool, not on the
    question string alone. Excluding padding makes the head length invariant
    to other pools in a batch. No extra encoder or gold features.
    """

    def __init__(self, dim):
        super().__init__(dim)
        self.variant = "question"

    def source_temperature(self, x, base, mask):
        b = base.detach().masked_fill(~mask, -1e8)
        rel = (b - b.amax(1, keepdim=True)).clamp(-8., 0.) / 4.
        features = torch.cat((x.detach(), rel.unsqueeze(-1)), dim=-1)
        pooled = features.masked_fill(~mask[..., None], 0.).sum(1)
        pooled = pooled / mask.sum(1, keepdim=True).clamp_min(1)
        z = self.temp_head(pooled)
        tau = torch.exp(math.log(4.) * torch.tanh(z.float()))
        return tau.expand_as(base).masked_fill(~mask, 1.)


def ranker(dim, mode):
    if mode == "global":
        return Global(dim)
    if mode == "question":
        return Question(dim)
    raise ValueError(mode)
