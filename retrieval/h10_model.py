"""One-step evidence routing with a shared order and source-specific strength.

All three arms use the original TAN-1 reader, graph, sender and H5 objective.
Temperature scales the relevance-weighted destination scores before both the
edge loss and the transition softmax. A single positive scalar per source
preserves the order of all shared destinations, including ties.
"""
import math

import torch
from torch import nn

import h5_model as h5
from h8_run import Weighted


class _ZeroLinear(nn.Linear):
    """Initialize as the identity temperature without consuming any RNG draws."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)


class Temperature(Weighted):
    def __init__(self, dim):
        super().__init__(dim)
        self.variant = "temperature"
        self.temp_head = _ZeroLinear(13, 1)

    def source_temperature(self, x, base, mask):
        """T in [1/4, 4]. Only fixed node features and detached relevance enter."""
        b = base.detach().masked_fill(~mask, -1e8)
        rel = (b - b.amax(1, keepdim=True)).clamp(-8., 0.) / 4.
        features = torch.cat((x.detach(), rel.unsqueeze(-1)), dim=-1)
        z = self.temp_head(features.masked_fill(~mask[..., None], 0.)).squeeze(-1)
        return torch.exp(math.log(4.) * torch.tanh(z.float())).masked_fill(~mask, 1.)

    def forward(self, x, q, p, mask, topic, destinations, attributes):
        # Reuse the exact trained control. Replace its transition and one-step
        # score, starting from base again so the update is applied only once.
        out = super().forward(x, q, p, mask, topic, destinations, attributes)
        tau = self.source_temperature(x, out["base"], mask)
        shared = out["edge_logits"]
        edge = shared / tau.unsqueeze(-1)
        weights = h5.masked_prob(edge, out["live"])
        idx = destinations.clamp(0, mask.size(1) - 1)
        logits, _ = h5.transfer(out["base"], mask, idx, weights, 1)
        out.update(temperature=tau, shared=shared, edge_logits=edge,
                   weights=weights, logits=logits)
        return out


def ranker(dim, mode):
    if mode == "tan":
        return h5.Ranker(dim, "learned1")
    if mode == "weighted":
        return Weighted(dim)
    if mode == "temperature":
        return Temperature(dim)
    raise ValueError(mode)
