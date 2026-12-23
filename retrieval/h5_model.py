"""Separate evidence reading from directed, non-backtracking transfer.

The original mixed-neighbor reader stays intact. Every variant receives the
same transfer edges, input features and loss terms. Only depth and the use
of learned transition probabilities change across the four fits.
"""
import torch
from torch import nn

from h3_model import Ranker as MixedReader

MODES = ("learned3", "equal3", "learned1", "equal1")
WIDTH = 6
GAIN = 1.0
DEPTH_WEIGHTS = (.5, .3, .2)
EDGE_CHANNELS = 12


def masked_prob(logits, valid):
    probs = logits.float().masked_fill(~valid, -1e9).softmax(-1)
    return probs.masked_fill(~valid, 0.)


def propagate(posterior, transition, steps=3):
    """Marginals of paths without immediate reversals, O(steps * B * N²).

    State F[i,j] is mass that most recently moved i -> j. At j the previous
    source i is excluded and all permitted transitions are renormalized.
    A path with no onward option terminates, keeping its mass at j.
    """
    if steps not in (1, 3):
        raise ValueError("Expected one or three transitions")
    flow = posterior.unsqueeze(-1) * transition
    stopped = posterior * (transition.sum(-1) == 0)
    visits = [flow.sum(1) + stopped]
    if steps == 3:
        # For every incoming j -> i, the normalizer excludes the reverse i -> j.
        # The bounded head keeps nonzero alternatives well above the threshold.
        denom = transition.sum(-1, keepdim=True) - transition
        dead = denom <= 1e-7
        divisor = denom.masked_fill(dead, 1.)
        for _ in range(2):
            incoming = flow.transpose(1, 2)
            stopped = stopped + incoming.masked_fill(~dead, 0.).sum(-1)
            scaled = incoming.masked_fill(dead, 0.) / divisor
            flow = transition * (scaled.sum(-1, keepdim=True) - scaled).clamp_min(0.)
            visits.append(flow.sum(1) + stopped)
    return visits


def transfer(base, mask, idx, weights, steps):
    n = base.size(1)
    valid = mask[..., None] & mask.gather(1, idx.flatten(1)).reshape_as(idx)
    valid = valid & (idx != torch.arange(n, device=idx.device)[None, :, None])
    transition = base.new_zeros((*base.shape, n)).scatter_add(2, idx, weights.masked_fill(~valid, 0.))
    visits = propagate(masked_prob(base, mask), transition, steps)
    received = visits[0] if steps == 1 else sum(w * v for w, v in zip(DEPTH_WEIGHTS, visits))
    update = torch.log1p(mask.sum(-1, keepdim=True) * received)
    return (base + GAIN * update).masked_fill(~mask, -1e8), visits


class Ranker(nn.Module):
    """Four matched conditions. Neither graph construction nor forward uses gold."""

    def __init__(self, embedding_dim, mode, hidden=32):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.variant = mode
        self.reader = MixedReader(embedding_dim, "mix", hidden)
        # 12 structural attributes, two 12-feature nodes, two directions of
        # the reader's partner scores, and two relative relevance scores.
        self.sender = nn.Sequential(nn.Linear(EDGE_CHANNELS + 28, 32), nn.GELU(),
                                    nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1, bias=False))

    def forward(self, x, q, p, mask, topic, destinations, attributes, diagnostics=False):
        b, n = mask.shape
        if destinations.shape != (b, n, WIDTH) or attributes.shape != (b, n, WIDTH, EDGE_CHANNELS):
            raise ValueError("Unexpected transfer graph shape")
        read = self.reader(x, q, p, mask, topic)
        base = read["logits"]
        idx = destinations.clamp(0, n-1)
        batch = torch.arange(b, device=mask.device)[:, None, None]
        live = ((destinations >= 0) & (destinations < n) & mask[..., None] & mask[batch, idx]
                & (idx != torch.arange(n, device=idx.device)[None, :, None]))
        nodes = x.masked_fill(~mask[..., None], 0.)
        # Stop the edge supervision from nudging the shared reader. Ranking
        # gradients still reach the reader directly and through seed mass.
        pair = read["pair_logits"].detach()
        rel = (base.detach() - base.detach().amax(1, keepdim=True)).clamp(-8., 0.) / 4.
        directional = torch.stack((pair.gather(2, idx) / 4.,
                                   pair.transpose(1, 2).gather(2, idx) / 4.,
                                   rel[..., None].expand_as(idx), rel[batch, idx]), -1)
        features = torch.cat((attributes, nodes[:, :, None].expand(-1, -1, WIDTH, -1),
                              nodes[batch, idx], directional), dim=-1)
        raw = self.sender(features.masked_fill(~live[..., None], 0.)).squeeze(-1).float()
        edge = 3. * torch.tanh(raw / 3.)
        learned = masked_prob(edge, live)
        equal = live.float() / live.sum(-1, keepdim=True).clamp_min(1)
        result = dict(base=base, edge_logits=edge, weights=learned, live=live,
                      pair_logits=read["pair_logits"], diversity=read["diversity"],
                      read_edges=read["idx"].masked_fill(~read["live"], -1))
        for mode in MODES if diagnostics else (self.variant,):
            weights = learned if mode.startswith("learned") else equal
            result[mode], visits = transfer(base, mask, idx, weights, int(mode[-1]))
            if mode == self.variant:
                result["visits"] = visits
        result["logits"] = result[self.variant]
        return result
