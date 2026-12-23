"""Controlled query-conditioned paragraph routing for the TAN evidence study."""

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("self", "local", "knn", "mix", "tan")


@torch.no_grad()
def _rewire(idx, live, eligible, distance):
    """Resample without replacement within each slot's log2 distance bin."""
    bins = distance.clamp_min(1).float().log2().floor().long()
    slot_bins = bins.expand_as(eligible).gather(2, idx)
    available = eligible.clone()
    new = []
    for slot in range(3):
        options = available & (bins == slot_bins[..., slot:slot+1])
        rnd = torch.rand(options.shape, device=options.device)
        chosen = rnd.masked_fill(~options, -1).argmax(-1, keepdim=True)
        available.scatter_(2, chosen, ~live[..., slot:slot+1] & available.gather(2, chosen))
        new.append(chosen)
    return torch.cat(new, dim=-1).masked_fill(~live, 0)


@torch.no_grad()
def route_edges(mode, z, pair_logits, mask, topic):
    """Return three safe gather indices and a separate validity mask per source.

    For ordered documents topic[b,i] gives the TF-IDF neighbor excluding the
    source and its two nearest positions. For unordered candidate pools pass
    topic[b,i,:3] with all three TF-IDF neighbors ranked best first instead.
    Missing candidates are -1. Only the mix and tan routes use topic.
    """
    b, n = mask.shape
    pos = torch.arange(n, device=mask.device)
    if mode == "self":
        idx = pos[None, :, None].expand(b, n, 1)
        return F.pad(idx, (0, 2)), F.pad(mask[..., None], (0, 2))
    if mode not in ("local", "knn", "mix", "tan", "rewire"):
        raise ValueError(f"Unknown route {mode}")

    distance = (pos[:, None] - pos[None, :]).abs()
    eligible = mask[:, :, None] & mask[:, None, :] & (distance != 0)
    if mode == "knn":
        # Squared distances give the same neighbors without a square root.
        z = z.float()
        norm = z.square().sum(-1, keepdim=True)
        dist = norm + norm.transpose(1, 2) - 2 * torch.bmm(z, z.transpose(1, 2))
        order = dist.masked_fill(~eligible, torch.inf).argsort(stable=True)
        idx = F.pad(order[..., :3], (0, max(3-n, 0)))
        live = eligible.gather(2, idx) & (torch.arange(3, device=mask.device) < n)
        return idx.masked_fill(~live, 0), live

    if mode != "local" and topic.ndim == 3:
        # The first two links are shared by both arms on unordered pools.
        if topic.shape != (b, n, 3):
            raise ValueError("Expected three ranked TF-IDF indices per source")
        idx = topic.clamp(0, n-1).long()
        live = (topic >= 0) & (topic < n) & eligible.gather(2, idx)
        live[..., 1] &= ~live[..., 0] | (idx[..., 0] != idx[..., 1])
    else:
        # Unique integer keys settle local-distance ties in document order.
        key = (distance * n + pos).masked_fill(~eligible, n*n + n)
        order = key.topk(min(3, n), largest=False).indices
        idx = F.pad(order, (0, max(3-n, 0)))
        live = eligible.gather(2, idx) & (torch.arange(3, device=mask.device) < n)
        if mode == "local":
            return idx.masked_fill(~live, 0), live

    available = eligible.clone()
    for s in range(2):
        selected = idx[..., s:s+1]
        available.scatter_(2, selected, ~live[..., s:s+1] & available.gather(2, selected))
    if mode == "mix":
        third = topic if topic.ndim == 2 else topic[..., 2]
        choice = third.clamp(0, n-1).long()
        valid = (third >= 0) & (third < n) & available.gather(2, choice[..., None]).squeeze(-1)
    else:
        # Ranking the remaining candidates is discrete. The values gathered
        # for message weighting and the auxiliary loss retain their gradients.
        score, choice = pair_logits.masked_fill(~available, -torch.inf).max(-1)
        valid = score.isfinite()
    idx = torch.cat((idx[..., :2], choice[..., None]), dim=-1)
    live = torch.cat((live[..., :2], valid[..., None]), dim=-1)
    idx = idx.masked_fill(~live, 0)
    if mode == "rewire":
        idx = _rewire(idx, live, eligible, distance)
    return idx, live


class BridgeRanker(nn.Module):
    """Identical parameters across all arms. The route changes only the edges.

    x contains 12 scalar features, q and p are normalized frozen question
    and passage vectors. For the auxiliary loss the caller must mask the
    raw pair_logits to exclude padding, self edges and uncertain negatives.
    """

    def __init__(self, embedding_dim, mode, hidden=32):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown model {mode}")
        if hidden < 4 or hidden % 4:
            raise ValueError("hidden must be a positive multiple of four")
        self.mode = mode
        self.semantic = nn.Sequential(nn.Linear(embedding_dim, hidden, bias=False),
                                      nn.LayerNorm(hidden))
        self.input = nn.Linear(12, hidden)
        self.interact = nn.Linear(2*hidden, hidden, bias=False)
        self.attn = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.project = nn.Linear(hidden, hidden // 2)
        self.anchor = nn.Linear(hidden, hidden // 2)
        self.partner = nn.Linear(hidden, hidden // 2, bias=False)
        self.lift = nn.Sequential(nn.Linear(hidden // 2, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(2*hidden, hidden), nn.Sigmoid())
        self.norm1 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, 2*hidden), nn.GELU(), nn.Linear(2*hidden, hidden))
        self.norm2 = nn.LayerNorm(hidden)
        self.read = nn.Linear(hidden, 1)

    def forward(self, x, q, p, mask, topic, override=None):
        b, n = mask.shape
        if n == 0:
            raise ValueError("A batch requires at least one candidate slot")
        query = self.semantic(q.detach().to(x.dtype))[:, None, :]
        passage = self.semantic(p.detach().to(x.dtype).masked_fill(~mask[..., None], 0))
        # Keep the original scalar relevance path, with a small initial
        # contribution from full paragraph and query-paragraph features.
        semantic = self.interact(torch.cat((passage, passage * query), dim=-1))
        h = F.gelu(self.input(x.masked_fill(~mask[..., None], 0)) + 0.1 * semantic)
        h = h.masked_fill(~mask[..., None], 0)
        safe_mask = mask | (~mask.any(1, keepdim=True) & (torch.arange(n, device=x.device) == 0))
        context = self.attn(h, h, h, key_padding_mask=~safe_mask, need_weights=False)[0]
        z = self.project(h)
        # A directed query-conditioned score needs only B x N x N storage.
        a = self.anchor(h + query)
        k = self.partner(h + 0.1 * passage)
        pair_logits = torch.bmm(a, k.transpose(1, 2)).float() * (a.shape[-1] ** -0.5)
        idx, live = route_edges(self.mode if override is None else override,
                                z, pair_logits, mask, topic)
        # A finite sentinel avoids an all-masked softmax on singleton papers.
        weights = pair_logits.gather(2, idx).masked_fill(~live, -1e9).softmax(-1)
        weights = weights.masked_fill(~live, 0).to(z.dtype)
        values = z[torch.arange(b, device=x.device)[:, None, None], idx]
        pooled = (values * weights[..., None]).sum(2)
        aux = self.lift(torch.where(live.any(-1, keepdim=True), pooled, z))
        gate = self.gate(torch.cat((context, aux), dim=-1))
        h = self.norm1(h + gate * context + (1 - gate) * aux)
        h = self.norm2(h + self.ff(h))
        logits = self.read(h).squeeze(-1).float().masked_fill(~mask, -1e8)
        return dict(logits=logits, pair_logits=pair_logits, idx=idx, live=live, gate=gate)
