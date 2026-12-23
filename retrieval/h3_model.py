"""Fixed mixed neighborhoods and one differentiable, directed evidence update."""
import torch
import v2_model

MODES = ("self", "local", "knn", "mix", "tan", "uniform", "hybrid")
GAIN = 0.65


def pool_diversity(pair, mask, topic):
    # A hypothetical third link must avoid the two retained TF-IDF neighbors.
    n = mask.size(1)
    choices = mask[:, :, None] & mask[:, None, :] & ~torch.eye(n, device=mask.device, dtype=torch.bool)
    for k in range(2):
        dest = topic[..., k:k+1]
        idx = dest.clamp(0, n-1)
        choices.scatter_(2, idx, choices.gather(2, idx) & ((dest < 0) | (dest >= n)))
    prob = (pair.float()/v2_model.SOFT_TEMPERATURE).masked_fill(~choices, -1e9).softmax(-1)
    mass = prob.masked_fill(~choices, 0).sum(1)
    marginal = mass / mass.sum(-1, keepdim=True).clamp_min(1.)
    k = choices.any(1).sum(-1, keepdim=True).float().clamp_min(1.)
    kl = (marginal*(marginal.clamp_min(1e-20).log()+k.log())).sum(-1)
    return kl.sum() / choices.any(-1).any(-1).float().sum().clamp_min(1.)


def transfer(base, pair, idx, live, mask, learned=True):
    """Route the posterior over source paragraphs to fixed neighbor slots."""
    prob = base.masked_fill(~mask, -1e8).softmax(-1).masked_fill(~mask, 0.)
    if learned:
        attn = pair.gather(2, idx).masked_fill(~live, -1e9).softmax(-1).masked_fill(~live, 0.)
    else:
        attn = live.float()/live.sum(-1, keepdim=True).clamp_min(1)
    votes = prob[..., None]*attn
    incoming = torch.zeros_like(base).scatter_add(1, idx.flatten(1), votes.flatten(1))
    update = torch.log1p(mask.sum(1, keepdim=True)*incoming)
    return (base + GAIN*update).masked_fill(~mask, -1e8)


class Ranker(v2_model.Ranker):
    def __init__(self, embedding_dim, mode, hidden=32):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__(embedding_dim, "mix" if mode in ("uniform","hybrid") else mode, hidden)
        self.variant = mode

    def forward(self, x, q, p, mask, topic, override=None):
        out = super().forward(x, q, p, mask, topic, override)
        if topic.ndim == 3:
            out["diversity"] = pool_diversity(out["pair_logits"], mask, topic)
        if self.variant in ("uniform", "hybrid"):
            args = out["logits"], out["pair_logits"], out["idx"], out["live"], mask
            if self.variant == "hybrid" and not self.training:
                out["scores_base"] = args[0]
                out["scores_uniform"] = transfer(*args, learned=False)
            out["logits"] = transfer(*args, learned=self.variant == "hybrid")
        return out
