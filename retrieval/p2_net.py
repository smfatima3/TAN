"""Joint TAN training on two-support supplied pools.

The shared token encoder starts from scratch. Precomputed MiniLM/BGE
embeddings are auxiliary covariates. The H10 reader detaches those fixed
covariates, so learned text features enter its differentiable node path.
The tree of the CPU pipeline is replaced by a neural conditional head.
"""
import torch
from torch import nn
from torch.nn import functional as F

import h10_model
import h5_run


class Net(nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.tan = h10_model.Temperature(dim)
        self.tokens = nn.Embedding(30522, 16, padding_idx=0)
        self.text = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 32, bias=False))
        self.adapter = nn.Sequential(nn.Linear(dim, 32, bias=False), nn.LayerNorm(32))
        # 27 node cues, six exact matches, adapted passage and query interaction.
        self.node = nn.Sequential(nn.Linear(33+64, 32), nn.GELU(), nn.Linear(32, 12))
        # 33 lexical cues, 2 original cosines, 1 adapted similarity, TAN score.
        # Direct links, reverse links and query-strength weighted links plus
        # both directed reader scores, adapted affinity and novelty penalty.
        self.edge = nn.Sequential(nn.Linear(2*37+3*12+4, 64), nn.GELU(),
                                  nn.Linear(64, 32), nn.GELU())
        self.partner = nn.Linear(32, 1, bias=False)
        self.pair = nn.Linear(32, 1, bias=False)

    def encode(self, ids, fixed):
        words = self.tokens(ids)
        length = ids.ne(0).sum(-1, keepdim=True).clamp_min(1)
        pooled = words.sum(-2) / length
        return self.adapter(fixed.float()) + .25*self.text(pooled)

    def forward(self, x, q, p, mask, topic, destinations, attributes,
                nodes, links, qt, pt):
        n = mask.size(1)
        qh, ph = self.encode(qt, q)[:, None], self.encode(pt, p)
        exact = (nodes[..., [4, 5, 9, 10, 11, 12]] >= .99999).float()
        cues = torch.cat((nodes, exact), -1)
        residual = self.node(torch.cat((2.*cues, .2*ph, .2*ph*qh), -1))
        out = self.tan(x + .25*residual, q, p, mask, topic, destinations, attributes)
        t = out["logits"].masked_fill(~mask, 0.)
        pn = F.normalize(ph, dim=-1)
        sim = (pn*F.normalize(qh, dim=-1)).sum(-1, keepdim=True)
        node = torch.cat((2.*cues, 4.*x[..., 10:12], sim, t[..., None]/4.), -1)
        strength = (nodes[..., 4]+nodes[..., 5]+nodes[..., 8]+nodes[..., 11])*.25
        rel = out["pair_logits"]/4.
        extra = torch.stack((rel, rel.transpose(1, 2), pn @ pn.transpose(1, 2),
                             links[..., 6]*(1.-links[..., 10])), -1)
        feats = torch.cat((node[:, :, None].expand(-1, -1, n, -1),
                           node[:, None].expand(-1, n, -1, -1),
                           3.*links, 3.*links.transpose(1, 2),
                           3.*links*strength[:, :, None, None], extra), -1)
        hidden = self.edge(feats)
        directed = self.partner(hidden).squeeze(-1).float()
        raw = self.pair(hidden).squeeze(-1).float()
        symmetric = .5*(raw+raw.transpose(1, 2))
        # Retain the Phase 1 mixing weights for the anchored decision.
        conditional = .5*directed + .25*symmetric + .25*t[:, None]
        joint = symmetric + .25*(t[:, None]+t[:, :, None])
        valid = mask[:, :, None] & mask[:, None, :]
        valid = valid & ~torch.eye(n, dtype=torch.bool, device=mask.device)
        out.update(conditional=conditional.masked_fill(~valid, -1e8),
                   joint=joint.masked_fill(~valid, -1e8))
        return out


def pair_losses(out, y):
    """Mean NLL of both partner choices and of the one unordered gold pair.

    Input data must have exactly two distinct valid support passages per row.
    Corresponding gold columns are exchangeable. No discrete model decision
    or label-derived first passage is needed during the forward pass.
    """
    a, b = y.float().topk(2, dim=1).indices.unbind(1)
    rows = torch.arange(len(y), device=y.device)
    c = out["conditional"]
    conditional = .5*(F.cross_entropy(c[rows, a], b) + F.cross_entropy(c[rows, b], a))
    s = out["joint"]
    # Symmetric off-diagonal scores repeat twice. Count each pair once.
    upper = torch.ones(s.shape[1:], dtype=torch.bool, device=s.device).triu(1)
    z = s.masked_fill(~upper, -1e8).flatten(1).logsumexp(1)
    return conditional, (z-s[rows, a, b]).mean()


def loss(out, y, aux, groups, edge_aux):
    anchor = h5_run.loss("hotpot", out, y, aux, groups, edge_aux)
    conditional, joint = pair_losses(out, y)
    return anchor + conditional + .5*joint


def groups(net):
    """Disjoint parameter groups for post-fit change checks."""
    return {name: [p for module in modules for p in module.parameters()]
            for name, modules in {
                "tokens": (net.tokens,), "text": (net.text,),
                "adapter": (net.adapter,), "node": (net.node,),
                "reader": (net.tan.reader,), "sender": (net.tan.sender,),
                "temperature": (net.tan.temp_head,), "edge": (net.edge,),
                "partner": (net.partner,), "pair": (net.pair,)
            }.items()}
