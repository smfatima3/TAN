"""Query- and source-conditioned routing with balanced third-link destinations."""
import torch
from torch.nn import functional as F
from bridge_model import BridgeRanker, route_edges

MODES = ("self", "local", "knn", "mix", "tan", "v1", "no_source", "no_diversity", "no_set", "query_only")
SOFT_TEMPERATURE = 0.5


def third_mask(mask):
    """Exclude padding, source and two closest positions, ties in document order."""
    n = mask.shape[1]
    pos = torch.arange(n, device=mask.device)
    distance = (pos[:,None]-pos[None,:]).abs()
    choices = mask[:,:,None] & mask[:,None,:] & (distance>0)
    local = (distance*n+pos).masked_fill(~choices,n*n+n).topk(min(n,2), largest=False).indices
    return choices.scatter(2,local,False)


def diversity_loss(pair_logits, mask):
    """KL of mean third-link probabilities from feasible uniform allocation.

    The support of the uniform reference includes only destinations accessible
    to at least one source. Each valid source contributes unit probability.
    This regularizes the document-level incoming distribution without demanding
    uniform probabilities at an individual source.
    """
    choices = third_mask(mask)
    prob = (pair_logits.float()/SOFT_TEMPERATURE).masked_fill(~choices,-1e9).softmax(-1)
    mass = prob.masked_fill(~choices,0).sum(1)
    marginal = mass / mass.sum(-1,keepdim=True).clamp_min(1.)
    k = choices.any(1).sum(-1,keepdim=True).float().clamp_min(1.)
    kl = (marginal*(marginal.clamp_min(1e-20).log()+k.log())).sum(-1)
    return kl.sum() / choices.any(-1).any(-1).float().sum().clamp_min(1.)


def centered(x,mask):
    x = x.masked_fill(~mask[...,None],0.)
    denom = mask.sum(1,keepdim=True).clamp_min(1).to(x.dtype)
    return (x - x.sum(1,keepdim=True)/denom[...,None]).masked_fill(~mask[...,None],0.)


class Ranker(BridgeRanker):
    """V1 parameter shapes, including the original relevance, gate and global paths."""
    def __init__(self, embedding_dim, mode, hidden=32):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__(embedding_dim, "tan", hidden)
        self.mode=mode

    def forward(self, x, q, p, mask, topic, override=None):
        route = override or (self.mode if self.mode in ("self","local","knn","mix") else "tan")
        if self.mode in ("v1","no_source"):
            # V1 uses its exact original scorer. no_source removes the V2
            # relation while retaining set supervision and load regularization.
            out = super().forward(x,q,p,mask,topic,override=route)
            out["diversity"] = diversity_loss(out["pair_logits"],mask)
            return out
        b,n = mask.shape
        if not n:
            raise ValueError("Empty candidate axis")
        base = p.detach().to(x.dtype).masked_fill(~mask[...,None],0.)
        query = self.semantic(q.detach().to(x.dtype))[:,None,:]
        passage = self.semantic(base)
        semantic = self.interact(torch.cat((passage,passage*query),dim=-1))
        h = F.gelu(self.input(x.masked_fill(~mask[...,None],0.)) + .1*semantic)
        h = h.masked_fill(~mask[...,None],0.)
        safe = mask | (~mask.any(1,keepdim=True) & (torch.arange(n,device=x.device)==0))
        context = self.attn(h,h,h,key_padding_mask=~safe,need_weights=False)[0]
        z = self.project(h)

        # Limit target-only popularity. Compute a directed residual with
        # a source-by-query interaction and a frozen within-paper affinity.
        # All operations are independent of gold at inference.
        key = F.normalize(self.partner(h + .25*passage),dim=-1,eps=1e-6)
        query_score = torch.bmm(F.normalize(self.anchor(query),dim=-1,eps=1e-6),
                                key.transpose(1,2)).float()
        if self.mode=="query_only":
            pair_logits = (5.*query_score).expand(-1,n,-1)
        else:
            source = self.anchor(h + .5*passage*(1. + query.tanh()))
            source = F.normalize(centered(source,mask),dim=-1,eps=1e-6)
            directed = torch.bmm(source,key.transpose(1,2)).float()
            residual = centered(base.float(),mask)
            affinity = torch.bmm(residual,residual.transpose(1,2))
            pair_logits = 4.*directed + 4.*affinity + query_score
        idx,live = route_edges(route,z,pair_logits,mask,topic)
        weights = pair_logits.gather(2,idx).masked_fill(~live,-1e9).softmax(-1)
        weights = weights.masked_fill(~live,0).to(z.dtype)
        values = z[torch.arange(b,device=x.device)[:,None,None],idx]
        pooled = (values*weights[...,None]).sum(2)
        aux = self.lift(torch.where(live.any(-1,keepdim=True),pooled,z))
        gate = self.gate(torch.cat((context,aux),dim=-1))
        h = self.norm1(h + gate*context + (1-gate)*aux)
        h = self.norm2(h + self.ff(h))
        logits = self.read(h).squeeze(-1).float().masked_fill(~mask,-1e8)
        return dict(logits=logits,pair_logits=pair_logits,idx=idx,live=live,gate=gate,
                    diversity=diversity_loss(pair_logits,mask))
