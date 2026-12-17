"""Independent HQDR implementation, Huang et al., Findings of ACL 2026, Eqs. 1-16."""
import time, random
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

def unit(x):
    return F.normalize(x,dim=-1)

def graph(d):
    # Index order is title, sections, paragraphs. No queries or labels.
    n=d['x'].size(0)
    dev=d['x'].device
    ns=d['ns']
    assert n==1+ns+len(d['sec']) and ns>0
    ix=torch.arange(n,device=dev)
    parent=torch.cat((ix.new_zeros(ns),1+d['sec']))
    child=ix[1:]
    # Consecutive paragraphs can straddle section boundaries.
    src=torch.cat((parent,ix[1+ns:-1]))
    dst=torch.cat((child,ix[2+ns:]))
    return torch.stack((torch.cat((src,dst,ix)),torch.cat((dst,src,ix))))

class Attention(nn.Module):
    """Two 128-channel attention heads on a sparse directed edge list."""
    def __init__(self,din):
        super().__init__()
        self.w=nn.Linear(din,256,bias=False)
        self.skip=nn.Linear(din,256,bias=False) if din!=256 else nn.Identity()
        self.a=nn.Parameter(torch.empty(2,2,128))
        nn.init.xavier_uniform_(self.a)
        self.norm=nn.LayerNorm(256)
        self.drop=nn.Dropout(.1)
    def forward(self,x,edges):
        s,t=edges
        h=self.w(x).view(-1,2,128)
        w=F.leaky_relu((h*self.a[0]).sum(-1)[s]+(h*self.a[1]).sum(-1)[t],.2)
        ix=t[:,None].expand(-1,2)
        mx=w.new_full((len(x),2),-torch.inf)
        mx.scatter_reduce_(0,ix,w.detach(),reduce='amax')
        weight=(w-mx[t]).exp()
        denom=w.new_zeros(mx.shape).index_add_(0,t,weight)
        vals=h[s]*(weight/denom[t]).unsqueeze(-1)
        out=torch.zeros_like(h).index_add_(0,t,vals).flatten(1)
        return self.norm(self.skip(x)+self.drop(F.elu(out)))

class Backbone(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.layers=nn.ModuleList([Attention(dim),Attention(256),Attention(256)])
        self.proj=nn.Linear(256,dim)
        self.mix=nn.Parameter(torch.zeros(()))
    def forward(self,x,edge):
        z=x
        for layer in self.layers:z=layer(z,edge)
        phi=self.mix.sigmoid()
        return phi*unit(self.proj(z))+(1-phi)*unit(x)

def mlp(dim):
    return nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,dim))

def structure_loss(z,ns,sec):
    # Eq. 8. Each observed edge uses its own parent and same-level alternatives
    # in this document (Appendix A.4). Score each child once.
    title=z[:1]; sections=z[1:1+ns]; paras=z[1+ns:]
    root_scores=(title@sections.T)/.1
    para_scores=(sections@paras.T)/.1
    doc=(root_scores.logsumexp(1)-root_scores.squeeze(0)).sum()
    par=(para_scores.logsumexp(1)[sec]-para_scores[sec,torch.arange(len(sec),device=sec.device)]).sum()
    return (doc+par)/(len(z)-1)

def pre_loss(net,decoder,pack,code):
    x,e,docs=pack
    z=net(x,e)
    scale=unit(code).T/.1
    raw=F.softmax(unit(x)@scale,-1)
    logp=F.log_softmax(unit(z)@scale,-1)
    quant=logp.exp()@code
    rec=(1-F.cosine_similarity(x,decoder(quant))).square().mean()
    commit=.7*(1-F.cosine_similarity(z,quant.detach())).mean()
    kl=F.kl_div(logp,raw,reduction='batchmean')
    parts=unit(z).split([len(d['x']) for d in docs])
    structural=torch.stack([structure_loss(f,d['ns'],d['sec']) for f,d in zip(parts,docs)]).mean()
    return rec+commit+.8*kl+structural

def pack_docs(docs):
    z=[]; edges=[]; offset=0
    for d in docs:
        z.append(d['x']);edges.append(d['graph']+offset);offset+=len(d['x'])
    return torch.cat(z),torch.cat(edges,1),docs

def project_doc(net,d):
    z=net(d['x'],d['graph'])
    n=d['ns']+1
    return z[1:n],z[n:],d['q']

def profile(h,c):
    scores=unit(h)@unit(c).T
    vals,idx=scores.topk(min(4,c.size(0)),dim=1)
    return torch.zeros_like(scores).scatter(1,idx,vals.softmax(1))

class Head(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.g=mlp(dim)
        self.mix=nn.Parameter(torch.zeros(()))
    def forward(self,c,p,q):
        a=self.mix.sigmoid()
        semantic=unit(q)@unit(p).T
        if len(c)<2:return semantic+a*0
        ap=profile(self.g(p),c)
        aq=profile(self.g(q),c)
        return a*semantic+(1-a)*(aq@ap.T)

def candidates(d,y):
    # Select hard negatives once from unmodified, frozen MPNet embeddings.
    p=d['x'][1+d['ns']:]
    sem=d['q']@p.T
    top=sem.masked_fill(y,-torch.inf).topk(min(10,len(p)),dim=1).indices
    same=(d['sec'][:,None]==d['sec'][None,:]).float()
    within=(y.float()@same)>0
    return (within|y).scatter(1,top,True)

def ir_loss(score,pos,keep):
    logits=score/.2
    def lse(mask):
        return logits.masked_fill(~mask,-torch.inf).logsumexp(1)
    return (lse(keep)-lse(pos)).mean()

def infer(backbone,head,d):
    return head(*project_doc(backbone,d))

def fit(training,code,seed,small,epoch_log):
    """An independent backbone and hybrid head per seed. No validation selection."""
    torch.manual_seed(seed)
    rng=random.Random(seed)
    device=code.device
    dim=code.shape[1]
    backbone=Backbone(dim).to(device)
    decoder=mlp(dim).to(device)
    opt=torch.optim.AdamW([*backbone.parameters(),*decoder.parameters()],lr=.0003,weight_decay=.01)
    def update(loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()
    def report(stage,epoch,losses):
        loss=torch.stack(losses).mean().item()
        if not torch.isfinite(torch.tensor(loss)):raise ValueError('Invalid HQDR loss')
        epoch_log.append(dict(seed=seed,stage=stage,epoch=epoch+1,loss=loss))
        print('HQDR',seed,stage,epoch+1,round(loss,5),flush=True)
    # Batches contain separate graphs. No cross-document edges or negatives.
    for ep in range(1 if small else 20):
        losses=[]
        order=rng.sample(training,len(training))
        for i in range(0,len(order),4):
            pack=pack_docs(order[i:i+4])
            losses.append(update(pre_loss(backbone,decoder,pack,code)))
        report('quantize',ep,losses)
    del decoder,opt
    backbone.requires_grad_(False).eval()
    with torch.no_grad():
        train=[(project_doc(backbone,d),d['labels'],candidates(d,d['labels'])) for d in training]
    head=Head(dim).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=.00005,weight_decay=.001)
    for ep in range(1 if small else 5):
        losses=[]
        order=rng.sample(train,len(train))
        for i in range(0,len(order),4):
            batch=[ir_loss(head(*v),pos,keep) for v,pos,keep in order[i:i+4]]
            losses.append(update(torch.stack(batch).mean()))
        report('retrieval',ep,losses)
    return backbone,head.eval()
