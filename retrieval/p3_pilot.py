"""Train-only CPU check of second-passage supervision before spending ZeroGPU.
Both orientations of each gold pair are evaluated. No end-to-end scores are
estimated by this pilot and no fresh test row is passed to these functions.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import p1_model
import p3_loss
import p3_teacher

SEEDS=(42,73,101)
MODES=('control','hard','distill','balanced','revised')

class PilotAdamW(torch.optim.AdamW):
    """Do not query CUDA graph capture in the CPU-only Spaces parent."""
    def _cuda_graph_capture_health_check(self):
        if any(p.device.type!='cpu' for g in self.param_groups for p in g['params']):
            raise RuntimeError('The pilot optimizer requires CPU tensors')

def features(x,links,valid,y):
    # At evaluation time the pilot is conditional on a known correct anchor.
    a=np.nonzero(y)[1].reshape(-1,2)
    r=np.arange(len(x))[:,None,None]
    live=valid[:,None,:] & (np.arange(10)!=a[:,:,None])
    k,i,j=np.nonzero(live)
    f=np.zeros((*live.shape,69),np.float32)
    z=p1_model.design(x,links,k,a[k,i],j,True)
    f[k,i,j,:63]=z
    f[k,i,j,63:]=(z[:,[4,5,9,10,11,12]]>=.99999)
    return torch.from_numpy(f), torch.from_numpy(live), torch.from_numpy(a),torch.from_numpy(y)

def pred(model,arrays,idx):
    f,live,a,y=arrays
    raw=model(f[idx]).squeeze(-1).masked_fill(~live[idx],-1.e8)
    return raw,a[idx],y[idx]

def scores(logits,a):
    correct=a.flip(1)
    nll=F.cross_entropy(logits.flatten(0,1),correct.flatten())
    rate=(logits.argmax(2)==correct).double().mean()
    return [100.*float(rate),float(nll)]

def check(arrays,types,valid_size):
    x,l,valid,y=arrays
    if len(x)!=len(types) or valid_size>=len(x):
        raise ValueError("Pilot split")
    tr=slice(None,-valid_size)
    va=slice(-valid_size,None)
    train=[t[tr] for t in arrays]
    models=p3_teacher.fit(*train)
    teacher=torch.from_numpy(p3_teacher.predict(models,x,l,valid,anchors=y)['teacher'])
    a=features(*train)
    b=features(*(t[va] for t in arrays))
    rows=torch.arange(valid_size)[:,None]
    teach=scores(teacher[va][rows,b[2]],b[2])
    result={}
    # Population-standardized batch input, using only fitting feature values.
    live=a[0][a[1]]
    mean=live.mean(0)
    scale=live.std(0).clamp_min(.15)
    for arr in (a,b):
        arr[0].sub_(mean).div_(scale).clamp_(-5.,5.)
    for seed in SEEDS:
        for mode in MODES:
            torch.random.default_generator.manual_seed(seed)
            net=nn.Sequential(nn.Linear(69,48),nn.GELU(),nn.Linear(48,24),nn.GELU(),nn.Linear(24,1))
            opt=PilotAdamW(net.parameters(),lr=.003,foreach=False)
            for epoch in range(5):
                key=seed+7919*epoch
                ids=p3_loss.sampler(types[tr],key) if mode in ('balanced','revised') else np.random.default_rng(key).permutation(len(train[0]))
                for i in range(0,len(ids),256):
                    idx=ids[i:i+256]
                    raw,anchors,target=pred(net,a,idx)
                    loss=F.cross_entropy(raw.flatten(0,1),anchors.flip(1).flatten())
                    if mode not in ('balanced','control'):
                        c=raw.new_full((len(idx),10,10),-1.e8)
                        c[torch.arange(len(idx))[:,None],anchors]=raw
                        loss=loss+p3_loss.extras({'conditional':c},target,teacher[idx],mode)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
            with torch.no_grad():
                values=scores(*pred(net,b,slice(None))[:2])
            result.setdefault(mode,[]).append(values)
    means={k:np.mean(v,axis=0).tolist() for k,v in result.items()}
    if not np.isfinite(list(means.values())).all() or not np.isfinite(teach).all():
        raise ValueError('Pilot instability')
    return dict(seeds=SEEDS,fields=['partner_accuracy_percent','partner_nll'],teacher=teach,
                by_seed=result,means=means,valid=valid_size,train=len(train[0]))

def decide(reports):
    # The question is whether a controlled full experiment is informative.
    # Modest pilot noise is allowed. Training-only proxy is not a proof of gains.
    if set(reports)!={'wiki','hotpot'}:
        raise ValueError('Both CPU pilots required')
    delta=[]
    for ds,r in reports.items():
        c,b=r['means']['control'],r['means']['revised']
        delta.append([b[0]-c[0],c[1]-b[1],r['teacher'][0]-c[0]])
    x=np.asarray(delta)
    safe=np.isfinite(x).all() and (x[:,0]>=-1.).all() and (x[:,1]>=-.05).all()
    signal=(x[:,0].mean()>0. or x[:,1].mean()>0. or (x[:,2].mean()>=1. and (x[:,0]>=-.5).all()))
    return bool(safe and signal)
