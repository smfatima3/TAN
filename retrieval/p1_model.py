"""Phase 1. Fit CPU partners separately and select a second passage after TAN.

Inputs are frozen TAN logits, cached query/title/TF-IDF vectors and pair links.
The first choice is held fixed for all anchored ablations and the primary method.
Models use only the training split. Predictions use no held-out annotations.
"""
import argparse, json, os, sys, time
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"

import numpy as np
import p1_pair as pair
from p1_features import sha

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def arrays(folder,train):
    meta=json.loads((folder/"complete.json").read_bytes())
    keys=("x","link","valid","y") if train else ("x","link","valid")
    for k in keys:
        require(sha(folder/(k+".npy"))==meta["files"][k+".npy"],"Feature checksum mismatch "+k)
    return tuple(np.load(folder/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in keys)

def design(x,link,rows,anchor,dest,full):
    # The first control removes direct anchor-partner relations, retaining
    # per-node all-pool aggregates, including lexical link maxima.
    a=x[rows,anchor,:13]
    b=x[rows,dest]
    vals=[b,a]
    if full:
        u=link[rows,anchor,dest]
        v=link[rows,dest,anchor]
        strength=(a[:,4]+a[:,5]+a[:,8]+a[:,11])/4
        # Residual lexical coverage and new evidence after the first choice.
        vals.extend([u,v[:,[6,8]],u[:,:7]*strength[:,None],
                     (b[:,10]-a[:,10])[:,None],
                     (u[:,6]*(1-u[:,10]))[:,None]])
    return np.column_stack(vals).astype(np.float32,copy=False)

def training_rows(x,link,valid,y,full):
    require(y.shape==valid.shape and (y.sum(1)==2).all() and not y[~valid].any(),"Invalid supervision")
    total=int(2*(valid.sum()-len(valid)))
    width=63 if full else 40
    features=np.empty((total,width),dtype=np.float32)
    labels=np.empty(total,dtype=np.uint8)
    at=0
    for begin in range(0,len(x),256):
        end=min(len(x),begin+256)
        q,a=np.nonzero(y[begin:end])
        q+=begin
        r,j=np.nonzero(valid[q] & (np.arange(valid.shape[1])[None,:]!=a[:,None]))
        i=q[r]
        vals=design(x,link,i,a[r],j,full)
        features[at:at+len(vals)]=vals
        labels[at:at+len(vals)]=y[i,j]
        at+=len(vals)
    require(at==total and labels.sum()==2*len(y) and np.isfinite(features).all(),"Partner design error")
    return features,labels

def pack_forest(clf):
    # Portable numeric leaf values and thresholds only, without executable pickle.
    forest=[it[0].nodes for it in clf._predictors]
    fields=("value","feature_idx","num_threshold","left","right","is_leaf")
    result={k:np.concatenate([tree[k] for tree in forest]) for k in fields}
    result["starts"]=np.cumsum([0]+list(map(len,forest)))[:-1].astype(np.int32)
    result["bias"]=np.array(float(clf._baseline_prediction.item()))
    result["width"]=np.array(clf.n_features_in_)
    return result

def tree_logits(forest,features):
    """CPU replay of the numeric binary classifier on finite inputs only."""
    require(features.shape[1]==int(forest["width"]) and np.isfinite(features).all(),"Tree inputs")
    n=len(features)
    score=np.full(n,forest["bias"],dtype=np.float64)
    # Flattened forest, grouped by tree. Update unfinished paths in parallel.
    features=np.ascontiguousarray(features.T)
    for left in range(0,len(forest["starts"]),16):
        starts=forest["starts"][left:left+16]
        idx=np.tile(starts,(n,1))
        col=np.arange(n)[:,None]
        for _ in range(32):
            leaf=forest["is_leaf"][idx].astype(bool)
            if leaf.all(): break
            val=features[forest["feature_idx"][idx],col]
            nxt=np.where(val<=forest["num_threshold"][idx],forest["left"][idx],forest["right"][idx])
            idx=np.where(leaf,idx,nxt+starts)
        else: raise ValueError("Bad tree depth")
        score+=forest["value"][idx].sum(1)
    return score

def save(folder,key,model,meta):
    dest=folder/(key+".npz")
    np.savez_compressed(dest,**model)
    meta.update(model_sha256=sha(dest),fit=key,device="cpu",seed=42)
    (folder/(key+".json")).write_bytes((json.dumps(meta,indent=2,allow_nan=False)+"\n").encode())

def fit(folder,key):
    start=time.monotonic()
    x,l,valid,y=arrays(folder/"train",True)
    meta=dict(questions=len(y),python=sys.version.split()[0],numpy=np.__version__)
    if key=="pair":
        model=pair.fit(x,l,valid,y,seed=42)
        meta.update(epoch_loss=model["losses"].tolist(),set_loss=model["set_losses"].tolist(),
                    partner_loss=model["conditional_losses"].tolist())
    else:
        from sklearn import __version__
        from sklearn.ensemble import HistGradientBoostingClassifier
        features,labels=training_rows(x,l,valid,y,key=="conditional")
        print(key,"training",features.shape,"positive directed pairs",int(labels.sum()),flush=True)
        options=dict(loss="log_loss",learning_rate=.1,min_samples_leaf=20,l2_regularization=1.,
                     early_stopping=False,random_state=42,max_bins=255,max_leaf_nodes=15,max_iter=160)
        clf=HistGradientBoostingClassifier(**options).fit(features,labels)
        model=pack_forest(clf)
        rows=np.random.default_rng(42).choice(len(labels),min(1024,len(labels)),replace=False)
        err=float(np.max(np.abs(clf.decision_function(features[rows])-tree_logits(model,features[rows]))))
        require(err<1.e-8,"Nonidentical numeric classifier")
        meta.update(features=features.shape[1],rows=len(features),positives=int(labels.sum()),sklearn=__version__,
                    options=options,max_export_error=err)
    meta["seconds"]=time.monotonic()-start
    save(folder,key,model,meta)
    print(folder,key,"complete",meta["seconds"],flush=True)

def load(folder,key):
    p=folder/(key+".npz")
    require(sha(p)==json.loads(p.with_suffix(".json").read_bytes())["model_sha256"],"Bad weights")
    with np.load(p,allow_pickle=False) as z: return dict(z)

def select(anchor,z,valid):
    rows=np.arange(len(valid))
    require(valid[rows,anchor].all(),"Invalid first choice")
    live=valid.copy()
    live[rows,anchor]=False
    require(np.isfinite(z[live]).all(),"Missing score")
    return np.column_stack((anchor,np.where(live,z,-np.inf).argmax(1))).astype(np.int16)

def partners(folder,x,l,valid,anchor_list):
    # Deduplicate exactly equal (pool, anchor) pairs across TAN seeds/encoders.
    need=np.zeros_like(valid)
    for a in anchor_list:
        need[np.arange(len(a)),a]=True
    q,a=np.where(need)
    r,j=np.where(valid[q] & (np.arange(10)[None,:]!=a[:,None]))
    idx,anchor=q[r],a[r]
    cache={}
    for name in ("node","conditional"):
        forest=load(folder,name)
        scores=np.full(l.shape[:3],-np.inf,dtype=np.float64)
        for start in range(0,len(r),8192):
            sl=slice(start,start+8192)
            inputs=design(x,l,idx[sl],anchor[sl],j[sl],name=="conditional")
            scores[idx[sl],anchor[sl],j[sl]]=tree_logits(forest,inputs)
        cache[name]=scores
    return cache

def predict(folder,ref):
    start=time.monotonic()
    cfg=json.loads((folder/"split.json").read_bytes())
    require(sha(ref)==cfg["h10_scores_sha256"],"Changed reference")
    x,l,valid=arrays(folder/"test",False)
    with np.load(ref,allow_pickle=False) as z:
        require(np.array_equal(np.arange(10)<z["lengths"][:,None],valid),"Changed candidate lengths")
        require(np.array_equal(z["seeds"],[42,73,101,151,211]),"Changed seed order")
        base={e:z[e+"_temperature"].astype(float) for e in ("mini","bge")}
        tree=z["trees"]
    rows=np.arange(len(valid))
    anchors={e:np.where(valid,s,-np.inf).argmax(2) for e,s in base.items()}
    branches=partners(folder,x,l,valid,np.concatenate(list(anchors.values())))
    branch=pair.predict(load(folder,"pair"),x,l,valid).astype(float)
    require(np.array_equal(branch,branch.transpose(0,2,1)),"Asymmetric pair scores")
    idx=branch.reshape(len(valid),-1).argmax(1)
    free=np.column_stack((idx//10,idx%10)).astype(np.int16)
    output={}
    for e,logits in base.items():
        for s,a in enumerate(anchors[e]):
            t=logits[s]
            p=branch[rows,a]
            c=branches["conditional"][rows,a]
            h=branches["node"][rows,a]
            methods={"joint":.50*c+.25*p+.25*t,"conditional":c,"lexical":tree,"pair":p,
                     "node":h,"no_pair":(2*c+t)/3.,"without_tan":(2*c+p)/3.,
                     "no_direct":.5*h+.25*p+.25*t}
            for name,z in methods.items():
                output.setdefault(e+"_"+name,[]).append(select(a,z,valid))
        output[e+"_free_pair"]=np.repeat(free[None],5,axis=0)
    dest=folder/"pred.npz"
    np.savez_compressed(dest,**output)
    np.savez_compressed(folder/"components.npz",pair=branch.astype(np.float32),**branches)
    notes=dict(device="cpu",seconds=time.monotonic()-start,primary="joint",sha256=sha(dest),
               branches=sha(folder/"components.npz"),scores={k:sha(folder/(k+".npz")) for k in ("pair","conditional","node")})
    (folder/"prediction.json").write_bytes((json.dumps(notes,indent=2)+"\n").encode())
    print(folder,"predictions",notes["seconds"],flush=True)

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--dataset",required=True,choices=("wiki","hotpot"))
    arg.add_argument("--work",default=Path("work"),type=Path)
    arg.add_argument("--ref",default=Path("data/old"),type=Path)
    arg.add_argument("--stage",required=True,choices=("pair","conditional","node","predict"))
    a=arg.parse_args()
    folder=a.work/a.dataset
    if a.stage=="predict":
        predict(folder,a.ref/a.dataset/"scores.npz")
    else:
        fit(folder,a.stage)
