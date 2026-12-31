"""Small-pool CPU feature cache. Text in, no annotation or generation features."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import h5_links as pair
from h3_musique import features as vectorize

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def table(question,titles,bodies):
    """Reproduce the 27 H10 tree channels and cache 12 pair measurements.

    All IDFs are local to a question. Pairs use actual passages only. No
    position, split, type, answer string, support fields or ID enters.
    """
    n=len(bodies)
    if not 4<=n<=10 or len(titles)!=n:
        raise ValueError("Invalid supplied pool")
    doc=pair.DocumentLinks(titles,bodies)
    edge=doc.for_question(question)
    base=vectorize(bodies,titles,question)[0][:,[0,1,2,3,6,7,8,9]]
    words=pair._words(question)
    phrase=" "+" ".join(words)+" "
    query=set(words)-pair._STOP
    ix=[doc._index[t] for t in sorted(query) if t in doc._index]
    extra=[]
    titlebits=np.zeros_like(doc._body)
    for i,title in enumerate(titles):
        tokens=pair._words(pair._QUALIFIER.sub("",title))
        content=set(tokens)-pair._STOP
        ii=[doc._index[t] for t in content]
        titlebits[i,ii]=True
        hit=len(query & content)
        covered=(doc._body[i,ix] | titlebits[i,ix]).sum()/max(1,len(query))
        extra.append([float(bool(content) and " "+" ".join(tokens)+" " in phrase),
                      hit/max(1,len(content)),covered,covered,hit/max(1,len(query))])
    extra=np.array(extra,dtype=np.float32)
    extra[:,3]/=max(.001,extra[:,2].max())
    strength=(base[:,4]+base[:,5]+extra[:,3]+extra[:,0])/4.
    links=edge[:,:,:7]
    x=np.column_stack((base,extra,links.max(1),(links*strength[None,:,None]).max(1)))
    out=np.zeros((n,n,12),np.float32)
    out[:,:,:8]=edge
    if ix:
        q=doc._all[:,ix]
        weights=doc._idf[ix]
        weights=weights/(weights.sum()+doc._unseen*(len(query)-len(ix)))
        out[:,:,8]=(q @ (weights*(q.sum(0)==1)))[None,:]
        cov=q@weights
        out[:,:,9]=cov[:,None]+cov[None,:]-(q*weights)@q.T
    def jaccard(bits):
        # Restrict dot product to shared words while retaining full norms.
        cols=bits.sum(0)>=2
        m=bits[:,cols].astype(np.float32)
        inter=m@m.T
        counts=bits.sum(1).astype(np.float32)
        return inter/np.maximum(1.,counts[:,None]+counts[None,:]-inter)
    nonquery=doc._body.copy()
    nonquery[:,ix]=False
    out[:,:,10]=jaccard(nonquery)
    out[:,:,11]=jaccard(titlebits)
    out[np.arange(n),np.arange(n)]=0.
    np.clip(out,0.,1.,out=out)
    if x.shape!=(n,27) or not (np.isfinite(x).all() and np.isfinite(out).all()):
        raise ValueError("Malformed features")
    return x,out

def split(folder,name,expected):
    src=folder/(name+".jsonl")
    dest=folder/name
    dest.mkdir(exist_ok=True)
    if (dest/"complete.json").exists():
        spec=json.loads((dest/"complete.json").read_bytes())
        if spec["raw"]==sha(src) and spec["code"]==sha(Path(__file__)) and all(sha(dest/k)==v for k,v in spec["files"].items()):
            print("Using verified features",dest)
            return
        raise ValueError("Stale cache")
    def cache(key,shape,dtype=np.float32):
        return np.lib.format.open_memmap(dest/(key+".npy"),"w+",dtype=dtype,shape=(expected,*shape))
    xx=cache("x",(10,27))
    ll=cache("link",(10,10,12))
    y=cache("y",(10,),bool)
    valid=cache("valid",(10,),bool)
    start=time.monotonic()
    count=0
    with src.open("rb") as f:
        for i,line in enumerate(f):
            row=json.loads(line)
            q,t,b=row["q"],row["titles"],row["bodies"]
            n=len(t)
            x,l=table(q,t,b)
            if i in (0,1,100,expected-1):
                import tree_control
                if not np.array_equal(x,tree_control.features(q,t,b)):
                    raise ValueError("H10 feature mismatch")
            xx[i,:n]=x
            ll[i,:n,:n]=l
            y[i,:n]=row["y"]
            valid[i,:n]=True
            count+=1
            if count%1000==0:
                print(name,count,"elapsed",round(time.monotonic()-start,1),flush=True)
    if count!=expected or not (y.sum(1)==2).all() or y[~valid].any():
        raise ValueError("Labels/size mismatch")
    for obj in (xx,ll,y,valid):
        obj.flush()
    meta=dict(pools=count,seconds=time.monotonic()-start,raw=sha(src),code=sha(Path(__file__)),
              files={p.name:sha(p) for p in sorted(dest.glob("*.npy"))})
    (dest/"complete.json").write_text(json.dumps(meta,indent=2))
    print(dest,"done",count,round(meta["seconds"],3),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=("wiki","hotpot"),required=True)
    p.add_argument("--work",type=Path,default=Path("work"))
    a=p.parse_args()
    for s,n in zip(("train","test"),(10000,2500) if a.dataset=="wiki" else (20000,10000)):
        split(a.work/a.dataset,s,n)
