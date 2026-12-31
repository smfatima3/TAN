"""Fixed split preparation, train-only teacher, and paired training data."""
import time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import h6_hotpot as hp
import h9_data as sample
import h9_run as old
import h9_encoder as enc
import h5_data as data
import h5_run as prev
import h3_run as br
import p1_features
import p2_data
import p3_split
import p3_pilot
import p3_teacher
import p3_loss


def store_features(root,rows,index):
    n=len(rows)
    graph=[]
    nodes=np.zeros((n,10,27),np.float32)
    links=np.zeros((n,10,10,12),np.float32)
    valid=np.zeros((n,10),bool)
    y=valid.copy()
    for j,item in enumerate(rows):
        r=hp.row_for(item,j,lambda s:index.setdefault(s,len(index)))
        titles,bodies,_=sample.aligned(item,r,index)
        x,l=p1_features.table(item['question'],titles,bodies)
        m=len(titles)
        nodes[j,:m]=x
        links[j,:m,:m]=l
        valid[j,:m]=True
        y[j,:m]=r['y']
        graph.append(r)
        if j%2000==0:
            print('Verified candidate inputs',j,n,flush=True)
    return graph,(nodes,links,valid,y)

def tokenize(root,texts,groups):
    # Use identical token windows during cached warm-up and full joint training.
    folder=root/'enc-bge'
    folder.mkdir(exist_ok=True)
    tok=enc._obtain(folder,'bge')
    items=enc._inputs(texts,groups,'bge')
    qids={r['qi'] for rs in groups.values() for r in rs}
    ids=[]
    counts=Counter()
    for start in range(0,len(items),512):
        for row in tok.encode_batch(items[start:start+512]):
            q=len(ids) in qids
            cap=32 if q else 96
            arr=np.asarray(row.ids[:cap],np.int32)
            if len(row.ids)>cap:
                counts['q' if q else 'p']+=1
            arr[-1]=102
            ids.append(arr)
    order=np.argsort([len(x) for x in ids],kind='stable')
    np.save(folder/'order.npy',order)
    for i in range(0,len(order),enc.BLOCK):
        ix=order[i:i+enc.BLOCK]
        width=(len(ids[ix[-1]])+7)//8*8
        a=np.full((len(ix),width),-1,np.int32)
        for j,k in enumerate(ix):
            a[j,:len(ids[k])]=ids[k]
        np.save(folder/f'tokens-{i}.npy',a)
    br.write_json(root/'encoding.json',dict(pinned=enc.MODELS['bge'],truncated=counts,
                  query_prefix=enc.PREFIX,query_limit=32,passage_limit=96,texts=len(texts)))

def prepare(root,ds):
    if (root/'pilot.json').exists():
        return
    start=time.monotonic()
    (root/'checkpoints').mkdir(exist_ok=True,parents=True)
    train,test,info=p3_split.load(root,ds)
    br.write_json(root/'split.json',info)
    index={}
    groups={}
    types=np.asarray([r['type'] for r in train])
    groups['train'],tr=store_features(root,train,index)
    report=p3_pilot.check(tr,types,p3_split.N_VALID[ds])
    br.write_json(root/'preflight.json',report)
    print('Pilot validation',ds,report['means'],flush=True)
    models=p3_teacher.fit(*tr)
    p3_teacher.save(models,root/'teacher.npz')
    teacher=p3_teacher.predict(models,*tr[:3],anchors=tr[3])['teacher']
    assert ((teacher>-5.e7).sum(-1)[tr[3]]==np.repeat(tr[2].sum(1)-1,2)).all()
    np.savez(root/'p3-train.npz',nodes=tr[0],links=tr[1],teacher=teacher,types=types)
    del tr,teacher
    groups['holdout'],te=store_features(root,test,index)
    np.savez(root/'p3-holdout.npz',nodes=te[0],links=te[1])
    np.savez(root/'targets.npz',y=te[3],lengths=te[2].sum(1),types=np.asarray([r['type'] for r in test]),
             **p3_teacher.predict(models,*te[:3]))
    old.save_rows(root,groups)
    qa=[dict(question=r['question'],answer=r['answer'],context=list(zip(r['context']['title'],r['context']['sentences']))) for r in test]
    br.write_json(root/'qa-input.json',qa)
    tokenize(root,list(index),groups)
    report.update(cpu_seconds=time.monotonic()-start,split=data.sha(root/'split.json'),
                  teacher_weights=data.sha(root/'teacher.npz'))
    br.write_json(root/'pilot.json',report)

def load(root,split):
    rows=data.load(root,split,np.load(root/'bge.npy',mmap_mode='r'))
    qt,pt=p2_data._bge_tokens(root,split)
    with np.load(root/('p3-'+split+'.npz')) as z:
        arr=dict(z)
    return rows,qt,pt,arr

def batches(cache,device,training,bs,indices=None):
    rows,qt,pt,arr=cache
    ids=np.arange(len(rows)) if indices is None else indices
    br.BATCH['hotpot']=bs
    result=[]
    for idx,inputs,y,aux,g,edge in prev.batches('hotpot',[rows[j] for j in ids],device,training):
        i=ids[idx]
        n=inputs[3].shape[1]
        def t(a,typ=torch.float32):
            return torch.from_numpy(a).to(device=device,dtype=typ)
        extra=(t(arr['nodes'][i,:n]),t(arr['links'][i,:n,:n]),
               t(qt[i],torch.long),t(pt[i,:n],torch.long))
        teacher=t(arr['teacher'][i,:n,:n]) if training else None
        result.append((idx,(*inputs,*extra),y,aux,g,edge,teacher))
    return result
