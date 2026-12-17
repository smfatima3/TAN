"""Latency from in-memory raw text to top three, with loaded models and no score cache."""
import gc,time,random
import torch
import numpy as np
import data,study,retrieval26,encoder_hq,hqdr
from collections import Counter
import math
from sklearn.feature_extraction.text import TfidfVectorizer

def bm25(texts,q):
    analyze=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b').build_analyzer()
    docs=[Counter(analyze(t)) for t in texts]
    lens=np.array([sum(d.values()) for d in docs])
    df=Counter(k for d in docs for k in d)
    inv={t:np.log(1+(len(docs)-n+.5)/(n+.5)) for t,n in df.items()}
    denom=1.2*(.25+.75*lens/max(1.,lens.mean()))
    words=set(analyze(q))
    return np.array([sum(inv[w]*2.2*d[w]/(d[w]+denom[i]) for w in sorted(words.intersection(d)))
                     for i,d in enumerate(docs)])

def sample(docs,small):
    ordered=sorted(docs,key=lambda d:len(d['texts']))
    if small:ordered=ordered[:1]
    points=np.linspace(0,len(ordered)-1,min(8,len(ordered)),dtype=int)
    rng=random.Random(141)
    chosen=[]
    for i in points:
        d=ordered[i]
        # Smoke times only five paragraphs. Full timings always use all paragraphs.
        n=5 if small else len(d['texts'])
        chosen.append(dict(texts=d['texts'][:n],questions=[rng.choice(d['questions'])],sec=d['sec'][:n],
                           sections=d['sections'],title=d['title']))
    return chosen

def batch(d,sim):
    x,_=data.features(d['texts'],d['questions'],d['sections'],d['sec'])
    z=np.concatenate([x,sim[...,None],(sim-sim.mean(1,keepdims=True))[...,None]],-1)
    return torch.from_numpy(z.astype('float32')),torch.ones(z.shape[:2],dtype=torch.bool),torch.from_numpy(d['sec'])[None]

def count(m):
    return sum(t.numel() for t in m.parameters())

def rank(pred):
    a=np.asarray(pred).ravel()
    if len(a)==0 or not np.isfinite(a).all():raise ValueError('Invalid timing output')
    return np.argsort(-a,kind='stable')[:3]

@torch.inference_mode()
def run(cache,raw,rankers,back,head,device,small):
    out=[]; raw_times=[]
    sets={s:sample(raw[s],small) for s in ['validation','squad_dev']}
    repeats,warm=(1,0) if small else (3,1)
    def clean():
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    def measure(split,name,fn,params,stage='end_to_end',gpu=False):
        items=sets[split]
        def sync():
            if gpu:torch.cuda.synchronize()
        for _ in range(warm):
            for i,d in enumerate(items):fn(i,d)
        sync()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
            start_mem=torch.cuda.memory_allocated()
        elapsed=[]
        for trial in range(repeats):
            for i,d in enumerate(items):
                sync()
                begin=time.perf_counter_ns()
                ret=fn(i,d)
                sync()
                ms=(time.perf_counter_ns()-begin)/1.e6
                del ret
                elapsed.append(ms)
                raw_times.append(dict(split=split,method=name,stage=stage,sample=i,trial=trial,
                                      candidates=len(d['texts']),milliseconds=ms))
        peak=torch.cuda.max_memory_allocated() if gpu else None
        out.append(dict(split=split,method=name,stage=stage,device='cuda+cpu' if gpu else 'cpu',
                        documents=len(items),trials=len(elapsed),median_ms=float(np.median(elapsed)),
                        p95_ms=float(np.percentile(elapsed,95)),queries_per_second=1000/np.mean(elapsed),
                        parameters=params,peak_cuda_mib=peak/2**20 if gpu else None,
                        incremental_cuda_mib=(peak-start_mem)/2**20 if gpu else None))
        print('Timing',split,name,stage,round(out[-1]['median_ms'],2),'ms',flush=True)
    for split in sets:
        measure(split,'bm25',lambda i,d:rank(bm25(d['texts'],d['questions'][0])),0)
    gpu=device=='cuda'
    clean()
    for key in (['ultrabert'] if small else ['ultrabert','ettin']):
        model=retrieval26.Scorer(key,cache/'models26')
        def sim(d):return model.score(d['questions'],d['texts'])[0]
        for split,items in sets.items():
            measure(split,key,lambda i,d:rank(sim(d)),count(model.net),gpu=gpu)
            if key!='ultrabert':continue
            ready=[batch(d,sim(d)) for d in items]
            for name,net in rankers.items():
                net.eval()
                if hasattr(net,'_degree_counts'):del net._degree_counts
                measure(split,name,lambda i,d:rank(net(*batch(d,sim(d))).numpy()),count(model.net)+count(net),gpu=gpu)
                measure(split,name,lambda i,d:rank(net(*ready[i]).numpy()),count(net),'head_only')
                if net.mode in ('knn','adaptive','local'):
                    projected=[(net.project(net.input(x)),mask,sec) for x,mask,sec in ready]
                    def graph(i,d):
                        z,mask,sec=projected[i]
                        idx,valid=study.edges(z,mask,sec,net.mode)
                        return study.pool(z,idx,valid)
                    measure(split,name,graph,0,'graph_only')
        del model
        clean()
    mp=encoder_hq.MPNet(cache,device)
    def dense(i,d):
        x=mp.encode(d['texts']+d['questions'],cached=False)[0].to(device)
        return rank((x[-1:]@x[:-1].T).cpu().numpy())
    measure('validation','mpnet',dense,count(mp.net),gpu=gpu)
    back.to(device).eval();head.to(device).eval()
    def hierarchical(i,d):
        b=mp.document(d,cached=False)
        b['graph']=hqdr.graph(b)
        return rank(hqdr.infer(back,head,b).cpu().numpy())
    measure('validation','hqdr_reimpl',hierarchical,count(mp.net)+count(back)+count(head),gpu=gpu)
    return out,raw_times
