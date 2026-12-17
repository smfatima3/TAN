"""Additional controlled experiments for TAN, separate from the previous 72 fits."""
import argparse, hashlib, json, os, platform, random, time, gc, zipfile
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
import transformers
from safetensors.torch import save_file,load_file
import inputs,contextual,retrieval26,study,report,encoder_hq,hqdr,efficiency,data

MODES=['dense','self','local','knn','adaptive']
FIELDS=['f1_3','recall_3','all_3','hit_3','mrr','hit_1','ndcg_10','recall_5','mrr_10','hit_5','hit_10']
def plan(profile='full',test=False,timing=True):
    if profile not in ('smoke','full') or (test and profile=='smoke'):raise ValueError('Invalid profile or test choice')
    small=profile=='smoke'
    seeds=study.SEEDS[:1] if small else study.SEEDS
    splits=['validation','squad_dev']+(['test'] if test else [])
    jobs=[[kind,seed] for kind in ['ultra_'+m for m in MODES]+['hqdr_reimpl'] for seed in seeds]
    return dict(profile=profile,splits=splits,seeds=seeds,fit_jobs=jobs,seeded_runs=len(jobs),
                optimization_stages=len(jobs)+len(seeds),tan_epochs=1 if small else 6,
                hqdr_epochs=[1,1] if small else [20,5],codebook_size=128 if small else 15562,
                timing=timing,end_to_end_method_dataset_pairs=(16 if small else 18) if timing else 0,
                timing_warmup_passes=0 if small else 1,timing_repeats=1 if small else 3,
                timing_documents_per_domain=1 if small else 8,
                ranker_device='cpu',seed_for_timing=42,
                test_exploratory=test,bootstrap_draws=250 if small else 10000)

def summarize(split,rows,scores,out,draws):
    ids=np.array([r[2] for r in rows])
    g=np.array([r[1].sum() for r in rows])
    feasible=(g>=2)&(g<=3)
    cross=feasible & np.array([len(set(r[6][r[1]==1]))>1 for r in rows])
    primary='mrr' if split=='squad_dev' else 'f1_3'
    j=FIELDS.index(primary)
    raw=[];means=[];contrasts=[]
    v={}
    for label,by_seed in scores.items():
        a=np.stack(list(by_seed.values()))
        assert a.shape[1:]==(len(rows),len(FIELDS)) and np.isfinite(a).all()
        assert a.min()>=0 and a.max()<=1
        if split=='squad_dev':np.testing.assert_allclose(2*a[:,:,0],a[:,:,3],atol=1e-6)
        v[label]=a
        for seed,b in zip(by_seed,a):
            raw.append(dict(condition=label,seed=seed,**dict(zip(FIELDS,b.mean(0)))))
        m=a.mean(0)
        means.append(dict(condition=label,questions=len(ids),documents=len(set(ids)),
            **dict(zip(FIELDS,m.mean(0))),primary=primary,
            primary_seed_sd=a[:,:,j].mean(1).std(ddof=1) if len(a)>1 else None,
            document_macro=np.mean([m[ids==i,j].mean() for i in np.unique(ids)]),
            feasible_n=int(feasible.sum()),cross_n=int(cross.sum()),over_budget_n=int((g>3).sum()),
            all_feasible=m[feasible,2].mean() if feasible.any() else None,
            all_cross=m[cross,2].mean() if cross.any() else None))
    pairs=[('ultra_'+a,'ultra_'+b) for a,b in [('adaptive','knn'),('adaptive','self'),('adaptive','local'),
              ('knn','self'),('knn','local'),('knn','dense'),('self','dense')]]
    pairs+=[('ultra_'+k,'ultrabert') for k in MODES]
    if split!='squad_dev':
        pairs+=[(label,'hqdr_reimpl') for label in ('ultra_adaptive','ultra_knn','ultra_self','ultrabert')]
        pairs.append(('hqdr_reimpl','mpnet'))
    groups=[('all',primary,g>0)]
    if split!='squad_dev':
        groups.extend([('all','ndcg_10',g>0),('all','recall_3',g>0),('feasible','all_3',feasible),('cross','all_3',cross)])
    for group,metric,mask in groups:
        if not mask.any():continue
        k=FIELDS.index(metric)
        delta=[]
        for a,b in pairs:
            if len(scores[a])>1 and len(scores[b])>1:assert list(scores[a])==list(scores[b])
            delta.append(v[a][:,mask,k]-v[b][:,mask,k])
        ci=report.paired_ci(np.column_stack([d.mean(0) for d in delta]),ids[mask],draws=draws)
        for (a,b),d,(diff,lo,hi) in zip(pairs,delta,ci):
            contrasts.append(dict(group=group,metric=metric,left=a,right=b,questions=int(mask.sum()),
                 documents=len(set(ids[mask])),difference=diff,low=lo,high=hi,
                 paired_seed_sd=d.mean(1).std(ddof=1) if len(d)>1 else None,
                 seeds_positive=int((d.mean(1)>0).sum()) if len(d)>1 else None))
    for tag,items in [('retrieval',means),('by-seed',raw),('contrasts',contrasts)]:
        pd.DataFrame(items).to_csv(out/f'{split}-{tag}.csv',index=False)

def netfile(path,nets,save=False):
    if save:
        state={n+'.'+k:v.detach().cpu().contiguous() for n,m in nets.items() for k,v in m.state_dict().items()}
        tmp=path.with_suffix('.part')
        save_file(state,str(tmp))
        tmp.replace(path)
    else:
        state=load_file(str(path))
        for n,net in nets.items():
            net.load_state_dict({k[len(n)+1:]:v for k,v in state.items() if k.startswith(n+'.')},strict=True)
            net.eval()

def train(cache,checkpoint,cfg,device,small,docs,rows,out,resume):
    splits=cfg['splits']
    scores={s:defaultdict(dict) for s in splits}
    done=[];degree=[];trained={};cost=[]
    def record(name,seed,start,reused,params):
        done.append([name,seed])
        if device=='cuda':torch.cuda.synchronize()
        cost.append(dict(method=name,seed=seed,loaded=reused,
                    fit_seconds=None if reused else time.perf_counter()-start,parameters=params))
        print(len(done),'/',cfg['seeded_runs'],name,seed,'restored' if reused else 'fitted',flush=True)
    enc=retrieval26.Scorer('ultrabert',cache/'models26')
    cfg['encoding']={}
    batches={}
    for s in docs:
        source=[(d['texts'],d['questions']) for d in docs[s]]
        cos,stat=retrieval26.score_split(enc,source,cache,s)
        cfg['encoding'][s]=stat
        if s in splits:
            for label,pred in [('ultrabert',cos),('bm25',[r[0][:,1] for r in rows[s]])]:
                scores[s][label]['fixed']=study.metrics(rows[s],pred,extended=True)[0]
        mapped=contextual.representation(rows[s],cos,'hybrid')
        batches[s]=study.batches(mapped)
    del enc,mapped,cos
    gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    torch.set_num_threads(1)
    study.EPOCHS=cfg['tan_epochs']
    for mode in MODES:
        label='ultra_'+mode
        for seed in cfg['seeds']:
            path=checkpoint/f'{label}-{seed}.safetensors'
            start=time.perf_counter();reuse=resume and path.exists()
            if reuse:
                net=study.Ranker(mode)
                netfile(path,{'ranker':net})
            else:
                net=study.fit(mode,seed,batches['train'])
            record(label,seed,start,reuse,efficiency.count(net))
            if not reuse:netfile(path,{'ranker':net},True)
            for split in splits:
                if mode=='adaptive':net.reset_degree_stats()
                scores[split][label][seed]=study.predict(net,batches[split],rows[split],extended=True)[0]
                if mode=='adaptive':
                    st=net.degree_stats()
                    assert st['nodes']==sum(len(r[1]) for r in rows[split])
                    degree.append(dict(split=split,seed=seed,**{k:st[k] for k in ['nodes','edges','mean_degree']},
                                         **{'k'+str(k):n for k,n in enumerate(st['degree_counts'])}))
            if seed==42:trained[label]=net
    del batches
    torch.set_num_threads(2)
    enc=encoder_hq.MPNet(cache,device)
    code=enc.codebook(cache,small)
    assert len(code)==cfg['codebook_size']
    hq={};cfg['mpnet_truncations']={}
    for s in docs:
        if s=='squad_dev':continue
        hq[s]=[];pred=[]
        for i,d in enumerate(docs[s]):
            pack=enc.document(d)
            pack['graph']=hqdr.graph(pack)
            if s=='train':pack['labels']=torch.as_tensor(d['targets'],device=device,dtype=torch.bool)
            else:pred.extend((pack['q']@pack['x'][1+pack['ns']:].T).cpu().numpy())
            hq[s].append(pack)
            if (i+1)%50==0:print('MPNet',s,i+1,flush=True)
        cfg['mpnet_truncations'][s]=sum(t['clipped'] for t in hq[s])
        if s!='train':scores[s]['mpnet']['fixed']=study.metrics(rows[s],pred,extended=True)[0]
    del enc
    losses=[]; mix=[]
    for seed in cfg['seeds']:
        path=checkpoint/f'hqdr-{seed}.safetensors'
        history=path.with_suffix('.json')
        start=time.perf_counter();reuse=resume and path.exists() and history.exists()
        if reuse:
            back=hqdr.Backbone(768).to(device); head=hqdr.Head(768).to(device)
            netfile(path,{'backbone':back,'head':head})
            this=json.loads(history.read_text())
        else:
            this=[]
            back,head=hqdr.fit(hq['train'],code,seed,small,this)
        record('hqdr_reimpl',seed,start,reuse,efficiency.count(back)+efficiency.count(head))
        if not reuse:
            netfile(path,{'backbone':back,'head':head},True)
            history.write_text(json.dumps(this,allow_nan=False))
        losses.extend(this)
        mix.append(dict(seed=seed,phi=back.mix.sigmoid().item(),alpha=head.mix.sigmoid().item()))
        with torch.no_grad():
            for s in splits:
                if s=='squad_dev':continue
                pred=[row for d in hq[s] for row in hqdr.infer(back,head,d).cpu().numpy()]
                scores[s]['hqdr_reimpl'][seed]=study.metrics(rows[s],pred,extended=True)[0]
        if seed==42:timed=(back.cpu(),head.cpu())
    assert done==cfg['fit_jobs']
    cfg.update(completed_runs=len(done),restored_runs=sum(r['loaded'] for r in cost),hqdr_mix=mix)
    for key,values in [('adaptive-degrees',degree),('hqdr-losses',losses),('training',cost)]:
        pd.DataFrame(values).to_csv(out/(key+'.csv'),index=False)
    for s in splits:summarize(s,rows[s],scores[s],out,cfg['bootstrap_draws'])
    return trained,timed

def run(profile='smoke',cache='cache',root='experiments',test=False,timing=True,resume=True):
    t=time.perf_counter()
    cfg=plan(profile,test,timing)
    small=profile=='smoke'
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    root=Path(root)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    libs=dict(torch=str(torch.__version__),transformers=transformers.__version__,python=platform.python_version(),
              numpy=np.__version__,pandas=pd.__version__,sklearn=study.sklearn.__version__)
    home=Path(__file__).parent
    files=['study.py','inputs.py','data.py','contextual.py','retrieval26.py','report.py','hqdr.py',
           'encoder_hq.py','extension.py','models.json','hq_models.json','efficiency.py']
    hashes={f:hashlib.sha256((home/f).read_bytes()).hexdigest() for f in files}
    architecture=torch.cuda.get_device_name() if device=='cuda' else platform.processor()
    cfg.update(versions=libs,device=device,hardware=architecture,platform=platform.platform(),
               source=hashes,model_pins={**encoder_hq.PINS,**{k:retrieval26.MODELS[k] for k in ['ultrabert','ettin']}},
               qasper_revision=data.REVISION,squad_sha256=contextual.SQUAD_SHA,coverage={},
               mpnet_max_tokens=384,ultrabert_max_tokens=256,ettin_pair_max_tokens=512,
               timing_cpu_threads=1,created_utc=datetime.now(timezone.utc).isoformat())
    key=hashlib.sha256(json.dumps([hashes,libs,device,architecture,profile],sort_keys=True).encode()).hexdigest()[:20]
    checkpoint=root/'weights'/key
    checkpoint.mkdir(parents=True,exist_ok=True)
    out=root/(profile+('-test-' if test else '-dev-')+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True,exist_ok=False)
    print('Plan',cfg['seeded_runs'],'runs.',cfg['optimization_stages'],'optimization stages.',flush=True)
    print('Output',out,flush=True)
    seen=set();docs={};rows={}
    for s in ['train']+cfg['splits']:
        docs[s],rows[s],cfg['coverage'][s]=inputs.read(cache,s,small,seen)
        if not small:assert len(rows[s])==dict(train=2098,validation=888,squad_dev=10570,test=1309)[s]
    trained,(back,head)=train(cache,checkpoint,cfg,device,small,docs,rows,out,resume)
    cfg['status']='accuracy_complete'
    (out/'plan.json').write_text(json.dumps(cfg,indent=2,allow_nan=False))
    if timing:
        torch.set_num_threads(1)
        timing_data,timing_rows=efficiency.run(cache,docs,trained,back,head,device,small)
        assert sum(r['stage']=='end_to_end' for r in timing_data)==cfg['end_to_end_method_dataset_pairs']
        for f,items in [('efficiency',timing_data),('efficiency-trials',timing_rows)]:
            pd.DataFrame(items).to_csv(out/(f+'.csv'),index=False)
    cfg['elapsed_seconds']=time.perf_counter()-t
    cfg['status']='complete'
    (out/'plan.json').write_text(json.dumps(cfg,indent=2,allow_nan=False))
    bundle=out/('TAN-extension-'+out.name+'.zip')
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in ('.csv','.json'):z.write(p,p.name)
    with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
    (home/'latest.txt').write_text(str(bundle.resolve()),encoding='utf8')
    print('Verified bundle',bundle,flush=True)
    return bundle

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--cache',default='cache')
    a.add_argument('--root',default='experiments')
    a.add_argument('--profile',choices=['smoke','full'],default='smoke')
    a.add_argument('--test',action='store_true')
    a.add_argument('--skip-timing',action='store_true')
    a.add_argument('--fresh',action='store_true')
    args=a.parse_args()
    run(args.profile,args.cache,args.root,args.test,not args.skip_timing,not args.fresh)
