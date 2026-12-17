"""Run the two-corpus matrix. Corpus choice changes evaluation only."""
import argparse, json, os, platform, time, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import pandas as pd
import study, contextual, report, controls, ablation, coverage_groups, retrieval26

TRACKS=('body','hybrid')
MODES=('dense','self','local','knn')
BASE=('tfidf','bm25','minilm')
METRICS=['f1_3','recall_3','all_3','hit_3','mrr','hit_1','ndcg_10','recall_5','mrr_10','hit_5','hit_10']


def plan(profile,test=False,recent='dense'):
    new=retrieval26.POLICIES[recent]
    if profile not in ('smoke','baselines','transfer','full'):
        raise ValueError('Unknown profile')
    if test and profile!='full':
        raise ValueError('Only the fixed full study opens the QASPER test split.')
    paper=profile in ('smoke','full')
    seeds={'smoke':[42],'baselines':[]}.get(profile,study.SEEDS)
    evaluations=['validation']+(['test'] if test else [])+['squad_dev']
    jobs=[]
    for seed in seeds:
        if paper:
            jobs.extend(('paper',m,seed) for m in study.MODES)
        jobs.extend((t,m,seed) for t in TRACKS for m in MODES)
    if paper:
        jobs.extend([('tree','body',42),('tree','full',42)])
    assert len(set(jobs))==len(jobs)
    return dict(profile=profile,seeds=seeds,paper=paper,recent=recent,models_2026=list(new),epochs=1 if profile=='smoke' else 6,
                evaluations=evaluations,fit_jobs=jobs,fits=len(jobs),tree_fits=2*int(paper),
                neural_fits=len(jobs)-2*int(paper),frozen_and_lexical_evaluations=(len(BASE)+len(new))*len(evaluations),
                intervention_evaluations=5*len(seeds)*(len(evaluations)-1)*int(paper))


def plus_hit(matrix):
    # MRR per query is reciprocal rank of its first relevant paragraph.
    return np.column_stack([matrix,(matrix[:,4]==1.).astype(float)])


def graph_effects(scores,split,ids,feasible,across,draws=10000):
    """Pair seeds and questions first, then resample whole documents."""
    records=[]
    tracks=[t for t in ('paper','body','hybrid') if t+'_knn' in scores]
    if not tracks:
        return records
    seeds=list(scores[tracks[0]+'_knn'])
    full=np.ones(len(ids),dtype=bool)
    specs=[('mrr',full)] if split=='squad_dev' else [
        ('f1_3',full),('recall_3',full),('all_3',feasible),('all_3',feasible & across)]
    groups=['all'] if split=='squad_dev' else ['all','all','feasible_multi','cross_feasible_multi']
    gaps={}
    for track in tracks:
        tan,control=(scores[track+'_'+m] for m in ('knn','self'))
        assert set(tan)==set(control)==set(seeds)
        gaps[track]=np.stack([tan[s]-control[s] for s in seeds])
    if 'hybrid' in gaps and 'body' in gaps:
        gaps['hybrid_minus_body']=gaps['hybrid']-gaps['body']
    for (metric,mask),group in zip(specs,groups):
        if not mask.any():
            continue
        ix=METRICS.index(metric)
        delta=np.stack([v[:,mask,ix] for v in gaps.values()],axis=2)
        ci=report.paired_ci(delta.mean(0),ids[mask],draws=draws)
        for i,(label,(d,lo,hi)) in enumerate(zip(gaps,ci)):
            records.append(dict(split=split,metric=metric,group=group,effect=label,
                documents=len(np.unique(ids[mask])),questions=int(mask.sum()),
                difference=d,low=lo,high=hi,
                seed_sd=delta[:,:,i].mean(1).std(ddof=1) if len(seeds)>1 else None))
    return records


def summarize(rows,scores,split,folder,small):
    ids=np.array([r[2] for r in rows])
    entries=[]
    diagnostics=[]
    sizes=np.array([r[1].sum() for r in rows])
    across=np.array([len(set(r[6][r[1]==1]))>1 for r in rows])
    feasible=(sizes>=2)&(sizes<=3)
    primary='mrr' if split=='squad_dev' else 'f1_3'
    idx=METRICS.index(primary)
    for label,v in scores.items():
        a=np.asarray(list(v.values()))
        assert a.shape[1:]==(len(rows),len(METRICS))
        assert np.isfinite(a).all() and 0<=a.min()<=a.max()<=1
        if split=='squad_dev':
            np.testing.assert_allclose(2*a[:,:,0],a[:,:,3],atol=1e-6)
        qmean=a.mean(axis=0)
        docmeans=np.array([qmean[ids==pid].mean(axis=0) for pid in np.unique(ids)])
        diagnostics.append(dict(split=split,condition=label,questions=len(rows),documents=len(docmeans),
            doc_macro_mrr=docmeans[:,4].mean(),doc_macro_f1_3=docmeans[:,0].mean(),
            feasible_multi_n=int(feasible.sum()),cross_feasible_n=int((across&feasible).sum()),
            feasible_multi_all_3=qmean[feasible,2].mean() if feasible.any() else None,
            cross_feasible_all_3=qmean[across&feasible,2].mean() if (across&feasible).any() else None,
            over_budget_n=int((sizes>3).sum()),
            primary_seed_sd=a[:,:,idx].mean(1).std(ddof=1) if len(v)>1 else None))
        for label_seed,m in zip(v,a.mean(1)):
            entries.append(dict(split=split,condition=label,seed=label_seed,
                                **dict(zip(METRICS,m))))
    pd.DataFrame(diagnostics).to_csv(folder/f'{split}-diagnostics.csv',index=False)
    frame=pd.DataFrame(entries)
    frame.to_csv(folder/f'{split}-by-seed.csv',index=False)
    avg=frame.groupby(['split','condition'],as_index=False)[METRICS].mean()
    avg.to_csv(folder/f'{split}-retrieval.csv',index=False)
    pairs=[('minilm','bm25'),('minilm','tfidf')]
    new=[k for k in retrieval26.MODELS if k in scores]
    pairs.extend(('minilm',k) for k in new)
    if 'paper_knn' in scores:
        pairs.extend(('paper_knn',k) for k in [*new,'minilm','paper_self','paper_local','paper_dense'])
    if 'hybrid_knn' in scores:
        pairs.extend(('hybrid_knn',k) for k in new)
        for t in TRACKS:
            pairs.extend([(t+'_knn',t+'_'+c) for c in ('self','local','dense')])
        pairs.extend([('hybrid_'+c,'body_'+c) for c in MODES])
        pairs.append(('hybrid_knn','minilm'))
    diffs=[]
    for left,right in pairs:
        a,b=scores[left],scores[right]
        if len(a)>1 and len(b)>1:
            assert list(a.keys())==list(b.keys())
        diffs.append(np.asarray(list(a.values()))[:,:,idx].mean(0)-
                     np.asarray(list(b.values()))[:,:,idx].mean(0))
    ci=report.paired_ci(np.stack(diffs,axis=1),ids,draws=250 if small else 10000)
    out=pd.DataFrame([dict(split=split,primary=primary,left=l,right=r,difference=d,low=lo,high=hi)
                      for (l,r),(d,lo,hi) in zip(pairs,ci)])
    out.to_csv(folder/f'{split}-contrasts.csv',index=False)
    effects=graph_effects(scores,split,ids,feasible,across,draws=250 if small else 10000)
    if effects:
        pd.DataFrame(effects).to_csv(folder/f'{split}-graph-effects.csv',index=False)
    print(split,primary,'·',len(rows),'questions in',len(set(ids)),'documents',flush=True)


def run(profile='smoke',test=False,cache='cache',root='runs',recent='dense'):
    cfg=plan(profile,test,recent)
    print('Planned fits',cfg['fits'],'mode',profile,flush=True)
    small=profile=='smoke'
    root=Path(root)/(profile+'-'+recent+('-test' if test else '-dev'))
    raw=root/'scratch'
    dest=root/'results'
    for p in (raw,dest):
        p.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    study.EPOCHS=cfg['epochs']
    torch.set_num_threads(min(2,os.cpu_count() or 1))
    encoder=contextual.Encoder(cache)
    seen=set()
    docs,cos,coverage={},{},{}
    splits=cfg['evaluations']
    for s in ((['train'] if cfg['seeds'] else [])+splits):
        docs[s],cos[s],coverage[s]=contextual.prepare(cache,s,small,seen,encoder)
    cfg.update(coverage=coverage,encoder=contextual.ENCODER,encoder_revision=contextual.REVISION,
               width=contextual.WIDTH,encoder_device=encoder.device,torch=str(torch.__version__),
               python=platform.python_version(),qasper_revision=data_revision(),
               squad_sha256=contextual.SQUAD_SHA)
    del encoder
    scores={s:defaultdict(dict) for s in splits}
    finished=[]
    for s in splits:
        for key,values in [('tfidf',[r[0][:,0] for r in docs[s]]),
                           ('bm25',[r[0][:,1] for r in docs[s]]),('minilm',cos[s])]:
            scores[s][key]['fixed']=study.metrics(docs[s],values,extended=True)[0]
    cfg['performance_2026']=retrieval26.evaluate(cfg['models_2026'],cache,splits,small,docs,scores,study.metrics)
    cfg['revisions_2026']={k:retrieval26.MODELS[k] for k in cfg['models_2026']}
    if cfg['performance_2026']:
        pd.DataFrame(cfg['performance_2026']).to_csv(dest/'2026-runtime.csv',index=False)
    torch.set_num_threads(1)
    for track in TRACKS if cfg['seeds'] else []:
        mapped={s:contextual.representation(docs[s],cos[s],track) for s in docs}
        groups={s:study.batches(rows) for s,rows in mapped.items()}
        for seed in cfg['seeds']:
            for mode in MODES:
                net=study.fit(mode,seed,groups['train'])
                for s in splits:
                    z,_=study.predict(net,groups[s],mapped[s],extended=True)
                    scores[s][track+'_'+mode][seed]=z
                    if s!='squad_dev' and track=='body' and mode in ('self','knn'):
                        # These are exactly the original title ablations. Fit only once.
                        np.save(raw/f'{s}-{mode}-body-{seed}.npy',z[:,:5])
                finished.append((track,mode,seed))
                print('Fit',len(finished),'/',cfg['fits'],track,mode,seed,flush=True)
        del mapped,groups
    if cfg['paper']:
        qasper={k:v for k,v in docs.items() if k!='squad_dev'}
        study.run(qasper,{s:coverage[s] for s in qasper},raw,seeds=cfg['seeds'],extended_scores=scores)
        controls.run(qasper,raw,extended_scores=scores)
        finished.extend(('paper',m,seed) for seed in cfg['seeds'] for m in study.MODES)
        finished.extend([('tree','body',42),('tree','full',42)])
        for s in splits:
            if s=='squad_dev':
                continue
            report.summarize(raw,s,dest)
            ablation.summarize(raw,s,dest)
            coverage_groups.summarize(raw,s,dest)
        if test:
            import tables,subprocess,sys
            tables.write(dest,dest)
            subprocess.run([sys.executable,'manuscript_values.py',str(dest),str(dest)],check=True)
    for s in splits:
        summarize(docs[s],scores[s],s,dest,small)
    assert sorted(finished)==sorted(cfg['fit_jobs'])
    cfg.update(completed_fits=len(finished),elapsed_seconds=round(time.perf_counter()-start,2))
    (dest/'plan.json').write_text(json.dumps(cfg,indent=2,allow_nan=False))
    bundle=root/'aggregate.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.iterdir()):
            if p.suffix in ('.json','.csv','.pdf','.tex'):
                z.write(p,p.name)
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
    print('Completed',len(finished),'fits. Aggregate bundle',bundle,flush=True)


def data_revision():
    from data import REVISION
    return REVISION


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--profile',choices=['baselines','smoke','transfer','full'],default='smoke')
    p.add_argument('--test',action='store_true')
    p.add_argument('--cache',default='cache')
    p.add_argument('--recent',choices=list(retrieval26.POLICIES),default='dense')
    p.add_argument('--root',default='runs')
    a=p.parse_args()
    run(a.profile,a.test,a.cache,a.root,a.recent)
