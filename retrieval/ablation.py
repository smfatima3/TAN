"""Exploratory retraining on the same rows with both heading features zeroed."""
from pathlib import Path
import json
import numpy as np
import torch
from study import fit, predict, batches, SEEDS
from report import paired_ci


def run(data, out, seeds=SEEDS):
    torch.set_num_threads(1)
    groups = {s: batches(rows) for s, rows in data.items()}
    for split in groups:
        for _, x, _, _, _, alt in groups[split]:
            x[...,8:] = 0
            alt[...,8:] = 0
    for seed in seeds:
        for mode in ('self','knn'):
            net = fit(mode,seed,groups['train'])
            for split in data:
                if split == 'train':
                    continue
                scores,_ = predict(net,groups[split],data[split])
                np.save(Path(out)/f'{split}-{mode}-body-{seed}.npy',scores)
                print('No title',seed,mode,split,scores.mean(0),flush=True)


def summarize(folder, split, out):
    path=Path(folder)
    dest=Path(out)
    with np.load(path/f'{split}.npz') as f:
        ids=f['meta'][:,0]
    seeds=json.loads((path/'run.json').read_text())['seeds']
    samples={}
    result={}
    for mode in ('self','knn'):
        samples[mode]=np.stack([np.load(path/f'{split}-{mode}-{s}.npz')[mode] for s in seeds])
        samples[mode+'_body']=np.stack([np.load(path/f'{split}-{mode}-body-{s}.npy') for s in seeds])
    result['metrics']={k:dict(mean=v.mean(axis=(0,1)).tolist(),f1_by_seed=v[:,:,0].mean(1).tolist())
                       for k,v in samples.items()}
    f={k:v[:,:,0].mean(0) for k,v in samples.items()}
    delta={'tan_minus_self_no_titles':f['knn_body']-f['self_body'],
           'title_gain_tan':f['knn']-f['knn_body'],'title_gain_self':f['self']-f['self_body']}
    delta['difference_in_differences']=delta['title_gain_tan']-delta['title_gain_self']
    ci=paired_ci(np.stack(list(delta.values()),axis=1),ids)
    result['paired_f1']={k:v.tolist() for k,v in zip(delta,ci)}
    (dest/f'{split}-titles.json').write_text(json.dumps(result,indent=2))
    if split=='test':
        macros=[]
        for k,name in [('self','Self'),('knn','Tan')]:
            m=result['metrics'][k+'_body']['mean'][0]*100
            macros.append('\\newcommand{\\'+name+'Body}{%.2f}'%m)
        for k,name in zip(delta,['BodyDiff','TitleTan','TitleSelf','Interaction']):
            m,lo,hi=100*np.array(result['paired_f1'][k])
            macros.append('\\newcommand{\\'+name+'}{$%+.2f$}'%m)
            macros.append('\\newcommand{\\'+name+'CI}{$[%.2f, %.2f]$}'%(lo,hi))
        (dest/'titles.tex').write_text('\n'.join(macros)+'\n')
    print('Heading ablation',split,result['paired_f1'])


if __name__=='__main__':
    import sys
    summarize('run','validation','results')
    if '--test' in sys.argv:
        summarize('run','test','results')
