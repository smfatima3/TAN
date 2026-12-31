"""Descriptive decomposition on identical predicted correct anchors. No fitting."""
import argparse, json
from pathlib import Path
import numpy as np

def compare(z,mask):
    y=z['y']>0
    r=np.arange(len(y))
    row={}
    names=['control','revised']
    first,correct,rank,nll={},{},{},{}
    for arm in names:
        pick=z[arm+'_joint']
        first[arm]=pick[...,0]
        correct[arm]=y[r,first[arm]]
        keep=y[None,:,:] & (first[arm][:,:,None]!=np.arange(y.shape[1]))
        c=z[arm+'_second'].astype(float)
        score=np.where(keep,c,-np.inf).max(2)
        rank[arm]=(c>score[:,:,None]).sum(2)+1
        # Resolve tied scores in ascending passage index as in argmax.
        target=keep.argmax(2)
        rank[arm]+=((c==score[:,:,None]) & (np.arange(y.shape[1])<target[:,:,None])).sum(2)
        nll[arm]=np.logaddexp.reduce(c,axis=2)-score
        if not np.all((rank[arm][correct[arm]]==1)==y[r,pick[...,1]][correct[arm]]):
            raise ValueError('Rank disagreement')
    same=mask[None,:] & correct['control'] & (first['control']==first['revised'])
    row['same_correct_count']=int(same.sum())
    for arm in names:
        active=mask[None,:]&correct[arm]
        row[arm]=dict(first_errors=int((mask[None,:]&~correct[arm]).sum()),
                      second_errors=int((active&(rank[arm]>1)).sum()),
                      runner_up=int((active&(rank[arm]==2)).sum()),
                      same_correct_accuracy=100.*float((rank[arm][same]==1).mean()),
                      same_correct_nll=float(nll[arm][same].mean()))
    row['gains']=int((same&(rank['control']>1)&(rank['revised']==1)).sum())
    row['losses']=int((same&(rank['control']==1)&(rank['revised']>1)).sum())
    row['rescued_runner_up']=int((same&(rank['control']==2)&(rank['revised']==1)).sum())
    row['new_runner_up_error']=int((same&(rank['control']==1)&(rank['revised']==2)).sum())
    return row

def run(ds, results, output):
    with np.load(results/ds/'scores.npz',allow_pickle=False) as f:z=dict(f)
    res={'all':compare(z,np.ones(len(z['types']),bool))}
    for t in np.unique(z['types']):res[str(t)]=compare(z,z['types']==t)
    dest=output/ds
    dest.mkdir(exist_ok=True,parents=True)
    main=json.loads((dest/'eval.json').read_bytes())
    for t,row in res.items():
        cohort=main['results']['all' if t=='all' else 'type_'+t]
        baseline=cohort['contrasts']['revised_joint_minus_control_joint']
        assert (row['same_correct_count'],row['gains'],row['losses'])==tuple(baseline[k] for k in ['same_correct_anchor_rows','gains_same_correct_anchor','losses_same_correct_anchor'])
        for arm in ('control','revised'):
            err=row[arm]['first_errors']+row[arm]['second_errors']
            assert abs(100*(1-err/(5*cohort['questions']))-cohort['means'][arm+'_joint']['complete2'])<1e-7
    (dest/'partner.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(ds,res['all'])

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Diagnostic assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=("wiki", "hotpot"))
    args = parser.parse_args()
    for name in ([args.dataset] if args.dataset else ("wiki", "hotpot")):
        run(name, args.results, args.out)
