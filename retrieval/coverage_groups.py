"""Exploratory slices that separate the number of targets from their locations."""
from pathlib import Path
import json
import numpy as np
from report import paired_ci


def summarize(path, split, dest):
    path = Path(path)
    seeds = json.loads((path/'run.json').read_text())['seeds']
    with np.load(path/f'{split}.npz') as raw:
        ids, _, partial, count, _, sections = raw['meta'].T
    metrics = {}
    for variant in ('self','knn'):
        rows = []
        for seed in seeds:
            with np.load(path/f'{split}-{variant}-{seed}.npz') as f:
                rows.append(f[variant])
        metrics[variant] = np.mean(rows,axis=0)
    groups = {'cross_feasible':(sections>1)&(count<=3),
              'cross_over_budget':(sections>1)&(count>3),
              'two_within':(count==2)&(sections==1),
              'two_cross':(count==2)&(sections==2),
              'two_cross_exact':(count==2)&(sections==2)&(partial==0),
              'two_within_exact':(count==2)&(sections==1)&(partial==0)}
    result = {}
    for label, use in groups.items():
        if not use.any():
            continue
        f = metrics['knn'][use]
        ref = metrics['self'][use]
        ci = paired_ci((f-ref)[:,[0,2]], ids[use])
        result[label] = dict(questions=int(use.sum()),papers=len(np.unique(ids[use])),
                             tan=f.mean(0).tolist(), self=ref.mean(0).tolist(),
                             f1_delta_ci=ci[0].tolist(), complete_delta_ci=ci[1].tolist())
    (Path(dest)/f'{split}-coverage.json').write_text(json.dumps(result,indent=2))
    for key, r in result.items():
        print(split,key,r['questions'],round(r['tan'][2]*100,3),np.round(np.array(r['f1_delta_ci'])*100,3))


if __name__=='__main__':
    import sys
    summarize('run','validation','results')
    if '--test' in sys.argv:
        summarize('run','test','results')
