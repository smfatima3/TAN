"""Aggregate per-question scores. Intervals resample papers, conditional on trained models."""
import argparse
from pathlib import Path
import json
import numpy as np

METRICS = ['f1', 'recall', 'all', 'any', 'mrr']
MODES = ['self', 'knn', 'local', 'section', 'dense', 'point']
SWAPS = ['self', 'local', 'section', 'rewire', 'shuffle']


def paired_ci(diff, ids, draws=10000):
    """Resample papers uniformly with replacement, keeping all questions per draw."""
    distinct, group = np.unique(ids, return_inverse=True)
    size = np.bincount(group)
    sums = np.stack([np.bincount(group, weights=d) for d in diff.T], axis=1)
    rng = np.random.default_rng(693)
    n = len(distinct)
    values = []
    for start in range(0, draws, 250):
        sample = rng.integers(n, size=(min(250, draws-start), n))
        values.append(sums[sample].sum(1) / size[sample].sum(1)[:, None])
    return np.stack([diff.mean(0), *np.quantile(np.vstack(values), [.025,.975], axis=0)], axis=1)


def summarize(folder, split, out):
    path = Path(folder)
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    info = json.loads((path/'run.json').read_text())
    seeds = info['seeds']
    with np.load(path/f'{split}.npz') as raw:
        meta = raw['meta']
        vals = {k: raw[k][None] for k in ('bm25','tfidf')}
    for width in (8, 10):
        vals['tree'+str(width)] = np.load(path/f'{split}-tree{width}.npy')[None]
    for mode in MODES:
        coll = {}
        for seed in seeds:
            with np.load(path/f'{split}-{mode}-{seed}.npz') as f:
                for key in f.files:
                    coll.setdefault(key, []).append(f[key])
        vals.update({k: np.stack(arr) for k,arr in coll.items()})
    paper, length, partial, size, candidates, nsec = meta.T
    assert len(paper) == info['coverage'][split]['scored']
    assert all(np.isfinite(v).all() and 0 <= v.min() <= v.max() <= 1 for v in vals.values())
    assert all(v.shape[1] == len(paper) for v in vals.values())
    f = vals['knn'][:,:,0]
    conditions = dict(overall=length>=0, fully_matched=partial==0, partial=partial==1,
                      single=size==1, multi=size>1, cross_section=nsec>1,
                      multiple_within=(size>1)&(nsec==1), feasible=size<=3,
                      long=length>4096, short=length<=4096, over_budget=size>3)
    result = dict(split=split, seed_order=seeds, metrics=METRICS, groups={})
    for group, mask in conditions.items():
        if not mask.any():
            continue
        diffs = {}
        rows = {}
        for name, stats in vals.items():
            if name.endswith('_changed'):
                continue
            sub = stats[:,mask,:]
            means = sub.mean(1)
            row = dict(mean=means.mean(0).tolist(), f1_seeds=means[:,0].tolist())
            if len(means)>1:
                row['f1_sd'] = float(means[:,0].std(ddof=1))
            if name.endswith('_swap'):
                delta = f[:,mask] - sub[:,:,0]
                row.update(changed=float(vals[name.replace('_swap','_changed')][:,mask].mean()),
                           helped=float((delta>0).mean()), hurt=float((delta<0).mean()))
            if name != 'knn':
                diffs[name] = (f[:,mask] - sub[:,:,0]).mean(0)
            rows[name] = row
        ci = paired_ci(np.stack(list(diffs.values()), axis=1), paper[mask])
        for name, stats in zip(diffs, ci):
            rows[name]['knn_minus_row_f1_ci'] = stats.tolist()
        result['groups'][group] = dict(n=int(mask.sum()), papers=int(len(np.unique(paper[mask]))), scores=rows)
    (dest/f'{split}-summary.json').write_text(json.dumps(result, indent=2))
    for name, r in result['groups']['overall']['scores'].items():
        print(split, name, np.round(np.array(r['mean'])*100, 3),
              'delta, interval', np.round(np.array(r.get('knn_minus_row_f1_ci',[]))*100,3), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='run')
    p.add_argument('--out', default='results')
    p.add_argument('--test', action='store_true')
    a = p.parse_args()
    for split in ['validation'] + (['test'] if a.test else []):
        summarize(a.run, split, a.out)
