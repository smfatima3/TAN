"""Cross-check the primary outcomes via exact set equality and split QA changes by cause."""
from pathlib import Path
import argparse, csv, json
import numpy as np

def run(ds, results, output):
    folder=output/ds
    data=results/ds
    report=json.loads((folder/'eval.json').read_bytes())
    with np.load(data/'scores.npz') as f:z=dict(f)
    gold=[set(np.flatnonzero(y)) for y in z['y']]
    def correct(key):
        return np.array([[int(set(pair)==g) for g,pair in zip(gold,seed,strict=True)] for seed in z[key]])
    results={name:correct(name) for name in ('control_joint','revised_joint','source','phase1','trees','tree_hybrid')}
    diffs=results['revised_joint']-results['control_joint']
    qa=z['qa'].astype('float64')
    assert qa.shape==(22,len(gold),2)
    metrics=report['results']['all']
    for k,v in results.items():
        assert np.isclose(100*v.mean(),metrics['means'][k]['complete2'],atol=1.e-9,rtol=0)
    d=100*diffs.mean(axis=1)
    assert np.allclose(d,metrics['contrasts']['revised_joint_minus_control_joint']['paired_seed_points'])
    def score(x):return [round(v,7) for v in x]
    a=z['control_joint']
    b=z['revised_joint']
    same=(a==b).all(2)
    swapped=(a==b[:,:,::-1]).all(2)
    different=~(same|swapped)
    delta=qa[5:10]-qa[:5]
    assert np.all(delta[same]==0)
    assert np.allclose(delta.mean((0,1)),[report['qa']['all']['contrasts']['revised_joint_minus_control_joint'][k]['points'] for k in ('em','f1')])
    out={'dataset':ds,'questions':len(gold),'positive_questions':int((diffs.sum(0)>0).sum()),
         'negative_questions':int((diffs.sum(0)<0).sum()),
         'tied_questions':int((diffs.sum(0)==0).sum()),
         'leave_one_seed_out_pp':score((d.sum()-d)/4),
         'qa_fields':['EM','token F1'],'qa_total_pp':score(delta.mean((0,1))),
         'qa_order_only_pp':score((delta*swapped[:,:,None]).mean((0,1))),
         'qa_changed_pairs_pp':score((delta*different[:,:,None]).mean((0,1))),
         'qa_reversed_rows':int(swapped.sum()),'qa_changed_pair_rows':int(different.sum())}
    assert np.allclose(np.add(out['qa_changed_pairs_pp'],out['qa_order_only_pp']),out['qa_total_pp'],atol=1e-6)
    with (folder/'seeds.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['dataset','seed','questions','control_complete','revised_complete','delta_pp','phase1_complete','source_complete','control_EM','revised_EM','control_F1','revised_F1'])
        for i,seed in enumerate(z['seeds']):
            w.writerow([ds,seed,len(gold),results['control_joint'][i].sum(),results['revised_joint'][i].sum(),round(d[i],6),
                        results['phase1'][i].sum(),results['source'][i].sum()]+score(qa[[i,i+5]].mean(1).T.flatten()))
    (folder/'crosscheck.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print(ds,out)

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
