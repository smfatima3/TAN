"""Post hoc lexical diagnostics for 2Wiki. Run from the repository root.

python retrieval/audit_2wiki_cues.py --dev dev.parquet --scores scores.npz --out cues.json
Optional --private DIR verifies the saved raw inputs and model features too.
No fitting or network access. No question or passage text is saved.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pyarrow.parquet as pq
import h10_data as source
import tree_control


def sha(s):
    return hashlib.sha256(s.encode('utf-8'))


def audit(dev, scores, private=None):
    assert source.digest(dev) == source.FILES['dev.parquet']
    rows, _ = source.select(source.ordered(pq.read_table(dev, use_threads=False)), source.N_TEST)
    ids_hash = sha('\n'.join(r['_id'] for r in rows)).hexdigest()
    assert ids_hash == 'd0e4e11e35e37c9810fe3a874ef07de227aa85cb1c68c1b65d463433a13944a1'
    inputs = hashlib.sha256()
    X, y = [], []
    if private:
        order = json.loads((private/'holdout.json').read_bytes())
    for i, row in enumerate(rows):
        title_body = [(t, ' '.join(s.strip() for s in ss).strip()) for t,ss in row['context']]
        q = row['question']
        salt = sha('TAN-h3-1\0'+q).digest()
        p = sorted(range(len(title_body)),key=lambda j:hashlib.sha256(salt+('\0'.join(title_body[j])).encode()).digest())
        titles,bodies = zip(*(title_body[j] for j in p))
        passages = [(t+'\n'+b).strip() for t,b in zip(titles,bodies)]
        inputs.update(json.dumps([q, passages], ensure_ascii=False).encode()+b'\n')
        x = tree_control.features(q, titles, bodies)
        if i % 50 == 0:
            np.testing.assert_allclose(x, tree_control.features(q, titles[::-1], bodies[::-1])[::-1], atol=1e-6)
        X.append(x)
        gold = {t for t, _ in row['supporting_facts']}
        y.append([t in gold for t in titles])
        if private:
            assert order[i]['qid'] == row['_id'] and order[i]['order'] == p
            assert order[i]['gold'] == np.flatnonzero(y[-1]).tolist()
    X, y = np.stack(X), np.stack(y)
    assert X.shape == (2500,10,27)
    if private:
        expected = json.loads((private/'split.json').read_bytes())['holdout_graph']['input_sha256']
        assert inputs.hexdigest() == expected
        with np.load(private/'holdout.npz') as graph:
            np.testing.assert_array_equal(graph['y'].reshape(y.shape),y)
            np.testing.assert_allclose(graph['base'][:,[0,1,2,3,6,7,8,9]],X[:,:,:8].reshape(-1,8),atol=1e-6)
    with np.load(scores) as s:
        np.testing.assert_array_equal(s['y'],y)
        tree = s['trees']
    rank = np.argsort(-tree,axis=1,kind='stable')
    correct = np.take_along_axis(y,rank[:,:2],axis=1).all(axis=1)
    cut = np.take_along_axis(tree,rank[:,1:3],axis=1)
    def summarize(m):
        return dict(positives=int(m[y].sum()),negatives=int(m[~y].sum()),
                    both_supports=int(np.sum((m & y).sum(axis=1) == 2)),
                    exact_pair=int(np.all(m==y,axis=1).sum()))
    indicators = {}
    def add(name, mask):
        indicators[name] = summarize(mask)
    for i in (8,13,14,20,21):
        add(tree_control.FEATURES[i],X[:,:,i]>0)
    add('title_in_query_or_other_body',(X[:,:,8]>0)|(X[:,:,14]>0))
    add('title_in_query_or_either_direction',(X[:,:,8]>0)|(X[:,:,14]>0)|(X[:,:,13]>0))
    return dict(questions=len(y),supports=int(y.sum()),distractors=int((~y).sum()),ids_digest=ids_hash,
                inputs_digest=inputs.hexdigest(),scores_digest=source.digest(scores),tree_correct=int(correct.sum()),
                cutoff_ties=int((cut[:,0]==cut[:,1]).sum()),indicators=indicators)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev',type=Path,required=True)
    parser.add_argument('--scores',type=Path,required=True)
    parser.add_argument('--private',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.dev,args.scores,args.private)
    print(result)
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
