"""Small, local invariants for recent retrieval, coverage, and metric budgets."""
from pathlib import Path
import tempfile, unittest
import numpy as np
import pandas as pd
import study, expanded, retrieval26


class RetrievalTests(unittest.TestCase):
    def test_interaction_and_coverage(self):
        ids=np.array([2,2,4])
        ok=np.array([True,True,False])
        cross=np.array([True,False,True])
        scores={}
        for name,score in [('hybrid_knn',.7),('hybrid_self',.4),('body_knn',.3),('body_self',.2)]:
            scores[name]={s:np.full((3,len(expanded.METRICS)),score) for s in (1,2)}
        vals=expanded.graph_effects(scores,'validation',ids,ok,cross,draws=100)
        self.assertEqual(len(vals),12)
        rows=[r for r in vals if r['effect']=='hybrid_minus_body']
        self.assertEqual([r['questions'] for r in rows],[3,3,2,1])
        for r in rows:
            np.testing.assert_allclose([r[k] for k in ('difference','low','high')],.2)
        wiki=expanded.graph_effects(scores,'squad_dev',ids,ok,cross,draws=100)
        self.assertEqual([r['metric'] for r in wiki],['mrr']*3)

    def test_manifest_and_counts(self):
        for name,config in retrieval26.MODELS.items():
            self.assertTrue('2026-01-01'<=config['revision_date']<='2026-11-30')
            self.assertEqual(len(config['revision']),40)
            self.assertIn('model.safetensors',config['files'])
            self.assertTrue(all(len(v)==64 for v in config['files'].values()))
        self.assertIn('4_Dense/model.safetensors',retrieval26.MODELS['ettin']['files'])
        for policy,count in [('off',6),('dense',12),('all',14),('bekko',8)]:
            plan=expanded.plan('full',False,policy)
            self.assertEqual(plan['fits'],72)
            self.assertEqual(plan['frozen_and_lexical_evaluations'],count)

    def test_rank_cutoffs_and_legacy(self):
        y=np.zeros(12)
        y[[1,5]]=1
        rows=[(None,y)]
        scores=[np.arange(12,0,-1)]
        old,_=study.metrics(rows,scores)
        new,_=study.metrics(rows,scores,extended=True)
        np.testing.assert_array_equal(old,new[:,:5])
        expected=(1/np.log2(3)+1/np.log2(7))/(1+1/np.log2(3))
        self.assertEqual(new.shape,(1,len(expanded.METRICS)))
        np.testing.assert_allclose(new[0,5:],[0,expected,.5,.5,1,1])
        y[:]=0
        y[10]=1
        tail,_=study.metrics(rows,scores,extended=True)
        self.assertAlmostEqual(tail[0,4],1/11)
        np.testing.assert_equal(tail[0,5:],0)
        with self.assertRaises(ValueError):
            study.metrics(rows,[],True)

    def test_feasible_and_macro(self):
        rows=[]
        for pid,gold in [(1,[1,1,0,0]),(1,[1,1,1,1]),(2,[0,0,0,1])]:
            rows.append((None,np.array(gold),pid,0,False,None,np.arange(4)))
        scores=study.metrics(rows,[np.arange(4,0,-1)]*3,True)[0]
        mapping={m:{'fixed':scores} for m in ('minilm','tfidf','bm25','granite_r2')}
        with tempfile.TemporaryDirectory() as d:
            expanded.summarize(rows,mapping,'validation',Path(d),True)
            t=pd.read_csv(Path(d)/'validation-diagnostics.csv').iloc[0]
            self.assertEqual(t.feasible_multi_n,1)
            self.assertEqual(t.over_budget_n,1)
            self.assertAlmostEqual(t.feasible_multi_all_3,1.)
            self.assertAlmostEqual(t.doc_macro_mrr,.625)


if __name__=='__main__':
    unittest.main()
