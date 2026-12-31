import unittest
import numpy as np

from p1_features import table
import p1_model as m

class TestPhase1(unittest.TestCase):
    def test_masks_pairs(self):
        valid=np.array([[1,1,0,1,1],[1,1,1,1,0]],bool)
        scores=np.array([[7.,3.,99.,5.,.02],[9.,8.,10.,5.,50.]])
        first=np.array([0,2])
        self.assertTrue(np.array_equal(m.select(first,scores,valid),[[0,3],[2,0]]))
        self.assertTrue(np.array_equal(first,[0,2]))
        self.assertTrue(valid[0,0])
        with self.assertRaises(ValueError):
            m.select(np.array([2,3]),scores,valid)
    def test_reference_and_permutation(self):
        import tree_control
        q="Was Oriel in France or Northland?"
        titles=["Oriel","Second (film)","Northland","C"]
        bodies=["Oriel. The first story in Northland.","Oriel and an author in France.","Land near the sea.","A simple test."]
        x,l=table(q,titles,bodies)
        self.assertTrue(np.array_equal(x,tree_control.features(q,titles,bodies)))
        order=np.array([1,3,2,0])
        a,b=table(q,[titles[i] for i in order],[bodies[i] for i in order])
        np.testing.assert_allclose(x[order],a,atol=2e-6,rtol=0)
        np.testing.assert_allclose(l[order][:,order],b,atol=2e-6,rtol=0)
        self.assertEqual(1,l[0,2,0])
        self.assertGreater(l[0,1,6],0)
        self.assertGreater(l[0,1,8],0)
        self.assertGreater(l[0,1,9],0)
        self.assertEqual(0,l[0,1,11])
        self.assertEqual(0,l[np.arange(4),np.arange(4)].sum())
    def test_design_and_portable_tree(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng=np.random.default_rng(74)
        n=80
        l=rng.random((n,10,10,12),dtype=np.float32)
        x=rng.random((n,10,27),dtype=np.float32)
        y=np.zeros((n,10),bool)
        y[:,0]=1
        y[:,3]=1
        x[:,3,4]=.99
        valid=np.ones_like(y)
        valid[:10,8:]=0
        for full in (False,True):
            z,t=m.training_rows(x,l,valid,y,full)
            self.assertEqual(len(z),2*(9*n-20))
            self.assertEqual(t.sum(),2*n)
            self.assertEqual(z.shape[1],63 if full else 40)
            clf=HistGradientBoostingClassifier(max_iter=14,max_leaf_nodes=7,random_state=42).fit(z,t)
            model=m.pack_forest(clf)
            expected=clf.decision_function(z)
            np.testing.assert_allclose(expected,m.tree_logits(model,z),atol=1e-10,rtol=0)
            z[t.astype(bool),0]+=.17
            np.testing.assert_allclose(clf.decision_function(z),m.tree_logits(model,z),atol=1e-10,rtol=0)

if __name__=="__main__":
    unittest.main()
