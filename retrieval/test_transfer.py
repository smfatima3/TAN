"""Small offline checks for the two-corpus extension."""
import unittest
import numpy as np
import expanded, contextual, study


class TransferChecks(unittest.TestCase):
    def test_counts(self):
        for name,count,n in [('smoke',16,5),('baselines',0,0),('transfer',40,0),('full',72,25)]:
            plan=expanded.plan(name)
            self.assertEqual(plan['fits'],count)
            self.assertEqual(plan['intervention_evaluations'],n)
            self.assertEqual(plan['frozen_and_lexical_evaluations'],12)
            self.assertNotIn('test',plan['evaluations'])
        other=expanded.plan('full',True)
        self.assertEqual((other['fits'],other['intervention_evaluations'],other['frozen_and_lexical_evaluations']),(72,50,18))
        with self.assertRaises(ValueError):
            expanded.plan('smoke',True)

    def test_squad_mapping(self):
        r={'paragraphs':[{'context':str(i),'qas':[{'question':'Which text?','answers':[{'text':'secret'}]}]}
                         for i in range(4)]}
        names,pairs,q=contextual.squad_pairs(r)
        self.assertEqual(names,[''])
        self.assertEqual(q[2],('Which text?',{2},False))
        self.assertEqual([p[1] for p in pairs],list('0123'))
        r['paragraphs'][3]['context']='0'
        with self.assertRaises(ValueError):
            contextual.squad_pairs(r)

    def test_heading_isolation(self):
        x=np.ones((4,10),dtype=np.float32)
        row=(x,np.array([1,0,0,0]),0,3,False,x.copy(),np.arange(4))
        sim=np.arange(4)/4
        body=contextual.representation([row],[sim],'body')[0]
        plus=contextual.representation([row],[sim],'hybrid')[0]
        self.assertEqual(body[0][:,8:].sum(),0.)
        np.testing.assert_allclose(plus[0][:,8],sim)
        self.assertEqual(plus[0][:,9].mean(),0.)
        np.testing.assert_equal(body[0][:,:8],plus[0][:,:8])
        self.assertEqual(x.sum(),40)
        np.testing.assert_equal(body[1],plus[1])

    def test_metrics(self):
        a,_=study.metrics([(None,np.array([0,1,0,0])),(None,np.array([0,0,0,1]))],
                          [np.array([3,2,1,0]),np.array([0,1,2,3])])
        m=expanded.plus_hit(a)
        np.testing.assert_allclose(m[:,0]*2,m[:,3])
        np.testing.assert_allclose(m[:,4],[.5,1.])
        np.testing.assert_allclose(m[:,5],[0,1])


if __name__=='__main__':
    unittest.main()
