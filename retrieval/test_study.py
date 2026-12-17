"""Offline invariants for the manuscript experiments."""
from collections import Counter
import random
import unittest
import numpy as np
import torch
from data import match
from report import paired_ci
from study import Ranker, edges, pool, rewire, metrics


class StudyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.x = torch.randn(2, 23, 16, requires_grad=True)
        self.mask = torch.arange(23)[None,:] < torch.tensor([[23],[1]])
        self.sec = torch.tensor([[1,2,2,2,1,1,1]+[3]*16,[1]+[-1]*22])

    def test_graph(self):
        for how in ('local','section','knn'):
            idx, active = edges(self.x, self.mask, self.sec, how)
            self.assertTrue((idx[0]!=torch.arange(23)[:,None]).all())
            self.assertTrue(active[0].all())
            self.assertFalse(active[1].any())
            if how=='section':
                self.assertEqual(idx[0,0].tolist(), [4,5,6])
            if how=='local':
                self.assertEqual(idx[0,1].tolist(), [0,2,3])
            pooled = pool(self.x, idx, active)
            torch.testing.assert_close(pooled[1,0], self.x[1,0])
            torch.testing.assert_close(pooled[0,0], self.x[0,idx[0,0]].mean(0))
            grad = torch.autograd.grad(pooled[0,0].sum(), self.x)[0]
            self.assertEqual(int((grad[0].abs().sum(1)>0).sum()),3)

    def test_degree_and_gap_histogram(self):
        idx, active = edges(self.x,self.mask,self.sec,'knn')
        alt = rewire(idx,active,self.mask,random.Random(42))
        for i in range(23):
            def hist(row):
                self.assertEqual(len(set(row)),3)
                self.assertNotIn(i,row)
                return sorted(abs(i-j).bit_length() for j in row)
            self.assertEqual(hist(idx[0,i].tolist()),hist(alt[0,i].tolist()))

    def test_padding(self):
        for mode in ('self','knn','local','section','dense','point'):
            net = Ranker(mode).eval()
            v = net(self.x[:,:,:10],self.mask,self.sec)
            single = net(self.x[1:,:1,:10],self.mask[1:,:1],self.sec[1:,:1])
            torch.testing.assert_close(v[1,0],single[0,0], atol=1e-5,rtol=1e-5)

    def test_evidence(self):
        p = {'full_text':{'section_name':['a'],'paragraphs':[['one two','three','one two']]},
             'qas':{'question':['q','r'], 'answers':[{'answer':[{'unanswerable':False,
                    'evidence':['one  two','figure']}]},{'answer':[{'unanswerable':True,'evidence':['three']}]}]}}
        c=Counter()
        self.assertEqual(match(p,c)[2],[('q',{0,2},True)])
        self.assertEqual(c['no_evidence'],1)

    def test_metrics_and_cluster(self):
        a,_=metrics([(None,np.array([1,0,1,0,0]))],[np.array([2,5,3,1,4])])
        # Descending scores give indices [1,4,2,0,3]. First gold is rank three.
        np.testing.assert_allclose(a[0],[.4,.5,0,1,1/3])
        ci=paired_ci(np.array([[1.],[1.],[-1.]]), np.array([0,0,1]), 1000)
        np.testing.assert_allclose(ci,[[1/3,-1,1]])


if __name__=='__main__':
    unittest.main()
