"""Offline CPU-only tests of Phase 3 losses and type sampling."""
import unittest
import numpy as np
import torch
import p2_net
import p3_loss as obj
from test_p2_net import example


class Phase3LossTests(unittest.TestCase):
    def test_control_and_joint(self):
        torch.manual_seed(42)
        net = p2_net.Net()
        args, truth = example()
        out = net(*args)
        ctrl = obj.loss(out, *truth, None, "control")
        self.assertTrue(torch.equal(ctrl, p2_net.loss(out, *truth)))
        teacher = torch.randn_like(out["conditional"], requires_grad=True)
        new = obj.loss(out, *truth, teacher, "revised")
        self.assertTrue(new > ctrl)
        torch.testing.assert_close(new-ctrl, obj.extras(out, truth[0], None, "hard")
                                   + obj.extras(out, truth[0], teacher, "distill"))
        new.backward()
        self.assertIsNone(teacher.grad)
        for name, params in p2_net.groups(net).items():
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in params), name)
            self.assertGreater(sum(float(p.grad.norm()) for p in params), 0., name)

    def test_mining(self):
        y = torch.tensor([[0., 1., 0., 1., 0.]])
        c = torch.zeros(1,5,5)
        c[0,1]=torch.tensor([1.,-1.e8,2.,1.,-1.e8])
        c[0,3]=torch.tensor([2.,1.,0.,-1.e8,-1.e8])
        c.requires_grad_()
        h = obj.extras({"conditional":c}, y, None, "hard")
        h.backward()
        g = c.grad[0]
        self.assertTrue(g[1,2] > 0 and g[3,0] > 0)
        self.assertTrue(g[1,3] < 0 and g[3,1] < 0)
        self.assertEqual(g.count_nonzero().item(),4)

    def test_soft_targets(self):
        y = torch.tensor([[0., 1., 0., 1., 0.]])
        c = torch.zeros(1,5,5)
        c[:,:,4]=-1.e8
        c.requires_grad_()
        out = dict(conditional=c)
        self.assertEqual(float(obj.extras(out,y,c,"distill").detach()),0.)
        t = torch.zeros_like(c)
        t[:,:,4] = 60.
        t[0,1,1] = t[0,3,3] = 70.
        self.assertEqual(float(obj.extras(out,y,t,"distill").detach()),0.)
        t[0,1,3] = t[0,3,1] = 5.
        d = obj.extras(out,y,t,"distill")
        self.assertTrue(0 < d < 4*obj.DISTILL_WEIGHT)
        d.backward()
        self.assertTrue(c.grad[0,1,3]<0 and c.grad[0,3,1]<0)
        self.assertEqual(c.grad[:,:,4].abs().sum().item(),0.)
        self.assertEqual(c.grad[0,1,1].item(),0.)
        t.fill_(-1.e8)
        self.assertEqual(float(obj.extras(out,y,t,"distill").detach()),0.)

    def test_sampling(self):
        for counts in ([8864,1060,76], [10000,2000], [6,6,6], [4], [999,1]):
            labels = np.repeat(["a","b","c"][:len(counts)],counts)
            ids = obj.sampler(labels,42)
            np.testing.assert_array_equal(ids,obj.sampler(labels,42))
            self.assertEqual(len(ids),len(labels))
            self.assertLessEqual(int(np.bincount(ids).max()),5)
            for label in np.unique(labels):
                used = ids[labels[ids]==label]
                self.assertEqual(len(np.unique(used)),min(len(used),int((labels==label).sum())))
            if counts[0] > counts[-1]:
                self.assertGreater(int((labels[ids]==labels[-1]).sum()),counts[-1])


if __name__ == "__main__":
    unittest.main()
