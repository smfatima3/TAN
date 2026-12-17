"""Offline tests for the degree-adaptive variant."""
import unittest
import torch
from study import edges, pool, Ranker


class AdaptiveTests(unittest.TestCase):
    def test_relative_gaps_and_scale(self):
        # Candidate distances from zero give cut points one, two, and three.
        # The final row has two equal relative gaps, so the earlier cut wins.
        x=torch.tensor([[0,1,10,11,12], [0,2,3,20,21], [0,2,3,4,15],
                        [0,1,2,4,5]], dtype=torch.float32).unsqueeze(-1)
        mask=torch.ones(x.shape[:2], dtype=torch.bool)
        for scale in (0.125,1.,16.):
            idx,live=edges(x*scale,mask,None,'adaptive')
            self.assertEqual(live[:,0].sum(1).tolist(),[1,2,3,1])
            self.assertTrue((idx[:,0]==torch.tensor([1,2,3])).all())
            self.assertFalse(((idx==torch.arange(5)[None,:,None]) & live).any())

    def test_padding_ties_and_gradient(self):
        x=torch.zeros(2,6,1,requires_grad=True)
        mask=torch.tensor([[True,False,True,True,True,True],
                           [False,True,False,False,False,False]])
        idx,live=edges(x,mask,None,'adaptive')
        self.assertEqual(idx[0,0].tolist(),[2,3,4])
        self.assertTrue(live[0,0].all())
        self.assertFalse(live[1].any())
        self.assertFalse(live[~mask].any())
        self.assertFalse((live & ~mask[torch.arange(2)[:,None,None],idx]).any())
        pooled=pool(x,idx,live)
        pooled[0,0].sum().backward()
        self.assertEqual(torch.where(x.grad[0,:,0]!=0)[0].tolist(),[2,3,4])
        singleton=torch.tensor([[[5.]]])
        i,v=edges(singleton,torch.tensor([[True]]),None,'adaptive')
        self.assertFalse(v.any())
        torch.testing.assert_close(pool(singleton,i,v),singleton)

    def test_matched_capacity_and_degree_recording(self):
        torch.manual_seed(73)
        model=Ranker('adaptive')
        torch.manual_seed(73)
        reference=Ranker('knn')
        self.assertEqual(sum(p.numel() for p in model.parameters()),12145)
        reference.load_state_dict(model.state_dict(),strict=True)
        x=torch.randn(2,4,10)
        mask=torch.tensor([[True,True,True,True],[True,False,False,False]])
        sec=torch.zeros(2,4,dtype=torch.long)
        model.reset_degree_stats()
        model(x,mask,sec)
        self.assertEqual(model.degree_stats()['nodes'],0)
        model.eval()
        ref=model(x,mask,sec)
        stats=model.degree_stats()
        self.assertEqual(stats['nodes'],5)
        self.assertEqual(stats['degree_counts'][0],1)
        self.assertEqual(stats['mean_degree'],stats['edges']/5)
        torch.testing.assert_close(model(x,mask,sec),ref)
        self.assertEqual(model.degree_stats()['nodes'],10)
        model.reset_degree_stats()
        torch.testing.assert_close(model(x,mask,sec,replace='knn'),reference(x,mask,sec))
        self.assertEqual(model.degree_stats()['nodes'],0)


if __name__=='__main__':
    unittest.main()
