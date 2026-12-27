"""CPU invariants for relevance-weighted shared destination scores."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import h7_run as prior
import h8_run as study
from test_h5_model import rows


class TestWeighted(unittest.TestCase):
    def test_fractional_mass_and_mask(self):
        # Destination two has two sources. One and zero each have just one.
        # A masked value must not affect either the numerator or denominator.
        edge = torch.tensor([[[1., -2.], [-1., 2.], [99., 99.]]], requires_grad=True)
        idx = torch.tensor([[[2, 1], [2, 0], [1, 0]]])
        live = torch.tensor([[[True, True], [True, True], [False, False]]])
        mass = torch.tensor([[.6, .2, .2]], requires_grad=True)
        z = study.pool_incoming(edge, idx, live, mass)
        expected = torch.tensor([[[.5, -2.], [.5, 2.], [0., 0.]]])
        torch.testing.assert_close(z, expected)
        z.sum().backward()
        self.assertIsNone(mass.grad)
        torch.testing.assert_close(edge.grad, torch.tensor([[[1.5, 1.], [.5, 1.], [0., 0.]]]))
        empty = study.pool_incoming(edge, idx, torch.zeros_like(live), mass)
        torch.testing.assert_close(empty, torch.zeros_like(edge))

    def test_uniform_matches_pooled_and_shared_odds(self):
        # Sources 0 and 1 share destinations 2 and 3 in different slot orders.
        idx = torch.tensor([[[2, 3, 1], [3, 2, 0], [0, 1, 3], [2, 0, 1]]])
        live = torch.ones_like(idx, dtype=torch.bool)
        live[0, 1, 2] = False
        edge = torch.tensor([[[1., -1., 2.], [1., 2., 3.], [1., 1., 1.], [-.5, .5, 0.]]])
        equal = study.pool_incoming(edge, idx, live, torch.full((1, 4), .25))
        torch.testing.assert_close(equal, prior.pool_incoming(edge, idx, live))
        weighted = study.pool_incoming(edge, idx, live, torch.tensor([[.6, .2, .1, .1]]))
        self.assertFalse(torch.allclose(equal, weighted))
        prob = study.h5.masked_prob(weighted, live)[0]
        torch.testing.assert_close(prob[0, 0]/prob[0, 1], prob[1, 1]/prob[1, 0])
        self.assertFalse(prob[1, 2])

    def test_from_unpooled_model_and_reader_gradients(self):
        torch.manual_seed(42)
        net = study.Weighted(16).eval()
        original = study.h5.Ranker(16, "learned1").eval()
        original.load_state_dict(net.state_dict(), strict=True)
        inputs = study.prev.batches("musique", rows("musique"), "cpu", False)[0][1]
        mask, dest = inputs[3], inputs[-2]
        out = net(*inputs)
        with torch.no_grad():
            ref = original(*inputs)
            torch.testing.assert_close(out["base"], ref["base"])
            torch.testing.assert_close(out["bounded"], ref["edge_logits"])
            torch.testing.assert_close(out["live"], ref["live"])
            mass = ref["base"].masked_fill(~mask, -torch.inf).softmax(1)
            shared = torch.zeros_like(ref["edge_logits"])
            for b in range(len(dest)):
                for j in range(dest.shape[1]):
                    src, slot = torch.where((dest[b] == j) & ref["live"][b])
                    if len(src):
                        w = mass[b, src]
                        shared[b, src, slot] = (w * ref["edge_logits"][b, src, slot]).sum()/w.sum()
            torch.testing.assert_close(out["edge_logits"], shared)
            expected = study.h5.masked_prob(shared, ref["live"])
            torch.testing.assert_close(out["weights"], expected)
            self.assertTrue(torch.isfinite(out["logits"]).all())
            indices = dest.clamp(0, dest.shape[1]-1)
            scores, _ = study.h5.transfer(ref["base"], mask, indices, expected, 1)
            torch.testing.assert_close(out["logits"], scores)
        # Sender supervision cannot update the reader through pooling.
        reader = list(net.reader.parameters())
        grad = torch.autograd.grad(out["edge_logits"].sum(), reader,
                                   allow_unused=True, retain_graph=True)
        self.assertTrue(all(g is None for g in grad))
        # Subtract the direct base score to isolate the starting-mass gradient.
        update = (out["logits"][:, 0] - out["base"][:, 0]).sum()
        for g in torch.autograd.grad(update, (out["base"], net.sender[0].weight)):
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(float(g.abs().sum()), 0.)

    def test_matched_schedule_and_training(self):
        seeds = (42, 73, 101, 151, 211)
        self.assertEqual(study.JOBS, [(ds, "weighted", s)
                                      for ds in ("hotpot", "musique") for s in seeds])
        self.assertEqual(sum(p.numel() for p in study.Weighted(384).parameters()), 29505)
        with patch.dict(study.br.BATCH), patch.dict(study.br.BUDGET), \
                patch.object(study.data, "DATASETS", study.data.DATASETS):
            study.configure()
            for ds in ("musique", "hotpot"):
                self.assertEqual((study.br.BATCH[ds], study.br.BUDGET[ds]), (256, 4))
                sample = rows(ds)
                if ds == "hotpot":
                    for item in sample:
                        item["groups"] = [[0, 2]]
                        item["y"][4:] = 0
                train, val = (study.prev.batches(ds, sample, "cpu", t) for t in (True, False))
                model, history, change = study.train_one(ds, train, 16, "weighted", 42, "cpu")
                self.assertEqual(len(history), 6)
                self.assertTrue(np.isfinite(history).all())
                self.assertGreater(change, 0.)
                pred = study.evaluate(model, val, sample)
                np.testing.assert_array_equal(pred["lengths"], [7, 9, 12])
                self.assertTrue(np.isfinite(pred["scores"]).all())


if __name__ == "__main__":
    unittest.main()
