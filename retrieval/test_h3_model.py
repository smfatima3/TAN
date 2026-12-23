"""Synthetic CPU checks of H3 transfer, diagnostics and prior-model compatibility."""
import math
import unittest

import torch
from torch.nn.functional import normalize

import h3_model as h3
import v2_model as v2


def fixtures(n=9, dim=16):
    generator = torch.Generator().manual_seed(212)
    x = torch.randn(1, n, 12, generator=generator)
    q = normalize(torch.randn(1, dim, generator=generator), dim=-1)
    p = normalize(torch.randn(1, n, dim, generator=generator), dim=-1)
    mask = torch.ones(1, n, dtype=torch.bool)
    # Use distinct affinities. A deterministic position tie-break would depend
    # on candidate order for genuinely tied neighbors.
    affinity = (p @ p.transpose(1, 2)).masked_fill(torch.eye(n, dtype=torch.bool), -torch.inf)
    pool = affinity.argsort(dim=2, descending=True)[..., :3]
    article = affinity.masked_fill(~v2.third_mask(mask), -torch.inf).argmax(-1)
    return x, q, p, mask, article, pool


class H3ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def setUp(self):
        torch.manual_seed(42)

    def test_transfer_by_hand_and_gradients(self):
        # Source masses 0.2, 0.3, 0.5. Source zero splits 3:1 between 1
        # and 2, source one votes only for 0, source two splits equally.
        base = torch.tensor([[math.log(2), math.log(3), math.log(5), 999.]], requires_grad=True)
        pair = torch.tensor([[[99., math.log(3), 0., 7.], [0., 8., 7., 6.],
                              [1., 1., 7., 8.], [9., 6., 8., 1.]]], requires_grad=True)
        idx = torch.tensor([[[1, 2, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0]]])
        live = torch.tensor([[[1, 1, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0]]], dtype=torch.bool)
        mask = torch.tensor([[True, True, True, False]])
        self.assertEqual(h3.GAIN, .65)
        for learned, masses in [(False, [.55, .35, .10]), (True, [.55, .40, .05])]:
            scores = h3.transfer(base, pair, idx, live, mask, learned=learned)
            expected = base[0, :3].detach() + .65 * torch.log1p(3 * torch.tensor(masses))
            torch.testing.assert_close(scores[0, :3], expected)
            self.assertLess(float(scores[0, 3].detach()), -1e6)
        scores[0, 1].backward()
        for grad in (base.grad, pair.grad):
            self.assertTrue(grad.isfinite().all())
        self.assertEqual(base.grad[0, 3].item(), 0.)
        self.assertGreater(pair.grad[0, 0, 1].item(), 0.)
        self.assertLess(pair.grad[0, 0, 2].item(), 0.)
        self.assertEqual(pair.grad[0, 0, 0].item(), 0.)
        self.assertEqual(pair.grad[0, 1].count_nonzero(), 0)
        self.assertEqual(pair.grad[0, :, 3].count_nonzero(), 0)

    def test_v2_replay_and_parameters(self):
        self.assertEqual(h3.MODES, ("self", "local", "knn", "mix", "tan", "uniform", "hybrid"))
        args = fixtures(dim=384)[:5]
        for mode in h3.MODES:
            with self.subTest(mode=mode):
                original = v2.Ranker(384, "mix" if mode in ("uniform", "hybrid") else mode).eval()
                model = h3.Ranker(384, mode).eval()
                model.load_state_dict(original.state_dict(), strict=True)
                self.assertEqual(sum(p.numel() for p in model.parameters()), 27649)
                expected = original(*args)
                actual = model(*args)
                for key in expected:
                    if key != "logits" or mode not in ("uniform", "hybrid"):
                        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                if mode == "hybrid":
                    torch.testing.assert_close(actual["scores_base"], expected["logits"])
                else:
                    self.assertNotIn("scores_base", actual)
                    self.assertNotIn("scores_uniform", actual)

    def test_inference_interventions_and_full_gradient(self):
        x, q, p, mask, article, pool = fixtures()
        for topic in (article, pool):
            model = h3.Ranker(16, "hybrid")
            args = x, q, p, mask, topic
            trained = model(*args)
            self.assertNotIn("scores_base", trained)
            self.assertNotIn("scores_uniform", trained)
            (trained["logits"].square().mean()+trained["diversity"]).backward()
            for param in model.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(param.grad.isfinite().all())
            for layer in (model.anchor, model.partner, model.read):
                self.assertGreater(layer.weight.grad.abs().sum().item(), 0.)
            out = model.eval()(*args)
            torch.testing.assert_close(out["logits"], trained["logits"])
            for mode, field in [("mix", "scores_base"), ("uniform", "scores_uniform")]:
                ref = h3.Ranker(16, mode).eval()
                ref.load_state_dict(model.state_dict(), strict=True)
                torch.testing.assert_close(out[field], ref(*args)["logits"])
                self.assertFalse(torch.allclose(out["logits"], out[field]))

    def test_singleton_empty_and_padded_rows(self):
        x, q, p, mask, article, pool = fixtures()
        n = mask.size(1)
        for topic in (article, pool):
            model = h3.Ranker(16, "hybrid").eval()
            alone = model(x, q, p, mask, topic)
            padded_mask = torch.zeros(3, n+2, dtype=torch.bool)
            padded_mask[0, :n], padded_mask[1, 0] = True, True
            padded_topic = torch.full((3, n+2, *topic.shape[2:]), -1, dtype=torch.long)
            padded_topic[0, :n] = topic[0]
            xx, pp = torch.full((3, n+2, 12), 1e5), torch.full((3, n+2, 16), -1e5)
            xx[0, :n], pp[0, :n] = x[0], p[0]
            xx[1, 0], pp[1, 0] = x[0, 0], p[0, 0]
            padded = model(xx, q.expand(3, -1), pp, padded_mask, padded_topic)
            torch.testing.assert_close(padded["diversity"], alone["diversity"], atol=1e-5, rtol=1e-5)
            self.assertFalse(padded["live"][1:].any())
            for key in ("scores_base", "scores_uniform", "logits"):
                result = padded[key]
                self.assertTrue(result.isfinite().all())
                torch.testing.assert_close(result[0, :n], alone[key][0])
                self.assertTrue((result[~padded_mask] < -1e6).all())
                torch.testing.assert_close(result[1, 0], padded["scores_base"][1, 0])
            (padded["logits"][padded_mask].sum() + padded["diversity"]).backward()
            self.assertTrue(all(w.grad.isfinite().all() for w in model.parameters()))
            # The entire candidate axis can also be one element wide.
            single = model(x[:, :1], q, p[:, :1], mask[:, :1], padded_topic[1:2, :1])
            torch.testing.assert_close(single["logits"], single["scores_base"])
            self.assertEqual(single["diversity"].item(), 0.)

    def test_unordered_candidate_equivariance(self):
        x, q, p, mask, _, topic = fixtures()
        order = torch.tensor([2, 7, 3, 5, 1, 0, 6, 8, 4])
        inverse = order.argsort()
        remapped = inverse[topic[:, order]]
        # Local is intentionally a positional control.
        for mode in h3.MODES:
            if mode == "local":
                continue
            with self.subTest(mode=mode):
                model = h3.Ranker(16, mode).eval()
                original = model(x, q, p, mask, topic)
                moved = model(x[:, order], q, p[:, order], mask[:, order], remapped)
                for key in ("logits", "scores_base", "scores_uniform", "gate"):
                    if key in original:
                        torch.testing.assert_close(moved[key], original[key][:, order])
                torch.testing.assert_close(moved["pair_logits"], original["pair_logits"][:, order][:, :, order])
                torch.testing.assert_close(moved["diversity"], original["diversity"])
                self.assertTrue(torch.equal(moved["live"], original["live"][:, order]))
                live = moved["live"]
                self.assertTrue(torch.equal(order[moved["idx"][live]], original["idx"][:, order][live]))


if __name__ == "__main__":
    unittest.main()
