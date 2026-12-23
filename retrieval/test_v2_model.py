"""Synthetic checks for the revised TAN, independent of downloads or GPU access."""

import unittest

import torch
from torch.nn.functional import normalize

from bridge_model import BridgeRanker
from v2_model import MODES, Ranker, diversity_loss


def third_mask(mask):
    """Reference implementation, independent of the model's routing operations."""
    b, n = mask.shape
    legal = torch.zeros(b, n, n, dtype=torch.bool)
    for j in range(b):
        valid = torch.where(mask[j])[0].tolist()
        for i in valid:
            others = sorted((k for k in valid if k != i), key=lambda k: (abs(k-i), k))
            legal[j, i, others[2:]] = True
    return legal


class RevisedTANTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.x = torch.randn(2, 12, 12)
        self.q = normalize(torch.randn(2, 16), dim=-1)
        self.p = normalize(torch.randn(2, 12, 16), dim=-1)
        self.mask = torch.tensor([[True]*12, [True, False, True, True, True, True] + [False]*6])
        self.legal = third_mask(self.mask)
        self.topic = self.legal.long().argmax(-1).masked_fill(~self.legal.any(-1), -1)
        self.args = self.x, self.q, self.p, self.mask, self.topic

    def test_matched_parameters_and_legacy_replay(self):
        self.assertEqual(set(MODES), {"self", "local", "knn", "mix", "tan", "v1",
                                     "no_source", "no_diversity", "no_set", "query_only"})
        legacy = BridgeRanker(16, "tan").eval()
        expected = legacy(*self.args)
        for mode in MODES:
            with self.subTest(mode=mode):
                model = Ranker(16, mode).eval()
                model.load_state_dict(legacy.state_dict(), strict=True)
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 sum(p.numel() for p in legacy.parameters()))
                out = model(*self.args)
                self.assertEqual(out["diversity"].ndim, 0)
                for k in ("logits", "pair_logits", "gate", "diversity"):
                    self.assertTrue(out[k].isfinite().all())
                if mode == "v1":
                    for k in expected:
                        torch.testing.assert_close(out[k], expected[k], rtol=1e-4, atol=1e-6)

    def test_routing_and_padding(self):
        model = Ranker(16, "tan").eval()
        out = model(*self.args)
        padded = model(self.x.masked_fill(~self.mask[..., None], 200), self.q,
                       self.p.masked_fill(~self.mask[..., None], -200), self.mask, self.topic)
        for k in ("logits", "diversity"):
            torch.testing.assert_close(out[k], padded[k])
        self.assertFalse(out["live"][~self.mask].any())
        self.assertTrue(out["live"][self.mask].all())
        self.assertTrue((out["logits"][~self.mask] < -1e4).all())
        local = model(*self.args, override="local")
        fixed = model(*self.args, override="mix")
        for result in (out, fixed):
            self.assertTrue(torch.equal(result["idx"][..., :2][self.mask],
                                        local["idx"][..., :2][self.mask]))
            allowed = self.legal.gather(2, result["idx"][..., 2:])
            self.assertTrue(allowed[self.mask].all())
        self.assertTrue(torch.equal(fixed["idx"][..., 2][self.mask], self.topic[self.mask]))
        top = out["pair_logits"].masked_fill(~self.legal, -torch.inf).amax(-1)
        chosen = out["pair_logits"].gather(2, out["idx"][..., 2:]).squeeze(-1)
        torch.testing.assert_close(chosen[self.mask], top[self.mask])

    def test_source_conditioning_and_gradients(self):
        model = Ranker(16, "tan")
        self.q.requires_grad_()
        self.p.requires_grad_()
        out = model(*self.args)
        # Identical candidate pool avoids mistaking different masks for changed attention.
        common = self.legal[0, 0] & self.legal[0, 11]
        prob = out["pair_logits"][0, [0, 11]][:, common].softmax(-1)
        self.assertFalse(torch.allclose(prob[0], prob[1]))
        self.assertFalse(out["idx"].requires_grad)
        (out["logits"][self.mask].square().mean() + out["diversity"]).backward()
        self.assertIsNone(self.q.grad)
        self.assertIsNone(self.p.grad)
        for layer in (model.anchor, model.partner, model.project):
            grad = layer.weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(float(grad.abs().sum()), 0)

    def test_diversity_penalizes_hubs_and_ignores_excluded_targets(self):
        # Make all sources prefer position zero, falling back to the first legal
        # alternative where zero is excluded. A half-turn spreads destinations.
        mask = self.mask[:1]
        hub = torch.zeros(1, 12, 12).scatter_(2, self.topic[:1, :, None], 8.)
        spread = torch.eye(12).roll(6, dims=1)[None] * 8
        self.assertGreater(float(diversity_loss(hub, mask)), float(diversity_loss(spread, mask)))
        scores = torch.randn(2, 12, 12, requires_grad=True)
        value = diversity_loss(scores, self.mask)
        torch.testing.assert_close(value, diversity_loss(scores.masked_fill(~self.legal, 1e3), self.mask))
        value.backward()
        self.assertTrue(scores.grad.isfinite().all())
        self.assertFalse(scores.grad[~self.legal].any())
        for m in (torch.zeros_like(mask), mask[:, :3]):
            x = torch.randn(1, m.shape[1], m.shape[1], requires_grad=True)
            penalty = diversity_loss(x, m)
            self.assertTrue(penalty.isfinite())
            self.assertAlmostEqual(float(penalty.detach()), 0., places=6)


if __name__ == "__main__":
    unittest.main()
