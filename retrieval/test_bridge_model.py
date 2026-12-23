"""Offline regression checks for matched TAN routing and gradient flow."""
import unittest

import torch
from torch.nn.functional import normalize

from bridge_model import BridgeRanker, MODES, route_edges


class BridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.x = torch.randn(2, 7, 12)
        self.q = normalize(torch.randn(2, 16), dim=-1)
        self.p = normalize(torch.randn(2, 7, 16), dim=-1)
        self.mask = torch.tensor([[True]*7, [True, False, True, False, True, False, False]])
        self.topic = torch.tensor([[6, 6, 6, 6, 0, 0, 0], [-1]*7])
        self.args = self.x, self.q, self.p, self.mask, self.topic

    def test_known_edges_and_exclusions(self):
        z = torch.tensor([[[0.], [6.], [1.], [8.], [3.], [5.], [2.]]])
        scores = torch.tensor([10., 12., 11., 3., 8., -4., 5.]).expand(1, 7, -1)
        for mode, want in {"local":[1, 2, 3], "knn":[2, 6, 4],
                           "mix":[1, 2, 6], "tan":[1, 2, 4]}.items():
            idx, live = route_edges(mode, z, scores, self.mask[:1], self.topic[:1])
            self.assertEqual(idx[0, 0].tolist(), want)
            self.assertTrue(live.all())
        # On unordered pools both models use the same two text links.
        topic = torch.tensor([6, 5, 3]).expand(1, 7, -1)
        for mode, want in [("tan", [6, 5, 1]), ("mix", [6, 5, 3])]:
            idx, live = route_edges(mode, z, scores, self.mask[:1], topic)
            self.assertEqual(idx[0, 0].tolist(), want)
            self.assertTrue(live[0, 0].all())
        for bad in (-1, 0, 1, 2, 7):
            idx, live = route_edges("mix", z, scores, self.mask[:1],
                                    torch.full_like(self.topic[:1], bad))
            self.assertEqual(live[0, 0].tolist(), [True, True, False])

    def test_matching_parameters_and_padding(self):
        model = BridgeRanker(16, "tan")
        alt = list(self.args)
        alt[0] = self.x.masked_fill(~self.mask[..., None], 10000)
        alt[2] = self.p.masked_fill(~self.mask[..., None], -10000)
        for mode in MODES:
            other = BridgeRanker(16, mode)
            other.load_state_dict(model.state_dict(), strict=True)
            result = model(*self.args, override=mode)
            check = other(*alt)
            for key in result:
                torch.testing.assert_close(result[key], check[key])
            n = self.mask.sum(1).view(-1, 1)
            count = 1 if mode == "self" else (n-1).clamp_max(3)
            idx, live = result["idx"], result["live"]
            torch.testing.assert_close(live.sum(2), self.mask.long() * count)
            self.assertFalse((live & ~self.mask[torch.arange(2)[:, None, None], idx]).any())
            for i in range(7):
                dest = idx[0, i][live[0, i]].tolist()
                self.assertEqual(len(dest), len(set(dest)))
                self.assertEqual(i in dest, mode == "self")
            self.assertTrue(result["pair_logits"].isfinite().all())
            self.assertTrue((result["logits"][~self.mask] < -1e6).all())
            self.assertEqual(tuple(result["gate"].shape), (2, 7, 32))

    def test_singletons_and_short_documents(self):
        model = BridgeRanker(16, "tan")
        for n in (1, 2, 3):
            mask = torch.tensor([[True]*n, [False]*n])
            args = self.x[:, :n], self.q, self.p[:, :n], mask, torch.full((2,n), -1)
            for route in (*MODES, "rewire"):
                out = model(*args, override=route)
                self.assertEqual(out["idx"].shape, (2, n, 3))
                self.assertEqual(int(out["live"].sum()), n if route == "self" else n*(n-1))
                self.assertTrue(out["logits"].isfinite().all())
                self.assertTrue(out["gate"].isfinite().all())

    def test_gradient_paths_and_frozen_inputs(self):
        model = BridgeRanker(16, "tan")
        self.q.requires_grad_()
        self.p.requires_grad_()
        result = model(*self.args)
        result["pair_logits"].retain_grad()
        result["logits"][0, 0].backward()
        self.assertIsNone(self.q.grad)
        self.assertIsNone(self.p.grad)
        for projection in (model.semantic[0], model.project, model.anchor, model.partner):
            self.assertGreater(float(projection.weight.grad.abs().sum()), 0)
        selected = result["idx"][0, 0].tolist()
        active = result["pair_logits"].grad[0, 0].nonzero().flatten().tolist()
        self.assertEqual(sorted(selected), active)
        self.assertFalse(result["idx"].requires_grad)
        # Self still uses the pair scorer for auxiliary training.
        model.zero_grad()
        model(*self.args, override="self")["pair_logits"][0, 0, 5].backward()
        self.assertGreater(float(model.partner.weight.grad.abs().sum()), 0)
        changed = model(self.x, -self.q, self.p, self.mask, self.topic)
        self.assertFalse(torch.allclose(changed["pair_logits"], result["pair_logits"]))

    def test_rewiring_preserves_bins(self):
        model = BridgeRanker(16, "tan")
        ref = model(*self.args)
        for seed in range(5):
            torch.manual_seed(seed)
            out = model(*self.args, override="rewire")
            self.assertTrue(torch.equal(ref["live"], out["live"]))
            active = ref["live"]
            gaps = [(d["idx"] - torch.arange(7)[None, :, None]).abs()[active]
                    for d in (ref, out)]
            self.assertTrue((gaps[1] > 0).all())
            self.assertTrue(torch.equal(gaps[0].log2().floor(), gaps[1].log2().floor()))
            for row, available in zip(out["idx"].flatten(0, 1), active.flatten(0, 1)):
                ids = row[available].tolist()
                self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
