"""Offline synthetic checks of the shared-order temperature control."""
import unittest

import torch

import h5_run
import h10_model as model
from test_h5_model import rows


def batch():
    return h5_run.batches("musique", rows("musique"), "cpu", True)[0]


class TestTemperature(unittest.TestCase):
    def test_counts_initialization_and_loss(self):
        for arm, expected in (("weighted", 29505), ("tan", 29505), ("temperature", 29519)):
            self.assertEqual(sum(p.numel() for p in model.ranker(384, arm).parameters()), expected)
        with self.assertRaises(ValueError):
            model.ranker(384, "unknown")
        _, inputs, y, aux, groups, edge_aux = batch()
        torch.manual_seed(42)
        w = model.ranker(16, "weighted")
        after = torch.get_rng_state()
        torch.manual_seed(42)
        t = model.ranker(16, "temperature")
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        for name, tensor in w.state_dict().items():
            self.assertTrue(torch.equal(tensor, t.state_dict()[name]))
        left, right = w(*inputs), t(*inputs)
        self.assertTrue((right["temperature"] == 1.).all())
        for key, value in left.items():
            self.assertTrue(torch.equal(value, right[key]), key)
        def loss(out):
            return h5_run.loss("musique", out, y, aux, groups, edge_aux)
        self.assertTrue(torch.equal(loss(left), loss(right)))

    def test_one_shared_order_with_different_odds(self):
        torch.manual_seed(73)
        t = model.ranker(16, "temperature")
        _, inputs, *_ = batch()
        x, q, p, mask, topic, dest, attrs = inputs
        # Two sources have exactly the same neighbors in opposite slot order.
        x[0, :2, 0] = torch.tensor([-1., 1.])
        dest[0, :2] = torch.tensor([[2, 3, -1, -1, -1, -1], [3, 2, -1, -1, -1, -1]])
        with torch.no_grad():
            t.temp_head.weight[0, 0] = 1.
            out = t(*inputs)
        tau = out["temperature"][0, :2]
        self.assertTrue(tau[0] < 1. < tau[1])
        shared = out["shared"][0, 0, :2]
        torch.testing.assert_close(shared, out["shared"][0, 1, :2].flip(0))
        gap = shared[0] - shared[1]
        self.assertGreater(abs(float(gap)), 1e-5)
        a, b = out["weights"][0, :2, :2]
        odds = torch.stack((a[0]/a[1], b[1]/b[0]))
        torch.testing.assert_close(odds.log(), gap / tau)
        self.assertTrue((odds.log().sign() == gap.sign()).all())
        self.assertTrue(odds[0] != odds[1])
        # Independent dense accumulation from the original reader scores.
        base = out["base"]
        mass = base.masked_fill(~mask, -torch.inf).softmax(-1)
        transfer = mass.clone()
        for i, j in zip(*torch.where(mask)):
            use = out["live"][i, j]
            if use.any():
                transfer[i, j] -= mass[i, j]
                prob = (out["shared"][i, j, use] / out["temperature"][i, j]).softmax(-1)
                transfer[i, dest[i, j, use]] += mass[i, j] * prob
        expected = base + (mask.sum(-1, keepdim=True) * transfer).log1p()
        torch.testing.assert_close(out["logits"][mask], expected[mask])

    def test_masks_and_temperature_bounds(self):
        _, inputs, *_ = batch()
        t = model.ranker(16, "temperature")
        mask, dest = inputs[3], inputs[-2]
        self.assertTrue((~mask).any())
        # Self-links, nonexisting positions and negative sentinels cannot send.
        dest[0, 0] = torch.tensor([0, -1, -5, mask.size(1), 100, int(mask[0].sum())])
        attrs = inputs[-1]
        attrs[0, 0].fill_(torch.nan)
        for value, expected in ((1000., 4.), (-1000., .25)):
            with torch.no_grad():
                t.temp_head.bias.fill_(value)
                out = t(*inputs)
            self.assertTrue(torch.isfinite(out["logits"]).all())
            self.assertFalse(out["live"][0, 0].any())
            self.assertTrue((out["temperature"][mask] == expected).all())
            self.assertTrue((out["temperature"][~mask] == 1.).all())
            self.assertFalse(out["weights"][~out["live"]].any())
            torch.testing.assert_close(out["weights"].sum(-1), out["live"].any(-1).float())

    def test_gradient_paths_and_training(self):
        torch.manual_seed(101)
        t = model.ranker(16, "temperature")
        _, inputs, y, aux, groups, edge_aux = batch()
        opt = torch.optim.AdamW(t.parameters(), lr=.002, weight_decay=.01)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            out = t(*inputs)
            # Neither pooling nor the new scalar lets edge supervision update
            # the shared reader. Relevance transfer still trains both branches.
            g = torch.autograd.grad(out["edge_logits"].sum(), tuple(t.reader.parameters()),
                                    allow_unused=True, retain_graph=True)
            self.assertTrue(all(v is None for v in g))
            update = (out["logits"][:, 0] - out["base"][:, 0]).sum()
            for grad in torch.autograd.grad(update, (out["base"], t.sender[0].weight,
                                                    t.temp_head.weight), retain_graph=True):
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            loss = h5_run.loss("musique", out, y, aux, groups, edge_aux)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(t.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        self.assertGreater(float(t.temp_head.weight.detach().abs().sum()), 0.)
        self.assertTrue((t(*inputs)["temperature"] != 1.).any())


if __name__ == "__main__":
    unittest.main()
