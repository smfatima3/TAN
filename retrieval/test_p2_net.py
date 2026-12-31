"""CPU checks of masking, exact pair objective and gradient flow."""
import math
import unittest

import torch
from torch.nn import functional as F
import h5_run
import p2_net


def example():
    rows = []
    for n in (4, 7, 10, 10):
        edges = (torch.arange(n)[:, None]+torch.arange(1, 7)) % n
        edges[:, n-1:] = -1
        y = torch.zeros(n)
        y[[0, 2]] = 1.
        rows.append(dict(x=torch.rand(n, 12), q=F.normalize(torch.randn(1, 384))[0].numpy(),
                         p=F.normalize(torch.randn(n, 384)), edges=edges, topic=edges[:, :3],
                         y=y, groups=[[0, 2]], attributes=torch.rand(n, 6, 12)))
    h5_run.br.BATCH["hotpot"] = 256
    _, inputs, y, aux, groups, edge_aux = h5_run.batches("hotpot", rows, "cpu", True)[0]
    args = (*inputs, torch.rand(4, 10, 27), torch.rand(4, 10, 10, 12),
            torch.randint(1, 30522, (4, 32)), torch.randint(1, 30522, (4, 10, 96)))
    return args, (y, aux, groups, edge_aux)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.net = p2_net.Net()
        self.args, self.truth = example()

    def test_joint_gradients(self):
        groups = p2_net.groups(self.net)
        params = sum(groups.values(), [])
        self.assertEqual(len(params), len(set(params)))
        self.assertEqual(set(params), set(self.net.parameters()))
        out = self.net(*self.args)
        val = p2_net.loss(out, *self.truth)
        self.assertTrue(torch.isfinite(val))
        val.backward()
        for name, params in groups.items():
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in params), name)
            self.assertGreater(sum(float(p.grad.norm()) for p in params), 0., name)
        self.assertEqual(float(self.net.tokens.weight.grad[0].norm()), 0.)
        self.net.zero_grad(set_to_none=True)
        pair_only = sum(p2_net.pair_losses(self.net(*self.args), self.truth[0]))
        pair_only.backward()
        for name in ("tokens", "adapter", "sender", "temperature", "reader"):
            self.assertGreater(sum(float(p.grad.norm()) for p in groups[name]
                                   if p.grad is not None), 0., name)

    @torch.no_grad()
    def test_mask_and_symmetry(self):
        self.net.eval()
        out = self.net(*self.args)
        self.assertTrue(torch.equal(out["joint"], out["joint"].transpose(1, 2)))
        mask = self.args[3]
        valid = mask[:, :, None] & mask[:, None, :] & ~torch.eye(10, dtype=torch.bool)
        for key in ("joint", "conditional"):
            self.assertTrue((out[key][~valid] == -1e8).all())
            self.assertTrue((out[key][valid] > -1e8).all())
        self.args[-1][~mask] = 0
        self.args[-4][~mask] = 0
        self.args[-3][~valid] = 0
        other = self.net(*self.args)
        for key in ("logits", "joint", "conditional"):
            torch.testing.assert_close(out[key], other[key])

    def test_closed_form(self):
        y = self.truth[0]
        mask = self.args[3]
        valid = mask[:, :, None] & mask[:, None, :] & ~torch.eye(10, dtype=torch.bool)
        uniform = torch.zeros_like(valid, dtype=torch.float32).masked_fill(~valid, -1e8)
        c, u = p2_net.pair_losses(dict(conditional=uniform, joint=uniform), y)
        ns = mask.sum(1).tolist()
        self.assertAlmostEqual(c.item(), sum(math.log(n-1) for n in ns)/len(ns), places=5)
        self.assertAlmostEqual(u.item(), sum(math.log(math.comb(n, 2)) for n in ns)/len(ns), places=5)


if __name__ == "__main__":
    unittest.main()
