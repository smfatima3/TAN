"""Offline exactness and gradient tests for the four-paragraph set loss."""
from itertools import combinations
import unittest

import numpy as np
import torch

from h3_sets import prepare_sets, set_loss


def row(size, support):
    y = np.zeros(size, dtype=np.float32)
    y[support] = 1.
    return dict(y=y, groups=[support])


def exhaustive(scores, rows):
    losses = []
    for logit, r in zip(scores, rows):
        n = len(r["y"])
        subsets = list(combinations(range(n), min(n, 4)))
        valid = [set(r["groups"][0]).issubset(s) for s in subsets]
        sums = logit[torch.tensor(subsets)].sum(dim=1)
        losses.append(sums.logsumexp(0) - sums[valid].logsumexp(0))
    return torch.stack(losses).mean()


class SetLossTests(unittest.TestCase):
    def test_values_and_gradients_with_padding(self):
        rows = [row(8, [6]), row(9, [0, 7]), row(7, [4, 6, 1]),
                row(5, [0, 2, 3, 4]), row(4, [0, 1]), row(1, [0])]
        metadata = prepare_sets(rows)
        rng = torch.Generator().manual_seed(91)
        for scale in [0., 1., 1000.]:
            x = (scale * torch.randn(len(rows), 11, dtype=torch.double, generator=rng))
            for r, v in zip(rows, x):
                v[len(r["y"]):] = 1e4
            x.requires_grad_()
            actual, expected = set_loss(x, metadata), exhaustive(x, rows)
            grad = torch.autograd.grad(actual, x)[0]
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
            torch.testing.assert_close(grad, torch.autograd.grad(expected, x)[0],
                                       rtol=1e-8, atol=1e-10)
            for r, g in zip(rows, grad):
                self.assertFalse(g[len(r["y"]):].any())

    def test_extreme_missed_gold_and_shift_invariance(self):
        metadata = prepare_sets([row(8, [4, 5, 6, 7])])
        x = torch.tensor([[900.]*4 + [-900.]*4], requires_grad=True)
        loss = set_loss(x, metadata)
        torch.testing.assert_close(loss, set_loss(x + 20., metadata))
        self.assertAlmostEqual(loss.item(), 7200.)
        loss.backward()
        torch.testing.assert_close(x.grad, torch.tensor([[1.]*4 + [-1.]*4]))

    def test_small_sets_and_invalid_references(self):
        x = torch.ones(2, 4, requires_grad=True)
        loss = set_loss(x, prepare_sets([row(2, [0]), row(4, [1, 3])]))
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertFalse(x.grad.any())
        for groups in ([], [[0], [1]], [[0, 0]], [[5]], [[0, 1, 2, 3, 4]], [[1]]):
            with self.assertRaises(ValueError):
                prepare_sets([dict(y=np.array([1, 0, 0, 0, 0]), groups=groups)])


if __name__ == "__main__":
    unittest.main()
