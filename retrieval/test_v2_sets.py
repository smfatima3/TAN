"""Offline checks against exhaustive enumeration, including the gradient."""
from itertools import combinations
import math
import unittest

import torch

from v2_sets import prepare_sets, set_loss


def row(n, *groups):
    return dict(y=[int(any(i in g for g in groups)) for i in range(n)], groups=list(groups))


def enumerate_loss(scores, rows):
    values = []
    for z, record in zip(scores, rows, strict=True):
        if not record["groups"]:
            continue
        n = len(record["y"])
        choices = list(combinations(range(n), min(3, n)))
        totals = torch.stack([z[list(t)].sum() for t in choices])
        valid = [any(set(g).issubset(t) for g in record["groups"]) for t in choices]
        values.append(totals.logsumexp(0) - totals[valid].logsumexp(0))
    return torch.stack(values).mean()


class SetLossTests(unittest.TestCase):
    def compare(self, scores, rows):
        scores.requires_grad_()
        actual = set_loss(scores, prepare_sets(rows, scores.device))
        expected = enumerate_loss(scores, rows)
        ga = torch.autograd.grad(actual, scores)[0]
        ge = torch.autograd.grad(expected, scores)[0]
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(ga, ge, atol=1e-9, rtol=1e-9)
        self.assertTrue(torch.isfinite(ga).all())
        return ga

    def test_multiple_answers_padded_and_overlapping(self):
        rows = [row(3, (0, 2)), row(7, (2, 3), (3, 2), (2, 4), (2, 3, 4), (1, 5, 6)),
                row(9), row(4, (1, 2, 3)), row(5, (2, 4)), row(2, (0, 1))]
        scores = torch.randn(6, 10, dtype=torch.double, generator=torch.Generator().manual_seed(7))
        for i, r in enumerate(rows):
            scores[i, len(r["y"]):] = -1e8 if i % 2 else 1e8
        grad = self.compare(scores, rows)
        for i, r in enumerate(rows):
            self.assertEqual(grad[i, len(r["y"]):].count_nonzero(), 0)
        self.assertEqual(grad[[0, 2, 5]].count_nonzero(), 0)

    def test_uniform_disjoint_answers_no_stitching(self):
        # Only two of the 20 possible triples succeed even though all six
        # candidates belong to the pooled gold set.
        rows = [row(6, (0, 1, 2), (3, 4, 5), [5, 4, 3])]
        scores = torch.zeros((1, 6), dtype=torch.double)
        self.compare(scores, rows)
        self.assertAlmostEqual(set_loss(scores, prepare_sets(rows)).item(), math.log(10))

    def test_extreme_gaps_and_shift_invariance(self):
        rows = [row(6, (3, 4, 5)), row(6, (0, 1)), row(6, (1, 3), (0, 4))]
        scores = torch.tensor([[9000., 6000., 2000., -2., -2000., -2100.],
                               [1e6, 1e5, 0., 0., -1e5, -1e6],
                               [-9., 4., 3., 3., -4., 1.]], dtype=torch.double)
        self.compare(scores, rows)
        meta = prepare_sets(rows)
        torch.testing.assert_close(set_loss(scores, meta), set_loss(scores + 50000, meta))

    def test_zero_supervision(self):
        for rows in ([row(1), row(4)], [row(2, (0, 1)), row(3, (0, 1, 2))]):
            scores = torch.full((2, 4), -1e8, requires_grad=True)
            loss = set_loss(scores, prepare_sets(rows))
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertEqual(scores.grad.count_nonzero(), 0)

    def test_invalid_reference(self):
        for g in [(1,), (0, 0), (0, 1, 2, 3), (-1, 2), (1, 4)]:
            with self.assertRaises(ValueError):
                prepare_sets([row(4, g)])


if __name__ == "__main__":
    unittest.main()
