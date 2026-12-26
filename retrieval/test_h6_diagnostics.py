"""CPU checks for the post-hoc source interventions and paired outcomes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import analyze_h3 as h3
import h6_diagnostics as d


def enumerate_paths(mass, edges, probs, steps):
    """Explicit propagation on a single small graph, including stopped paths."""
    current = [(-1, node, p) for node, p in enumerate(mass)]
    visits = []
    for _ in range(steps):
        out = []
        for previous, source, weight in current:
            live = (edges[source] >= 0) & (edges[source] != previous)
            if not live.any():
                out.append((previous, source, weight))
                continue
            z = probs[source, live].sum()
            for j in np.flatnonzero(live):
                out.append((source, edges[source, j], weight * probs[source, j] / z))
        arrivals = np.zeros_like(mass)
        for _, target, p in out:
            arrivals[target] += p
        visits.append(arrivals)
        current = out
    return visits[0] if steps == 1 else np.array([.5, .3, .2]) @ visits


class WalkTests(unittest.TestCase):
    def setUp(self):
        self.base = np.array([2., -3., 5., 6., .1, .1, .5])
        self.n = np.array([5, 2])
        self.edges = np.array([[1, 2], [0, 2], [1, 3], [2, -1], [-1, -1],
                               [1, -1], [0, -1]])
        self.p = np.array([[.25, .75], [.5, .5], [.3, .7], [1., 0.], [0., 0.],
                           [1., 0.], [1., 0.]])

    def test_reverse_exclusion_dead_ends_isolated_and_multiple_queries(self):
        w = d.Walk(self.base, self.edges, self.p, self.n)
        for steps in (1, 3):
            for mass in (w.mass, 1. / w.sizes, np.array([0., .6, 0., .4, 0., 1., 0.])):
                expected = np.concatenate([enumerate_paths(mass[s], self.edges[s], self.p[s], steps)
                                           for s in (slice(None, 5), slice(5, None))])
                received = np.expm1(w.forward(mass, steps) - self.base) / w.sizes
                np.testing.assert_allclose(received, expected, atol=1.e-12, rtol=0.)

    def test_corrupt_edges_weights_and_scores_rejected(self):
        for target in (0, 2, 5, -2):
            edges = self.edges.copy()
            edges[0, 0] = target
            with self.assertRaises(ValueError):
                d.Walk(self.base, edges, self.p, self.n)
        with self.assertRaises(ValueError):
            d.Walk(self.base, self.edges, self.p * .7, self.n)
        record = dict(base=self.base, edges=self.edges, weights=self.p, scores=self.base)
        scorer = h3.Scorer([dict(n=n, groups=[[0, 1]], gold=[0, 1]) for n in self.n], 2)
        with self.assertRaisesRegex(ValueError, "replay"):
            d.source_diagnostic(scorer, record, 1, seed=42)

    def test_reproducible_shuffling_only_within_each_pool(self):
        scorer = h3.Scorer([dict(n=n, groups=[[0, 1]], gold=[0, 1]) for n in (4, 3, 4)], 2)
        mass = np.arange(11, dtype=float)
        a, b = [d.permute_within(scorer, mass, np.random.default_rng(42)) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, mass))
        for s in (slice(None, 4), slice(4, 7), slice(7, None)):
            np.testing.assert_array_equal(np.sort(a[s]), mass[s])

    def test_uniform_seed_mass_invariant_under_permutation(self):
        scorer = h3.Scorer([dict(n=n, groups=[[0, 1]], gold=[0, 1]) for n in self.n], 2)
        base = np.zeros_like(self.base)
        w = d.Walk(base, self.edges, self.p, self.n)
        record = dict(base=base, edges=self.edges, weights=self.p, scores=w.forward(w.mass, 1))
        with patch.object(d, "SHUFFLES", 9):
            flat, shuffled, error = d.source_diagnostic(scorer, record, 1, seed=42)
        np.testing.assert_array_equal(flat, scorer(record["scores"])[:, 0])
        np.testing.assert_array_equal(flat, shuffled)
        self.assertEqual(error, 0.)


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        self.labels = [dict(n=6, groups=[[0, 3, 4], [1, 0]], gold=[0, 1, 3, 4]),
                       dict(n=4, groups=[], gold=[0]),
                       dict(n=6, groups=[[1, 3, 5]], gold=[1, 3, 5])]
        self.scorer = h3.Scorer(self.labels, 3)

    def test_first_admissible_finish_and_tie_order(self):
        scores = np.r_[np.arange(6., 0., -1), np.zeros(10)]
        ranks, finish = d.ranks_and_finish(self.scorer, scores)
        self.assertEqual(finish[0], 2)
        self.assertEqual(finish[1], 0)
        np.testing.assert_array_equal(np.argsort(ranks[10:]), np.random.default_rng(42).permutation(6))
        expected = self.scorer(scores)
        for cutoff, col in ((3, 0), (5, 4)):
            np.testing.assert_array_equal(np.where(finish, 100.*(finish <= cutoff), np.nan),
                                          expected[:, col])

    @patch.object(h3, "REPEATS", 25)
    def test_replay_eligibility_and_corrupt_rank(self):
        scores = np.r_[np.arange(6., 0., -1), np.zeros(10)]
        _, finish = d.ranks_and_finish(self.scorer, scores)
        values = np.stack([self.scorer(scores)] * len(h3.SEEDS))
        arrays = dict(fields=h3.FIELDS, seeds=h3.SEEDS, singleton=[True, True, False],
                      lengths=self.scorer.n, cluster=[1, 2, 2], min_support=[2, 0, 3])
        for arm in (*d.h5.MODES, *d.h5.FROZEN):
            arrays[arm+"_metrics"] = values
        for arm in d.h5.MODES:
            arrays[arm+"_finish"] = np.stack([finish] * len(h3.SEEDS))
        for arm in d.LEARNED:
            for suffix in ("_flat", "_shuffled"):
                arrays[arm+suffix] = values[:, :, 0]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "anonymous.npz"
            np.savez(path, **arrays)
            report, primary = d.replay("qasper", path)
            by_budget = report["budgets"]["eligible"]
            self.assertEqual(by_budget["2"]["questions"], 1)
            self.assertEqual(by_budget["3"]["questions"], 2)
            self.assertEqual(primary["without_singleton"]["counts"]["questions"], 1)
            self.assertEqual(by_budget["6"]["means"]["learned1"], 100.)
            arrays["equal1_finish"][0, 1] = 1
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "invalid finish"):
                d.replay("qasper", path)


if __name__ == "__main__":
    unittest.main()
