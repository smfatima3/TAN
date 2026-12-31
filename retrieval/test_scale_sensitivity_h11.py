"""Synthetic replay and paired-effect checks, no GPU or remote data."""
import unittest

import numpy as np

import scale_sensitivity_h11 as sweep


def inputs():
    lengths = np.array([4, 7, 8, 10, 5])
    valid = np.arange(10) < lengths[:, None]
    rng = np.random.default_rng(49)
    base = rng.normal(scale=.3, size=valid.shape)
    shared = rng.uniform(-2., 2., size=valid.shape)
    edges = np.full((*valid.shape, 6), -1, dtype=int)
    gold = np.zeros_like(valid)
    for b, n in enumerate(lengths):
        gold[b, [0, n-1]] = True
        for i in range(n):
            dest = np.delete(np.arange(n), i)
            rng.shuffle(dest)
            edges[b, i, :min(n-1, 6)] = dest[:6]
    return base, shared, edges, valid, gold


def reference(base, shared, edges, valid, tau):
    """Slow independent scalar implementation with an explicit per-source loop."""
    values = base.copy()
    for b, n in enumerate(valid.sum(1)):
        mass = np.exp(base[b, :n])
        mass /= mass.sum()
        recv = np.zeros(n)
        for i in range(n):
            neigh = edges[b, i]
            neigh = neigh[neigh >= 0]
            weights = np.exp(shared[b, neigh] / tau[b, i])
            recv[neigh] += mass[i] * weights / weights.sum()
        values[b, :n] += np.log1p(n * recv)
    return values


class TestSensitivity(unittest.TestCase):
    def test_agreement_and_grid(self):
        base, shared, edges, valid, gold = inputs()
        for arm, scales in (("global", .40), ("question", np.linspace(.28, .46, 5)[:, None]),
                            ("temperature", np.linspace(.26, .51, 10)[None, :])):
            tau = np.where(valid, scales, 1.)
            raw = reference(base, shared, edges, valid, tau)
            record, result = sweep.evaluate_fit(base, shared, tau, edges, valid, gold, raw, arm,
                                                dict(checkpoint="test", train_geometric_tau=.341))
            self.assertLess(record["agreement"]["max_score_error"], 1e-12)
            self.assertEqual(record["agreement"]["order_changes"], 0)
            self.assertEqual(list(record["overrides"].values())[:6], list(sweep.GRID))
            self.assertEqual("training_geometric_mean" in record["overrides"], arm == "question")
            self.assertEqual(result.shape, (8 if arm == "question" else 7, len(valid), 2))
            for i, scale in enumerate(record["overrides"].values(), start=1):
                rule = reference(base, shared, edges, valid, np.full_like(tau, scale))
                expected = sweep.metrics(rule[None], gold, valid)[0, :, :2]
                np.testing.assert_array_equal(result[i], expected)
            if arm == "global":
                np.testing.assert_array_equal(result[0], result[3])
                self.assertAlmostEqual(record["native_tau"]["geometric_mean"], .40)

    def test_reject_bad_scales_and_changed_outputs(self):
        base, shared, edges, valid, gold = inputs()
        tau = np.where(valid, .5, 1.)
        with self.assertRaises(ValueError):
            sweep.summarize_scales(tau, valid, "question")
        with self.assertRaises(ValueError):
            sweep.summarize_scales(np.full_like(tau, .5), valid, "global")
        with self.assertRaises(ValueError):
            sweep.intervention_scales("question", {"train_geometric_tau": 0.})
        with self.assertRaises(ValueError):
            sweep.evaluate_fit(base, shared, tau, edges, valid, gold, base, "global", {"checkpoint": "test"})
        tau[0, 0] = .45
        with self.assertRaises(ValueError):
            sweep.summarize_scales(tau, valid, "global")
        with self.assertRaises(ValueError):
            sweep.summarize_scales(tau, valid, "question")

    def test_effect_direction_and_marginal_ci(self):
        records = [dict(overrides={"0.25": .25}, agreement={"order_changes": 0},
                        native_tau={"geometric_mean": .42}) for _ in sweep.SEEDS]
        scores = np.zeros((len(records), 2, 5, 2))
        scores[:, 1, :, 0] = 100.
        scores[:, 0, :, 1] = 100.
        block = sweep.summarize(records, scores, np.array([0, 0, 1, 2, 3]), 100)
        effects = block["override_minus_native"]["0.25"]
        for field in ("low", "high", "points"):
            self.assertEqual(effects["complete2"][field], 100.)
            self.assertEqual(effects["complete4"][field], -100.)
        self.assertEqual(effects["complete2"]["wins"], 5)
        self.assertEqual(effects["complete4"]["wins"], 0)


if __name__ == "__main__":
    unittest.main()
