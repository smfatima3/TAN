"""Independent checks for the post hoc H10 Source interventions."""
import unittest
import numpy as np

import source_assignment_h11 as assignment
from test_scale_sensitivity_h11 import inputs, reference


class TestSourceAssignment(unittest.TestCase):
    def test_rotation_coverage_and_padding(self):
        _, _, _, valid, _ = inputs()
        tau = np.where(valid, .3 + np.arange(valid.shape[1])[None, :]/10., 1.)
        observed = [[] for _ in valid]
        for use, shifted in assignment.rotations(tau, valid):
            for q, row in zip(np.flatnonzero(use), shifted):
                original = tau[q, valid[q]]
                live = row[valid[q]]
                self.assertTrue((row[~valid[q]] == 1.).all())
                self.assertTrue((live != original).all())
                np.testing.assert_array_equal(np.sort(live), original)
                observed[q].append(live)
        for q, rows in enumerate(observed):
            n = int(valid[q].sum())
            self.assertEqual(len(rows), n-1)
            for i, donors in enumerate(np.asarray(rows).T):
                np.testing.assert_array_equal(np.sort(donors), np.delete(tau[q, :n], i))
        valid[0, 2] = False
        with self.assertRaises(ValueError):
            list(assignment.rotations(tau, valid))

    def test_outcomes_against_scalar_replay(self):
        base, shared, edges, valid, gold = inputs()
        tau = np.where(valid, np.geomspace(.26, 3.91, valid.shape[1]), 1.)
        saved = reference(base, shared, edges, valid, tau)
        row, outcomes = assignment.evaluate_fit(base, shared, tau, edges, valid, gold, saved, "test")
        self.assertLess(row["agreement"]["max_score_error"], 1e-12)
        for q, n in enumerate(valid.sum(1)):
            def complete(scales):
                args = [arr[q:q+1] for arr in (base, shared, edges, valid)]
                padded = np.ones_like(tau[q:q+1])
                padded[0, :n] = scales
                raw = reference(*args, padded)[0, :n]
                order = np.argsort(-raw, kind="stable")
                return 100.*np.array([gold[q, order[:k]].sum() == 2 for k in (2, 4)])

            original = tau[q, :n]
            pooled = original.prod()**(1/n)
            shifts = [complete(np.roll(original, k)) for k in range(1, n)]
            np.testing.assert_allclose(outcomes[:, q], np.stack([
                complete(original), complete(pooled), np.mean(shifts, axis=0)]))
        self.assertTrue(((outcomes[2] > 0.) & (outcomes[2] < 100.)).any())

    def test_constant_scale_is_invariant(self):
        base, shared, edges, valid, gold = inputs()
        tau = np.where(valid, np.linspace(.27, .8, len(valid))[:, None], 1.)
        saved = reference(base, shared, edges, valid, tau)
        row, scores = assignment.evaluate_fit(base, shared, tau, edges, valid, gold, saved, "test")
        np.testing.assert_array_equal(scores[0], scores[1])
        np.testing.assert_array_equal(scores[0], scores[2])
        block = assignment.summarize([row]*5, np.stack([scores]*5), np.array([0, 0, 1, 2, 3]), 100)
        for rule in assignment.RULES:
            for result in block["override_minus_native"][rule].values():
                self.assertEqual([result[k] for k in ("low", "high", "points")], [0., 0., 0.])


if __name__ == "__main__":
    unittest.main()
