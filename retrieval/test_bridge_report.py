"""Offline regression tests for the bridge pilot decision and paired estimates."""
import json
import unittest

import numpy as np

import bridge_report as report


def row(mode, pid, qid, score, complete, singleton=False, seed=42):
    return dict(mode=mode, pid=pid, qid=qid, f1=score, recall=score, ndcg=score,
                complete=complete, singleton=singleton, seed=seed,
                edge=None if complete is None else score)


class TestBridgeReport(unittest.TestCase):
    def test_smoke(self):
        empty = report.summarize([])
        self.assertEqual(empty["counts"]["fits"], 0)
        self.assertIsNone(empty["pilot"]["proceed"])
        one = report.summarize([row("self", 0, 0, 0.25, None)])
        self.assertEqual(one["means"]["self"]["f1"], 25)
        self.assertIsNone(one["means"]["self"]["complete"])
        self.assertEqual(one["contrasts"], {})
        self.assertIsNone(one["pilot"]["proceed"])
        json.dumps(one, allow_nan=False)

    def test_question_weights_and_reference_sensitivity(self):
        records = []
        for mode in ("self", "tan"):
            win = int(mode == "tan")
            records += [row(mode, 1, 0, win, win, True),
                        row(mode, 2, 0, 0, 0), row(mode, 2, 1, 0, None)]
        r = report.summarize(records[::-1])
        self.assertEqual(r, report.summarize(records))
        self.assertIsNone(r["pilot"]["proceed"])
        self.assertEqual(r["counts"]["with_singleton"], 1)
        diff = r["contrasts"]["self"]
        self.assertAlmostEqual(diff["f1"]["points"], 100/3)
        self.assertEqual((diff["f1"]["low"], diff["f1"]["high"]), (0, 100))
        self.assertEqual(diff["complete"]["points"], 50)
        self.assertEqual(diff["complete_no_singleton"]["points"], 0)
        self.assertEqual(diff["complete_with_singleton"]["points"], 100)
        json.dumps(r, allow_nan=False)

    def test_partial_fit_pairs_and_cluster_resampling(self):
        rows = [row(mode, 100, q, float(q == 0 and mode == "tan"), None, seed=s)
                for q in (0, 1) for mode in ("tan", "mix") for s in (73, 101)]
        rows += [row("tan", 100, q, 0., None) for q in (0, 1)]
        comp = report.summarize(rows)["contrasts"]["mix"]["recall"]
        self.assertEqual(comp["seeds"], [73, 101])
        self.assertEqual((comp["low"], comp["high"]), (50, 50))
        self.assertEqual(comp["wins"], 2)
        # Two opposing seeds on one paper must still yield uncertainty.
        delta = np.array([[[100.]], [[-100.]]])
        np.testing.assert_array_equal(report._paired_intervals(delta, [2]), [[-100], [100]])

    def test_invalid_data(self):
        a = row("self", 1, 0, .25, None)
        for b in [a, dict(a, mode="tan", qid=2), dict(a, mode="tan", complete=1),
                  dict(a, qid=1, f1=float("nan")), dict(a, qid=1, complete=.4)]:
            with self.assertRaises(ValueError):
                report.summarize([a, b])

    def test_screening_rule(self):
        counts = dict(questions=888, papers=276, eligible=217, eligible_papers=155)
        by_seed = {mode: {str(s): dict(f1=30, complete=10) for s in [*report.PILOT, 211]}
                   for mode in report.MODES}
        for key, delta in zip(["42", "73", "101", "211"], [3, 3, 0, -10]):
            by_seed["tan"][key] = dict(f1=29.5, complete=10+delta)
        self.assertTrue(report._pilot(by_seed, counts)["proceed"])
        by_seed["tan"]["42"]["f1"] = 29.4
        self.assertFalse(report._pilot(by_seed, counts)["proceed"])
        by_seed["tan"]["42"].update(f1=30, complete=12)
        self.assertFalse(report._pilot(by_seed, counts)["proceed"])
        by_seed["tan"]["42"]["complete"] = 10
        by_seed["tan"]["73"]["complete"] = 20
        self.assertFalse(report._pilot(by_seed, counts)["proceed"])
        self.assertIsNone(report._pilot(by_seed, dict(counts, eligible=5))["proceed"])
        del by_seed["mix"]["101"]
        self.assertIsNone(report._pilot(by_seed, counts)["proceed"])


if __name__ == "__main__":
    unittest.main()
