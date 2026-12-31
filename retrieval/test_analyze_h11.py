"""NumPy-only tests for H11 alignment, canonical reader cases and crossed draws."""
import json
import unittest

import numpy as np

import analyze_h9 as h9
import analyze_h11 as h


def fixture():
    lengths = np.array([4, 5, 9, 7, 8, 10])
    n = len(lengths)
    gold = np.zeros((n, 10), dtype=bool)
    gold[:, :2] = True
    base = dict(lengths=lengths, y=gold, cluster=np.array([0, 0, 1, 4, 4, 6]),
                clean=np.array([1, 0, 1, 1, 0, 1], bool),
                yesno=np.array([0, 1, 1, 0, 0, 0], bool),
                seeds=np.array(h.SEEDS), trees=gold.astype(float))
    rng = np.random.default_rng(15)
    inputs = []
    for arms in (("tan", "weighted", "temperature"), ("global", "question")):
        data = {k: v.copy() for k, v in base.items()}
        answers = []
        for e in ("mini", "bge"):
            for i in range(5):
                for a in arms:
                    key = e+"_"+a
                    if key not in data:
                        data[key] = rng.normal(size=(5, n, 10))
                    for j, size in enumerate(lengths):
                        data[key][i, j, size:] = 99.   # Padding must never win.
                    top = [np.argsort(-s[:m], kind="stable")[:2] for s, m in zip(data[key][i], lengths)]
                    answers.append([[0., 10*r+s] for r, s in top])
        same = [[0., 1.]]*n
        data["qa"] = np.asarray([*answers, same, same], dtype=np.float32)
        inputs.append(data)
    return inputs


class TestAnalysis(unittest.TestCase):
    def test_axes_and_subgroups(self):
        a, b = fixture()
        report = h.summarize(a, b, 67)
        stats = report["results"]["all"]
        self.assertEqual(stats["clusters"], 4)
        self.assertEqual(stats["candidates"], 43)
        self.assertEqual(report["results"]["non_yesno"]["questions"], 4)
        self.assertEqual(report["results"]["clean"]["questions"], 4)
        self.assertEqual(stats["trivial_at_four"], 1)
        self.assertEqual(report["reader"]["common_unique"]["changed"], 0)
        self.assertIsNone(report["reader_sensitivity"])
        for i, e in enumerate(("mini", "bge")):
            for j, seed in enumerate((42, 73, 101, 151, 211)):
                for k, name in enumerate(("global", "question")):
                    observed = stats["by_seed"][e+"_"+name][str(seed)]
                    truth = b["qa"][10*i+2*j+k, :, 1].astype(float)
                    self.assertEqual(observed["f1"], truth.mean())
                    self.assertAlmostEqual(observed["complete2"], 100*np.isin(truth, (1, 10)).mean())
        self.assertEqual(len(stats["contrasts"]), 14)
        for k, block in stats["contrasts"].items():
            left, right = k.split("_minus_")
            for field, r in block.items():
                self.assertAlmostEqual(r["points"], stats["means"][left][field]-stats["means"][right][field])
                self.assertEqual(len(r["paired_seed_points"]), 5)
                check = k in report["primary_pairs"] and field in ("f1", "complete2")
                for width in ("98_75", "99_6875"):
                    self.assertEqual("bonferroni_"+width in r, check)
        for sub in ("clean", "non_yesno"):
            self.assertNotIn("bonferroni_", json.dumps(report["results"][sub]))
        json.dumps(report, allow_nan=False)

    def test_h9_bootstrap_and_nested_quantiles(self):
        a, b = fixture()
        report = h.summarize(a, b, 77)
        key = "mini_temperature_minus_mini_question"
        r = report["results"]["all"]["contrasts"][key]["f1"]
        delta = (a["qa"][2:15:3, :, 1]-b["qa"][1:10:2, :, 1]).astype(float)
        groups = [np.array(ids) for ids in ([0, 1], [2], [3, 4], [5])]
        samples = []
        rng = np.random.default_rng(7411)
        for size in (64, 13):
            clusters = rng.integers(4, size=(size, 4))
            seeds = rng.integers(5, size=(size, 5))
            for group, fits in zip(clusters, seeds):
                rows = np.concatenate([groups[k] for k in group])
                samples.append(delta[fits][:, rows].mean())
        a4, b4 = r["bonferroni_98_75"]
        a16, b16 = r["bonferroni_99_6875"]
        got = [a16, a4, r["low"], r["high"], b4, b16]
        expected = np.quantile(samples, [.05/32, .05/8, .025, .975, 1-.05/8, 1-.05/32])
        np.testing.assert_allclose(got, expected)
        np.testing.assert_allclose(got[1:-1], h9.limits(delta, a["cluster"], 77))
        self.assertEqual(r["paired_seed_points"], delta.mean(1).tolist())
        self.assertEqual(r["wins"], int((delta.mean(1) > 0).sum()))
        self.assertEqual(r["better"], int((delta > 0).sum()))
        self.assertEqual(r["worse"], int((delta < 0).sum()))

    def test_common_qa_and_drift(self):
        a, b = fixture()
        b["mini_global"][:] = b["trees"]
        b["qa"][0:10:2] = b["qa"][-1]
        b["qa"][b["qa"][..., 1] == 1.] = [100., 100.]
        report = h.summarize(a, b, 9)
        reader = report["reader"]
        self.assertEqual(reader["gold"]["changed"], 6)
        self.assertEqual(reader["trees"]["em"]["mean_change"], 100.)
        self.assertEqual(reader["common_unique"]["changed"], 6)
        self.assertGreaterEqual(reader["h11_neural_rows"]["changed"], 30)
        self.assertEqual(reader["h11_all_rows"]["changed"], int((b["qa"][..., 0] > 0).sum()))
        stats = report["results"]["all"]
        self.assertEqual(stats["means"]["mini_global"]["f1"], 1.)
        self.assertEqual(report["reader_sensitivity"]["means"]["mini_global"]["f1"], 100.)
        key = "mini_temperature_minus_mini_global"
        alt = report["reader_sensitivity"]["contrasts"][key]["f1"]
        self.assertAlmostEqual(stats["contrasts"][key]["f1"]["points"] - alt["points"], 99.)
        self.assertEqual(stats["means"]["mini_global"]["complete2"], 100.)

    def test_mismatch_rejected(self):
        for key in h.ALIGNED:
            a, b = fixture()
            b[key] = b[key][::-1].copy()
            if np.array_equal(b[key], a[key]):
                b[key] = b[key][:-1]
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                h.summarize(a, b, 7)
        for key in ("mini_global", "bge_question", "qa"):
            a, b = fixture()
            b[key] = b[key][:-1]
            with self.assertRaises(ValueError):
                h.summarize(a, b, 7)
        for idx, value in [((1, 1, 0), 42), ((-2, 0, 1), 2), ((0, 0, 1), np.nan)]:
            a, b = fixture()
            b["qa"][idx] = value
            with self.assertRaises(ValueError):
                h.summarize(a, b, 7)


if __name__ == "__main__":
    unittest.main()
