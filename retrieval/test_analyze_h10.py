"""Synthetic, offline validation of the paired H10 analysis."""
import json
import unittest

import numpy as np
import analyze_h10 as h


def fixture():
    y = np.zeros((5, 10), bool)
    y[:, :2] = True
    data = dict(y=y, lengths=np.array([4, 5, 6, 10, 10]),
                cluster=np.array([2, 2, 4, 5, 7]), clean=np.array([1, 0, 1, 1, 0], bool),
                yesno=np.array([1, 1, 0, 0, 0], bool), seeds=np.array(h.SEEDS),
                trees=y.astype(float))
    for name in h.NEURAL:
        raw = np.tile(y.astype(float), (5, 1, 1))
        if name.endswith("_temperature"):
            raw[1:3, :, 2] = 3.
        if name.endswith("_weighted"):
            raw[:, :, 2:6] = 2.
        data[name] = raw
    qa = np.zeros((32, 5, 2), dtype=np.float32)
    qa[:30, :, 1] = np.arange(30)[:, None] + np.arange(5)
    qa[-2] = [0, 40]
    qa[-1] = [100, 100]
    data["qa"] = qa
    return data


class TestAnalysis(unittest.TestCase):
    def test_reader_layout_and_subsets(self):
        stats = h.summarize(fixture(), 12)["results"]
        allq = stats["all"]
        self.assertEqual(allq["clusters"], 4)
        self.assertEqual(allq["clean_questions"], 3)
        self.assertEqual(allq["yesno_questions"], 2)
        self.assertEqual(allq["trivial_at_four"], 1)
        for i, enc in enumerate(("mini", "bge")):
            for j, seed in enumerate((42, 73, 101, 151, 211)):
                for k, arm in enumerate(("tan", "weighted", "temperature")):
                    name = enc + "_" + arm
                    self.assertEqual(allq["by_seed"][name][str(seed)]["f1"], i*15+j*3+k+2)
        self.assertEqual(allq["means"]["trees"]["f1"], 40.)
        self.assertEqual(allq["means"]["gold"], dict(em=100., f1=100.))
        self.assertEqual(stats["non_yesno"]["questions"], 3)
        self.assertEqual(stats["non_yesno"]["means"]["bge_temperature"], dict(em=0., f1=26.))
        self.assertEqual(stats["clean"]["questions"], 3)
        self.assertEqual(stats["clean"]["clusters"], 3)
        json.dumps(stats, allow_nan=False)

    def test_primary_and_secondary_pairs(self):
        data = fixture()
        data["mini_tan"][0] = data["mini_weighted"][0]
        stats = h.summarize(data, 113)["results"]
        contrasts = stats["all"]["contrasts"]
        self.assertEqual(len(contrasts), 8)
        row = contrasts["mini_tan_minus_mini_weighted"]["complete2"]
        self.assertEqual(row["paired_seed_points"], [0., 100., 100., 100., 100.])
        self.assertEqual(row["points"], 80.)
        self.assertEqual((row["wins"], row["better"], row["worse"]), (4, 20, 0))
        row = contrasts["mini_tan_minus_trees"]["complete2"]
        self.assertEqual((row["points"], row["better"], row["worse"]), (-20., 0, 5))
        self.assertEqual(contrasts["bge_temperature_minus_bge_weighted"]["complete2"]["points"], 60.)
        self.assertEqual(contrasts["mini_tan_minus_mini_temperature"]["f1"]["points"], -2.)
        self.assertEqual(contrasts["bge_tan_minus_trees"]["f1"]["points"], -17.)
        adjusted = {(pair, field) for pair, rows in contrasts.items()
                    for field, row in rows.items() if "bonferroni_98_75" in row}
        self.assertEqual(adjusted, {(e+"_tan_minus_"+e+"_"+other, field)
                                    for e in ("mini", "bge") for other in ("temperature", "weighted")
                                    for field in ("complete2", "f1")})
        for name in ("clean", "non_yesno"):
            self.assertNotIn("bonferroni_98_75", json.dumps(stats[name]))

    def test_joint_bootstrap_against_literal_sampling(self):
        data = fixture()
        data["qa"][::3, 2:, 1] = 55.
        report = h.summarize(data, 77)
        row = report["results"]["all"]["contrasts"]["mini_tan_minus_mini_weighted"]["f1"]
        groups = [np.array([0, 1]), np.array([2]), np.array([3]), np.array([4])]
        delta = (data["qa"][0:15:3, :, 1] - data["qa"][1:15:3, :, 1]).astype(float)
        rng = np.random.default_rng(7411)
        samples = []
        for count in (64, 13):
            questions = rng.integers(4, size=(count, 4))
            seeds = rng.integers(5, size=(count, 5))
            for ids, fit in zip(questions, seeds):
                use = np.concatenate([groups[k] for k in ids])
                samples.append(delta[fit][:, use].mean())
        a, b = row["bonferroni_98_75"]
        expected = np.quantile(samples, [.00625, .025, .975, .99375])
        np.testing.assert_allclose([a, row["low"], row["high"], b], expected, atol=1e-12)

    def test_masks_and_optional_qa(self):
        data = fixture()
        data.pop("qa")
        data.pop("yesno")
        data["trees"][0] = [0., 0., 0., 0., np.nan, 5., 5., 5., 5., 5.]
        data["clean"][:] = True
        report = h.summarize(data, 8)
        self.assertFalse(report["has_qa"])
        self.assertIsNone(report["results"]["non_yesno"])
        self.assertIsNone(report["results"]["clean"])
        self.assertTrue(all(v == 100. for v in report["results"]["all"]["means"]["trees"].values()))
        data = fixture()
        data["yesno"][:] = True
        self.assertIsNone(h.summarize(data, 8)["results"]["non_yesno"])

    def test_bad_inputs(self):
        for key, index, value in [("qa", (0, 0, 1), np.nan), ("qa", (1, 2, 0), 1.),
                                  ("qa", (0, 0, 1), 101.), ("y", (0, 1), False),
                                  ("seeds", 1, 51), ("trees", (1, 0), np.inf),
                                  ("lengths", 0, 3)]:
            data = fixture()
            data[key][index] = value
            with self.assertRaises(ValueError):
                h.summarize(data, 8)
        for k in ("qa", "mini_tan", "bge_temperature", "yesno", "cluster"):
            data = fixture()
            data[k] = data[k][:-1]
            with self.assertRaises(ValueError):
                h.read_scores(data)


if __name__ == "__main__":
    unittest.main()
