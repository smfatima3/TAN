"""Synthetic checks for masked rankings, paired effects and uncertainty."""
import unittest

import numpy as np

import analyze_h9 as study


def fixture():
    gold = np.zeros((4, 10), bool)
    gold[:, :2] = True
    good = gold.astype(float)
    bad = np.zeros_like(good)
    bad[:, 2:6] = 1.
    result = dict(y=gold, lengths=np.array([4, 5, 6, 10]),
                  cluster=np.array([1, 1, 7, 8]), clean=np.array([0, 0, 1, 1], bool),
                  trees=good.copy(), ce=bad.copy(), adapted=good.copy(), seeds=np.array(study.SEEDS))
    for name in study.NEURAL:
        score = good if name.endswith("_tan") else bad
        result[name] = np.repeat(score[None], 5, axis=0)
    return result


class TestH9(unittest.TestCase):
    def test_tuned_and_budget_contrast(self):
        data = fixture()
        data["tuned"] = data["trees"].copy()
        result = study.summarize(data, repeats=32)["results"]["all"]
        self.assertEqual(result["contrasts"]["bge_tan_minus_tuned"]["complete2"]["points"], 0)
        self.assertEqual(result["effect_at_two_minus_effect_at_four"]["mini"]["points"], 25)

    def test_mask_ties_and_first_relevant(self):
        data = fixture()
        # A valid tie keeps both supports first. Padding is ignored even if nonfinite.
        data["ce"][0] = [0, 0, 0, 0, 100, np.inf, np.nan, 0, 0, 0]
        scores, *_ = study.read_scores(data)
        np.testing.assert_allclose(scores["ce"][0], [
            [100, 100, 100, 100, 100],
            [0, 0, 0, 50, 25],
            [0, 0, 0, 0, 20],
            [0, 0, 0, 0, 20]])

    def test_paired_effects_and_primary_family(self):
        data = fixture()
        data["mini_tan"][0] = data["ce"]
        stats = study.summarize(data, repeats=129)["results"]
        self.assertEqual(stats["all"]["clusters"], 3)
        self.assertEqual(stats["all"]["trivial_at_four"], 1)
        self.assertEqual(stats["clean"]["questions"], 2)
        self.assertEqual(stats["clean"]["means"]["ce"]["complete4"], 0.)
        self.assertEqual(stats["all"]["by_seed"]["mini_tan"]["42"]["complete4"], 25.)
        row = stats["all"]["contrasts"]["mini_tan_minus_mini_weighted"]["complete4"]
        self.assertEqual(row["paired_seed_points"], [0., 75., 75., 75., 75.])
        self.assertEqual(row["points"], 60.)
        self.assertEqual(row["wins"], 4)
        self.assertEqual((row["better"], row["worse"]), (12, 0))
        adverse = stats["all"]["contrasts"]["mini_tan_minus_trees"]["complete4"]
        self.assertEqual((adverse["better"], adverse["worse"]), (0, 3))
        zero = stats["all"]["contrasts"]["bge_tan_minus_trees"]["complete2"]
        self.assertEqual((zero["low"], zero["high"]), (0., 0.))
        for cohort, expected in [("all", 4), ("clean", 0)]:
            corrected = [r for contrast in stats[cohort]["contrasts"].values()
                         for r in contrast.values() if "bonferroni_98_75" in r]
            self.assertEqual(len(corrected), expected)
            for item in corrected:
                lo, hi = item["bonferroni_98_75"]
                self.assertLessEqual(lo, item["low"])
                self.assertGreaterEqual(hi, item["high"])

    def test_cluster_bootstrap_matches_literal_resampling(self):
        delta = np.random.default_rng(101).normal(size=(5, 4, 2, 3))
        cluster = np.array([1, 3, 3, 9])
        rng = np.random.default_rng(study.RNG_SEED)
        samples = []
        groups = [np.flatnonzero(cluster == value) for value in np.unique(cluster)]
        for count in (64, 13):
            qs = rng.integers(len(groups), size=(count, len(groups)))
            seeds = rng.integers(5, size=(count, 5))
            for ids, row in zip(qs, seeds):
                use = np.concatenate([groups[i] for i in ids])
                samples.append(delta[row][:, use].mean((0, 1)))
        expected = np.quantile(samples, [.00625, .025, .975, .99375], axis=0)
        np.testing.assert_allclose(study.limits(delta, cluster, 77), expected, atol=1e-12)

    def test_rejections_and_empty_subset(self):
        for key, index, value in (("y", (0, 9), True), ("y", (1, 1), False),
                                  ("lengths", 0, 3), ("lengths", 3, 11),
                                  ("seeds", 1, 999), ("trees", (0, 0), np.nan)):
            data = fixture()
            data[key][index] = value
            with self.assertRaises(ValueError):
                study.read_scores(data)
        data = fixture()
        data["clean"][:] = False
        self.assertIsNone(study.summarize(data, repeats=10)["results"]["clean"])
        data["bge_tan"] = data["bge_tan"][:-1]
        with self.assertRaises(ValueError):
            study.read_scores(data)


if __name__ == "__main__":
    unittest.main()
