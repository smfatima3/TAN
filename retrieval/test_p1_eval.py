"""CPU-only tests of the Phase 1 score audit."""
import unittest
import numpy as np

from p1_eval import ENCODERS, RNG_SEED, SEEDS, describe, limits, summarize, validate


def fixture():
    n = 4
    y = np.zeros((n, 10), bool)
    y[:, :2] = True
    tree = np.zeros_like(y, dtype=float)
    tree[:, :4] = [1, 1, 1, 0]  # archive's stable ties keep positions 0 then 1
    tree[:, 4:] = 1000  # masked
    src = np.broadcast_to(tree, (len(SEEDS), n, 10)).copy()
    src[:, 1, :4] = [2, 1, 3, 0]  # anchor misses
    src[:, 2, :4] = [3, 1, 2, 0]  # second misses
    second = np.broadcast_to(np.array([[0,1],[2,0],[0,1],[0,1]]), (5,n,2)).copy()
    ref = dict(y=y, trees=tree, cluster=np.array([3,3,8,22]), clean=np.array([1,0,1,0]),
               seeds=np.array(SEEDS), lengths=np.full(n, 4))
    pred = {}
    for enc in ENCODERS:
        ref[enc+"_temperature"] = src.copy()
        pred[enc+"_joint"] = second.copy()
    return ref, pred


class TestPhase1Evaluation(unittest.TestCase):
    def test_estimands(self):
        ref, pred = fixture()
        result = summarize(ref, pred, 91)["results"]
        full = result["all"]
        self.assertEqual(full["clusters"], 3)
        self.assertEqual(full["means"]["trees"]["complete2"], 100.)
        self.assertEqual(full["means"]["mini_temperature"]["complete2"], 50.)
        self.assertAlmostEqual(full["means"]["mini_temperature"]["second_given_first"], 200./3)
        self.assertEqual(full["means"]["mini_joint"]["complete2"], 75.)
        self.assertEqual(full["means"]["mini_joint"]["recall2"], 87.5)
        self.assertEqual(full["means"]["mini_joint"]["second_given_first"], 100.)
        self.assertEqual(full["by_seed"]["mini_joint"]["42"]["first_hit"], 75.)
        self.assertIsNone(describe(np.zeros((1, 2), bool))["second_given_first"])
        d = full["contrasts"]["mini_joint_minus_mini_temperature"]["complete2"]
        self.assertEqual((d["points"],d["wins"],d["better"],d["worse"]),(25.,5,5,0))
        self.assertEqual(d["paired_seed_points"],[25.]*5)
        self.assertIn("bonferroni_99_375",d)
        t = full["contrasts"]["bge_joint_minus_trees"]["complete2"]
        self.assertEqual((t["points"],t["losses"],t["worse"]),(-25.,5,5))
        self.assertEqual(result["clean"]["means"]["bge_joint"]["complete2"],100.)
        self.assertNotIn("bonferroni_99_375",
                         result["clean"]["contrasts"]["bge_joint_minus_trees"]["complete2"])

    def test_reject_changed_anchor_or_invalid_pair(self):
        for pair in ((1,0),(0,4),(0,-1),(0,0)):
            ref, pred = fixture()
            pred["bge_joint"][0,0] = pair
            with self.assertRaises(ValueError):
                validate(ref,pred)
        ref, pred = fixture()
        pred["seeds"] = np.array(SEEDS[::-1])
        with self.assertRaises(ValueError):
            validate(ref,pred)
        ref, pred = fixture()
        ref["y"][0,4] = True
        with self.assertRaises(ValueError):
            validate(ref,pred)

    def test_cluster_reweighting_matches_direct_resampling(self):
        cluster = np.array([5,5,5,6,12])
        rng = np.random.default_rng(RNG_SEED)
        d = np.arange(5*5*3).reshape(5,5,3).astype(float)
        groups = np.unique(cluster)
        repetitions = 123
        raw = []
        for start in range(0, repetitions, 64):
            rows = min(64,repetitions-start)
            questions = rng.integers(len(groups),size=(rows,len(groups)))
            seeds = rng.integers(5,size=(rows,5))
            for new, selected in zip(questions,seeds):
                sample = np.concatenate([np.flatnonzero(cluster == groups[i]) for i in new])
                raw.append(d[selected][:,sample].mean((0,1)))
        expected = np.quantile(raw,[.003125,.025,.975,.996875],axis=0)
        np.testing.assert_allclose(limits(d,cluster,repetitions),expected,atol=1e-12)


if __name__ == "__main__":
    unittest.main()
