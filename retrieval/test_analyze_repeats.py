"""Offline tests of repeat seed alignment and replay diagnostics."""
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import analyze_h4 as h4
import analyze_repeats as repeats


class Repeats(unittest.TestCase):
    def setUp(self):
        self.scorer = h4.Scorer([dict(n=4, gold=[0, 1], groups=[[0, 1]]),
                                 dict(n=3, gold=[1, 2], groups=[[1, 2]])], 2)
        self.ranks = np.array([0, -1, -2, -3, -2, 0, -1], dtype=np.float32)

    def test_replay_distinguishes_order_changes_and_set_changes(self):
        exact = repeats._agreement(self.ranks, self.ranks, self.scorer)
        self.assertTrue(exact["exact"])
        self.assertEqual(exact["changed_rankings"], 0)
        replay = np.array([-1, 0, -2, -3, 0, -2, -1], dtype=np.float32)
        check = repeats._agreement(self.ranks, replay, self.scorer)
        self.assertFalse(check["exact"])
        self.assertEqual(check["changed_slots"], 4)
        self.assertEqual(check["changed_rankings"], 2)
        self.assertEqual(check["changed_topk_sets"], 1)
        self.assertEqual(check["replay_minus_original"]["complete"], -50)
        json.dumps(check, allow_nan=False)

    def test_seed_order_and_paired_contrasts(self):
        labels = self.scorer(self.ranks)
        rows = np.stack([labels - i for i in range(5)])
        values = {k: rows for k in (*h4.ANCHORS, "paraset")}
        values.update({k: rows - 5 for k in h4.SINGLE})
        values["bear"] = labels[None]
        clusters = np.array(["p1", "p2"])
        result = repeats._means(values, clusters, self.scorer.n)
        for arm in repeats.FITTED:
            self.assertEqual(list(result["by_seed"][arm]), list(map(str, h4.SEEDS)))
        self.assertEqual(list(result["by_seed"]["bear"]), ["fixed"])
        self.assertEqual(result["means"]["combined"]["complete"], 93)
        self.assertEqual(result["by_seed"]["setce"]["211"]["complete"], 91)
        paired = h4._contrasts(values, clusters, False)["hybrid"]["combined"]["complete"]
        self.assertEqual(paired["paired_seed_points"], [5] * 5)
        self.assertEqual(paired["high"], paired["low"])

    def test_wrong_fit_seed_or_score_digest(self):
        with ZipFile(BytesIO(), "w") as z:
            blob = BytesIO()
            np.save(blob, self.ranks)
            z.writestr("scores/qasper-cage-73.npy", blob.getvalue())
            r = dict(count=7, seed=42, epochs=50, parse="spaCy en_core_web_lg",
                     coreference="nearest antecedent", digest=h4._sha(blob.getvalue()))
            primary = dict(records={"qasper-cage": r.copy()})
            extra = dict(records={"qasper-cage-73": r})
            def read():
                return repeats._repeat_scores(z, "qasper", "cage", 73, primary, extra, self.scorer)
            with self.assertRaisesRegex(ValueError, "seed"):
                read()
            r["seed"] = 73
            np.testing.assert_array_equal(read(), self.ranks)
            r["digest"] = "wrong"
            with self.assertRaisesRegex(ValueError, "digest"):
                read()

    def test_incomplete_grid_rejected(self):
        primary = dict(datasets=h4.POOLS, source={}, models={}, spacy=h4.SPACY,
                       budget=h4.BUDGET, training_counts=h4.TRAIN,
                       qasper_revision="q", musique_revision="m")
        extra = dict(primary, status="complete", seeds=repeats.EXTRA, records={},
                     source={"h4_repeats.py": h4._sha(b"test")})
        with ZipFile(BytesIO(), "w") as z, patch.object(Path, "read_bytes", return_value=b"test"):
            z.writestr("manifest.json", json.dumps(extra))
            with self.assertRaisesRegex(ValueError, "repeat records"):
                repeats._manifest(z, Path("."), primary)


if __name__ == "__main__":
    unittest.main()
