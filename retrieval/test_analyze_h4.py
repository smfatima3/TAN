"""Small in-memory checks for H4 validation and clustered comparisons."""
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import analyze_h4 as h


def array_bytes(v):
    blob = BytesIO()
    np.save(blob, v)
    return blob.getvalue()


class Audit(unittest.TestCase):
    def setUp(self):
        self.scorer = h.Scorer([dict(n=4, gold=[1, 3], groups=[[1, 3]]),
                                dict(n=3, gold=[2], groups=[])], 2)
        self.rank = np.array([-2, -1, -3, 0, -2, 0, -1], dtype=np.float32)

    def test_partial_opt_in_and_source_hash(self):
        source = Path(__file__).parent
        models = dict.fromkeys(["minilm", "ettin", "bge", "contriever"])
        pin = h._sha(json.dumps(models, sort_keys=True, separators=(",", ":")).encode())
        meta = dict(source={n: h._sha((source/n).read_bytes()) for n in h.SOURCES},
                    datasets=h.POOLS, records={}, status="encode", seeds=h.SEEDS, budget=h.BUDGET,
                    training_counts=h.TRAIN, models=models, spacy=h.SPACY,
                    input_counts=dict(minilm=37137, ettin=89015, bge=80000, contriever=90000))
        with patch.object(h, "MODELS_SHA256", pin):
            for valid in (True, False):
                blob = BytesIO()
                if not valid:
                    meta["source"]["h4_run.py"] = "wrong"
                with ZipFile(blob, "w") as z:
                    z.writestr("manifest.json", json.dumps(meta))
                with ZipFile(blob) as z:
                    if valid:
                        with self.assertRaisesRegex(ValueError, "Incomplete"):
                            h._manifest(z, source, False)
                        _, complete, missing = h._manifest(z, source, True)
                        self.assertFalse(complete)
                        self.assertEqual(len(missing), 26)
                    else:
                        with self.assertRaisesRegex(ValueError, "source"):
                            h._manifest(z, source, True)

    def test_score_integrity_loss_and_permutation(self):
        key = "qasper-paraset-42"
        def validate(v, **overrides):
            raw = array_bytes(v)
            record = dict(digest=h._sha(raw), count=7, budget=2, dim=768, seed=42, epochs=6,
                          parameters=900, losses=[.2]*6)
            record.update(overrides)
            blob = BytesIO()
            with ZipFile(blob, "w") as z:
                z.writestr(f"scores/{key}.npy", raw)
            with ZipFile(blob) as z:
                return h._predictions(z, key, record, self.scorer)

        np.testing.assert_array_equal(validate(self.rank), self.rank)
        for v, kwargs in [(self.rank, dict(digest="wrong")), (self.rank[:-1], {}),
                          (self.rank, dict(losses=[np.nan]*6)), (self.rank, dict(seed=73)),
                          (self.rank*2, {}), (self.rank.astype(np.float64), {})]:
            with self.assertRaises(ValueError):
                validate(v, **kwargs)

    def test_proposal_membership_and_winner(self):
        sets = np.full((2, 10, 2), -1, dtype=np.int32)
        sets[:, 0] = [[1, 3], [1, 2]]
        sets[:, 1] = [[0, 1], [0, 2]]
        raw = array_bytes(sets)
        combined = np.array([0, -1, -2, -3, 0, -2, -1])
        self.assertEqual(h._proposals(raw, self.scorer, self.rank, combined), 4)
        with self.assertRaisesRegex(ValueError, "outside"):
            h._proposals(raw, self.scorer, self.rank, np.array([0, -2, -1, -3, 0, -2, -1]))
        with self.assertRaisesRegex(ValueError, "first proposal"):
            h._proposals(raw, self.scorer, combined)
        sets[0, 2] = sets[0, 1]
        with self.assertRaisesRegex(ValueError, "Invalid"):
            h._proposals(array_bytes(sets), self.scorer, self.rank)

    def test_shared_resampling_and_fixed_baseline(self):
        # Only the first query contributes to complete and complete5.
        labels = self.scorer(self.rank)
        seed_values = np.arange(5)[:, None, None] + labels
        values = dict(hybrid=seed_values, mix=seed_values-1, uniform=seed_values+1,
                      paraset=seed_values-2, cage=labels[None], bear=labels[None])
        clusters = np.array(["doc1", "doc2"])
        report = h._means(values, clusters, self.scorer.n)
        self.assertEqual(report["counts"]["eligible"], 1)
        self.assertEqual(list(report["by_seed"]["cage"]), ["42"])
        self.assertEqual(list(report["by_seed"]["bear"]), ["fixed"])
        self.assertEqual(len(report["by_seed"]["paraset"]), 5)
        diffs = h._contrasts(values, clusters, False)
        self.assertEqual(diffs["hybrid"]["cage"]["complete"]["paired_seed_points"], list(range(5)))
        self.assertEqual(diffs["mix"]["bear"]["f1"]["questions"], 2)
        self.assertEqual(diffs["mix"]["bear"]["complete"]["questions"], 1)
        for key in ("points", "low", "high"):
            self.assertAlmostEqual(diffs["uniform"]["paraset"]["recall"][key], 3)
        np.testing.assert_allclose(
            [diffs["hybrid"]["cage"]["f1"][k] for k in ("low", "high")],
            h.intervals((seed_values - labels)[..., 1], clusters))
        json.dumps(diffs, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
