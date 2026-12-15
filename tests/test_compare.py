import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tan.compare import compare, _sign_flip_p, _holm


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = []
        for seed in (16, 42):
            for variant in ("self", "knn"):
                path = Path(tmp.name) / f"{variant}-{seed}"
                path.mkdir()
                metadata = {
                    "task": "ledgar", "source": {"splits": {"test": {"rows": 300}}},
                    "train_rows": 200, "subset_seed": 123, "epochs": 1, "lr": 0.01,
                    "batch_size": 2, "validation_grid": [None], "balance": False, "versions": {},
                    "source_sha256": {}, "device": "cpu", "model": {"variant": variant},
                    "seed": seed, "validation": {"threshold": None}, "test": {"macro_f1": 1.0}
                }
                (path / "metrics.json").write_text(json.dumps(metadata), encoding="utf-8")
                y = np.arange(300) % 100
                np.savez(path / "test.npz", truth=y, scores=np.eye(100)[y])
                self.paths.append(path)

    def test_paired(self):
        report = compare(self.paths, "test", "self")
        self.assertEqual(report["seeds"], [16, 42])
        self.assertEqual(report["variants"]["knn"]["mean_delta"], 0)

    def test_reject_unpaired_and_duplicate_runs(self):
        with self.assertRaisesRegex(ValueError, "identical sets"):
            compare(self.paths[:-1], "test", "self")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            compare(self.paths + self.paths[:1], "test", "self")

    def test_reject_inconsistent_report(self):
        np.savez(self.paths[0] / "test.npz", truth=np.arange(300) % 100, scores=np.zeros((300, 100)))
        with self.assertRaisesRegex(ValueError, "differs"):
            compare(self.paths, "test", "self")

    def test_reject_permuted_truth_even_with_perfect_predictions(self):
        y = np.arange(300)[::-1] % 100
        np.savez(self.paths[1] / "test.npz", truth=y, scores=np.eye(100)[y])
        with self.assertRaisesRegex(ValueError, "Ordered ground truth"):
            compare(self.paths, "test", "self")

    def test_reject_inconsistent_threshold(self):
        p = self.paths[0] / "metrics.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["test"]["threshold"] = 0.5
        p.write_text(json.dumps(d), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "threshold"):
            compare(self.paths, "test", "self")

    def test_sign_flip_and_holm(self):
        self.assertEqual(_sign_flip_p([0.1] * 5), 2 / 32)
        self.assertEqual(_sign_flip_p([0, 0, 0]), 1)
        self.assertEqual(_holm({"a": 0.02, "b": 0.03}), {"a": 0.04, "b": 0.04})
