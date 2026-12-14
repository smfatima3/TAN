import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tan.compare import compare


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
