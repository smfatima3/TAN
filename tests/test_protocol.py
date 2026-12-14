"""Exercise leakage guards, best-checkpoint restoration and metric conventions."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tan.data import audit, verified_file, SPLITS
from tan.metrics import targets, score, select_on_validation
from tan.train import parser, positive_weights, train, vocabulary


def fixture(task):
    result = {}
    for part in SPLITS:
        rows = []
        for i in range(4):
            item = {"text": f"{part} topic {i}"}
            if task == "goemotions":
                item.update(id=f"{part}-{i}", labels=[0, 27] if i == 0 else [i])
            else:
                item.update(label=i)
            rows.append(item)
        result[part] = rows
    return result


class ProtocolTests(unittest.TestCase):
    def test_weights_finite_for_unseen_training_labels(self):
        weights = positive_weights(fixture("goemotions")["train"])
        self.assertEqual(weights[27].item(), 2.0)
        self.assertEqual(weights[26].item(), 5.0)

    def test_ids_and_text_are_different_checks(self):
        splits = fixture("goemotions")
        splits["test"][1]["text"] = splits["train"][1]["text"]
        self.assertEqual(audit(splits, "goemotions")["test"]["distinct_text_overlap"]["train"], 1)
        splits["validation"][1]["id"] = splits["train"][1]["id"]
        with self.assertRaisesRegex(ValueError, "repeated"):
            audit(splits, "goemotions")
        legal = fixture("ledgar")
        legal["test"] = legal["train"]
        with self.assertRaisesRegex(ValueError, "Repeated LEDGAR"):
            audit(legal, "ledgar")

    def test_corrupt_cache_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.parquet"
            path.write_bytes(b"train")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                verified_file(path, "unused", hashlib.sha256(b"test").hexdigest())

    def test_neutral_and_full_label_universe(self):
        rows = fixture("goemotions")["train"]
        y = targets(rows, "goemotions")
        self.assertEqual(y[0, 27], 1)
        self.assertEqual(y.shape, (4, 28))
        val = select_on_validation(y, y * 0.3, [0.5, 0.2])
        self.assertEqual(val["threshold"], 0.2)
        self.assertAlmostEqual(val["macro_f1"], 5 / 28)
        self.assertFalse(val["constant_prediction"])
        self.assertTrue(score(y, np.ones_like(y), 0.5)["constant_prediction"])
        self.assertEqual(score(y, y * 0.1, val["threshold"])["micro_f1"], 0)
        self.assertNotIn("validation", vocabulary(rows, 32))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            score(y, np.full_like(y, np.nan), 0.5)

    def test_best_weights_and_threshold_used_once_on_test(self):
        data = fixture("goemotions")
        weights = []
        from tan.train import predict

        def capture(model, batches, device, multilabel):
            weights.append(model.classifier.weight.detach().clone())
            return predict(model, batches, device, multilabel)

        with tempfile.TemporaryDirectory() as tmp:
            args = parser().parse_args(["goemotions", "--out", tmp + "/run", "--epochs", "2",
                                        "--device", "cpu", "--dim", "8", "--layers", "1", "--test"])
            with patch("tan.train.predict", side_effect=capture), patch(
                "tan.train.select_on_validation",
                side_effect=[{"macro_f1": 0.4, "threshold": 0.2},
                             {"macro_f1": 0.2, "threshold": 0.4}],
            ):
                result = train(args, data, {})
            self.assertEqual(len(weights), 3)
            self.assertFalse(torch.equal(weights[0], weights[1]))
            torch.testing.assert_close(weights[0], weights[2])
            self.assertEqual(result["test"]["threshold"], 0.2)
            self.assertEqual(result["validation"]["epoch"], 1)
            self.assertTrue((args.out / "test.npz").exists())

    def test_ledgar_uses_argmax_and_no_test_by_default(self):
        data = fixture("ledgar")
        y = targets(data["train"], "ledgar")
        val = score(y, np.eye(100)[y], None)
        self.assertEqual(val["micro_f1"], 1)
        self.assertAlmostEqual(val["macro_f1"], 4 / 100)
        with tempfile.TemporaryDirectory() as tmp:
            args = parser().parse_args(["ledgar", "--out", tmp + "/run", "--device", "cpu",
                                        "--dim", "8", "--layers", "1", "--epochs", "1"])
            del data["test"]
            report = train(args, data, {})
            self.assertIsNone(report["validation"]["threshold"])
            self.assertNotIn("test", report)
            self.assertFalse((args.out / "test.npz").exists())
