"""CPU checks for the validation-only attention diagnostics."""
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tan.diagnostics import _head_sums, diagnose, main, measure
from tan.metrics import N_LABELS
from tan.model import TANClassifier


def fixture(path, task, variant="knn", seed=42):
    vocab = {"red": 2, "blue": 3}
    config = dict(vocab_size=4, num_labels=N_LABELS[task], variant=variant, dim=8,
                  heads=2, layers=2, dropout=0.4, k=2, max_length=3)
    model = TANClassifier(**config)
    checkpoint = {"config": config, "vocab": vocab, "model": model.state_dict(), "epoch": 1}
    torch.save(checkpoint, path / "best.pt")
    source = {"sha256": {"validation": "fixture"}}
    report = {"task": task, "model": config, "validation": {"epoch": 1},
              "seed": seed, "source": source}
    (path / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
    rows = [{"text": t, "labels": [0], "label": 0} for t in ("red blue", "", "red", "blue red blue red")]
    return {"validation": rows}, source


class DiagnosticsTests(unittest.TestCase):
    def test_per_head_entropy_before_averaging_with_padding_and_singletons(self):
        # Head zero is uniform over two valid keys. Head one attends to self.
        # An internal pad separates positions that are one token apart.
        mask = torch.tensor([[1, 0, 1], [0, 1, 0], [0, 0, 0]], dtype=torch.bool)
        weights = torch.eye(3).repeat(3, 2, 1, 1)
        weights[0, 0] = torch.tensor([0.5, 0, 0.5])
        sums = _head_sums(weights, mask)
        expected = torch.tensor([[2 * math.log(2), 2, 1], [0, 0, 0]], dtype=torch.float64)
        torch.testing.assert_close(sums, expected)

    def test_hooks_inspect_actual_heads_and_restore_model(self):
        torch.manual_seed(1)
        model = TANClassifier(8, 2, dim=8, heads=2, layers=2, max_length=3)
        ids = torch.tensor([[1, 2, 3], [2, 0, 0]])
        mask = ids.ne(0)
        batches = [(ids, mask, None)]
        with self.assertRaisesRegex(ValueError, "eval"):
            measure(model, batches, "cpu")
        model.eval()
        # Force just the first head in layer zero to be uniform.
        with torch.no_grad():
            model.layers[0].attention.in_proj_weight[:4].zero_()
        original = model(ids, mask)
        result = measure(model, batches, "cpu")
        self.assertEqual(result["queries_per_head"], 4)
        self.assertEqual(len(result["heads"]), 4)
        normalized = [head["normalized_entropy"] for head in result["heads"]]
        self.assertAlmostEqual(normalized[0], 0.75, places=6)
        self.assertLess(max(normalized[1:]), 0.75)
        self.assertAlmostEqual(result["heads"][0]["mean_distance_tokens"], 2 / 3, places=6)
        with self.assertRaisesRegex(ValueError, "No valid"):
            measure(model, [(ids, torch.zeros_like(mask), None)], "cpu")
        for layer in model.layers:
            self.assertFalse(layer.attention._forward_hooks)
            self.assertFalse(layer.attention._forward_pre_hooks)
        torch.testing.assert_close(model(ids, mask), original)

    def test_cli_matches_validation_inputs_between_variants_on_both_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for task in N_LABELS:
                data = fixture(path, task)
                output = io.StringIO()
                with patch("tan.diagnostics.load", return_value=data), patch("sys.stdout", output), patch(
                    "sys.argv", ["tan.diagnostics", tmp, "--cache", tmp, "--samples", "3", "--device", "cpu"]
                ):
                    main()
                first = json.loads(output.getvalue())
                self.assertEqual(first["split"], "validation")
                self.assertEqual(first["task"], task)
                self.assertEqual(first["samples"], 3)
                data = fixture(path, task, "dense", seed=73)
                with patch("tan.diagnostics.load", return_value=data):
                    second = diagnose(path, path, 3, "cpu")
                    with self.assertRaisesRegex(ValueError, "samples"):
                        diagnose(path, path, 5, "cpu")
                for key in ("row_indices", "input_sha256", "queries_per_head"):
                    self.assertEqual(first[key], second[key])

    def test_wrong_manifest_and_incomplete_weights_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows, _ = fixture(path, "ledgar")
            with patch("tan.diagnostics.load", return_value=(rows, {})):
                with self.assertRaisesRegex(ValueError, "manifest"):
                    diagnose(path, path, 2, "cpu")
            checkpoint = torch.load(path / "best.pt", weights_only=True)
            del checkpoint["model"]["classifier.weight"]
            torch.save(checkpoint, path / "best.pt")
            with self.assertRaisesRegex(RuntimeError, "classifier.weight"):
                diagnose(path, path, 2, "cpu")
