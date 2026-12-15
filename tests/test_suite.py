import tempfile
import unittest
from unittest.mock import patch

from tan.recent import RELEASES, label_order
from tan.suite import length_audit, run_one, schedule
from tan.train import support_indices, subset_indices


class SuiteTests(unittest.TestCase):
    def test_cli_plan_and_shot_coverage(self):
        specs = schedule("full", "goemotions", [1])
        self.assertEqual(sum(s["group"] == "main" for s in specs), 4)
        self.assertFalse(any(s["shots"] and s["train_limit"] for s in specs))
        legal = schedule("full", "ledgar", [42])
        self.assertEqual({s["shots"] for s in legal if s["shots"]}, {1, 5, 10, 20})
        rows = [{"labels": [i]} for i in range(28)]
        self.assertEqual(len(support_indices(rows, "goemotions", 1, 19)), 28)
        with self.assertRaises(ValueError):
            support_indices(rows, "goemotions", 2, 19)
        with self.assertRaises(ValueError):
            subset_indices(10, 14, 42)

    def test_restart_and_tampering(self):
        data = {s: [{"text": f"{s} {i}", "label": i} for i in range(5)]
                for s in ("train", "validation")}
        with tempfile.TemporaryDirectory() as tmp:
            spec = schedule("smoke", "ledgar", [42])[0]
            spec.update(train_limit=4, validation_limit=5)
            path, report = run_one(spec, data, {}, tmp)
            with patch("tan.suite.train", side_effect=AssertionError):
                self.assertEqual(run_one(spec, data, {}, tmp)[1], report)
            with self.assertRaisesRegex(ValueError, "Settings"):
                run_one(dict(spec, k=3), data, {}, tmp)
            with self.assertRaisesRegex(ValueError, "test"):
                run_one(spec, data, {}, tmp, test=True)
            (path / "best.pt").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "verification"):
                run_one(spec, data, {}, tmp)

    def test_release_registry_and_labels(self):
        self.assertEqual(len({k[:3] for k in RELEASES}), 6)
        for _, _, revision, _ in RELEASES.values():
            self.assertRegex(revision, "^[a-f0-9]{40}$")
        self.assertEqual(label_order({1: "a", 0: "b"}, ["a", "b"]), [1, 0])
        with self.assertRaises(ValueError):
            label_order({0: "LABEL_0"}, ["a"])

    def test_prefix_overlap(self):
        rows = {"train": [{"text": "The River ends"}],
                "validation": [{"text": "the river bends"}]}
        report = length_audit(rows, 2, 1)
        self.assertEqual(report["examples_with_train_prefix"], 1)
        self.assertEqual(report["clipped"], 1)
