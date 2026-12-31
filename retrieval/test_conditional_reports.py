"""Offline regression checks for the public tables and historical refit."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from check_conditional_reports import ROOT, STUDY, verify_selection, verify_controls
from refit_selection import compare
from test_p1_eval import fixture


class ReportTests(unittest.TestCase):
    def test_published_reports(self):
        verify_controls(ROOT)
        for ds, gain in (("wiki", 1.53), ("hotpot", 127 / 150)):
            effect = verify_selection(ROOT, ds)
            self.assertAlmostEqual(effect["points"], gain)
            self.assertEqual(effect["wins"], 5)
            self.assertGreater(effect["bonferroni_97_5"][0], 0)

    def test_reject_mismatched_reports(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / "wiki", root / "wiki")
            report = root / "wiki" / "eval.json"
            data = json.loads(report.read_bytes())
            data["results"]["all"]["contrasts"][STUDY]["gains_same_correct_anchor"] += 1
            report.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Anchor mismatch"):
                verify_selection(root, "wiki")

    def test_matched_predictions(self):
        ref, pred = fixture()
        new = dict(ref)
        for key in ("mini", "bge"):
            new[key + "_first"] = ref[key + "_temperature"]
            new[key + "_joint"] = new[key + "_set"] = pred[key + "_joint"]
        result = compare(ref, pred, new)
        self.assertEqual(result["bge"]["source"], 50.)
        self.assertEqual(result["mini"]["phase1"], result["mini"]["phase2_conditional"])
        new["seeds"] = np.flip(ref["seeds"])
        with self.assertRaisesRegex(ValueError, "Phase 2 mismatch"):
            compare(ref, pred, new)
