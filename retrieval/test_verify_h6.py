"""Offline positive and negative checks for the H6 archive verifier."""
import unittest

import numpy as np
import torch

import verify_h6 as audit
from test_h5_model import rows


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(109)
        self.rows = rows("musique")
        self.val = audit.h6.prev.batches("musique", self.rows, "cpu", False)

    @torch.inference_mode()
    def test_independent_transfer(self):
        for mode in ("equal1", "learned1", "destination", "lexical"):
            model = audit.h6.ranker(16, mode).eval()
            out = audit.h6.evaluate(model, self.val, self.rows)
            result = audit.independent_transfer(model, mode, out, self.rows)
            self.assertLess(result["transfer_error"], 5e-6)
            if mode in ("destination", "lexical"):
                out["weights"][0] = out["weights"][0][::-1]
                with self.assertRaisesRegex(ValueError, "routing"):
                    audit.independent_transfer(model, mode, out, self.rows)
            else:
                out["scores"][0] += .5
                with self.assertRaisesRegex(ValueError, "transfer"):
                    audit.independent_transfer(model, mode, out, self.rows)

    @torch.inference_mode()
    def test_exact_joint_and_subset(self):
        model = audit.h6.joint.SetScorer(16).eval()
        out = audit.h6.joint.evaluate(model, self.val, self.rows)
        for sample in (0, 2):
            result = audit.joint_replay(model, self.rows, self.val, out, sample)
            self.assertEqual(result["selected_sets_changed"], 0)
            self.assertEqual(result["questions_searched"], sample or len(self.rows))
        out["scores"][0] = 1.
        with self.assertRaisesRegex(ValueError, "joint ranks"):
            audit.joint_replay(model, self.rows, self.val, out, 0)

    def test_runtime_fields(self):
        mask = self.val[0][1][3]
        b = dict(device="cuda:0", queries=len(mask), padded_width=mask.shape[1],
                 candidates=int(mask.sum()), warmup=3, repeats=10, samples_ms=list(range(1, 11)),
                 median_ms=5.5, peak_extra_bytes=2000)
        audit.check_benchmark(b, self.val)
        for change in ({"device": "cpu"}, {"samples_ms": [np.nan]*10},
                       {"median_ms": 5.}, {"peak_extra_bytes": 0}, {"queries": 2}):
            with self.assertRaises(ValueError):
                audit.check_benchmark({**b, **change}, self.val)

    def test_architecture_sizes(self):
        self.assertEqual(audit.JOBS, audit.h6.JOBS)
        for mode, count in audit.PARAMETERS.items():
            model = audit.h6.joint.SetScorer(384) if mode == "setce" else audit.h6.ranker(384, mode)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)


if __name__ == "__main__":
    unittest.main()
