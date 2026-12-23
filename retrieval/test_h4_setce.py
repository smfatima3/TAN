"""Exercise joint token packing and resumable SetCE slices on CPU."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import h4_setce as sc


class TinyEncoder(torch.nn.Module):
    """A trainable scalar substitute to check optimizer and resume semantics."""
    def __init__(self, path):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(.01))

    def forward(self, x):
        return self.scale * x.sum(1).float()


class SetCETests(unittest.TestCase):
    def test_packing(self):
        tokens = sc._table([[101, 7, 102], [101, 4, 6, 102], [101, 9, 102]])
        x = sc._pack(tokens, np.array([0]), np.array([[1, 2]]))
        np.testing.assert_array_equal(x[0, :8], [101, 7, 102, 4, 6, 102, 9, 102])
        self.assertTrue(np.all(x[0, 8:] == 0))
        long = sc._table([[101] + [k] * 200 + [102] for k in range(1, 7)])
        x = sc._pack(long, np.array([0]), np.array([[1, 2, 3, 4, 5]]))
        self.assertEqual((x == 102).sum(), 6)
        self.assertEqual(x[0, -1], 102)
        self.assertTrue(all(i in x for i in range(1, 7)))

    def test_search_and_reranking(self):
        tok = sc._table([[101, 200+k, 102] for k in range(9)])
        sets = np.full((2, 10, 3), -1, np.int32)
        sets[0, :2] = [[0, 1, 2], [0, 1, 3]]
        sets[1, 0, :2] = [0, 1]
        scores, count, combined = sc._search(TinyEncoder(None), tok, np.array([5, 2]), 3,
                                              "cpu", sets)
        self.assertEqual(count, 20)
        self.assertEqual(set(np.argsort(-scores[:5])[:3]), {2, 3, 4})
        self.assertEqual(set(np.argsort(-combined[:5])[:3]), {0, 1, 3})
        np.testing.assert_array_equal(scores[5:], combined[5:])

    def test_resumption_and_proposal_validation(self):
        rows = [dict(qi=0, pi=[1, 2, 3, 4], y=[1, 1, 0, 0], groups=[[0, 1]])] * 17
        test = [dict(qi=0, pi=[1, 2, 3, 4])] * 34
        ids = [[101, 1000 + i, 102] for i in range(5)]
        proposals = np.full((34, 10, 3), -1, dtype=np.int32)
        proposals[:, 0, :] = [0, 1, 2]
        with tempfile.TemporaryDirectory() as tmp, patch.object(sc, "SetCE", TinyEncoder):
            out = Path(tmp)
            sc.prepare("qasper", rows, test, ids, out, limit=None)
            with self.assertRaises(ValueError):
                sc.attach_proposals(out, np.zeros_like(proposals))
            sc.attach_proposals(out, proposals)
            def run():
                return sc.step(out, None, "cpu", seconds=0)
            self.assertEqual(run()["progress"], 16)
            self.assertTrue((out/"resume.pt").exists())
            self.assertEqual(run()["phase"], "eval")
            self.assertTrue((out/"setce.safetensors").exists())
            self.assertEqual(run()["progress"], 32)
            with self.assertRaises(ValueError):
                sc.results(out)
            self.assertTrue(run()["done"])
            scores, meta = sc.results(out)
            other, combined = sc.results(out, combined=True)
            self.assertEqual(scores.shape, (34 * 4,))
            self.assertEqual(combined["eval_sets"], 34)
            self.assertEqual(meta["train_queries"], 17)
            self.assertEqual(set(np.argsort(-other[:4])[:3]), {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
