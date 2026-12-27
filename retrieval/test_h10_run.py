"""Offline end-to-end checks on synthetic pools with an explicit reader order."""
import unittest
from unittest.mock import patch
import numpy as np
import torch

import h10_run as run
from test_h5_model import rows


class TestRunner(unittest.TestCase):
    def test_pair_order(self):
        labels = [dict(order=[3, 2, 0, 1]), dict(order=[1, 2, 0, 3, 4])]
        x = np.zeros((2, 10))
        x[:, 0], x[:, 1], x[:, 2], x[:, 3] = 1, 2, 4, 4
        x[0, 4:] = 100
        scores = dict(lengths=np.array([4, 5]), trees=x, y=np.zeros_like(x, dtype=bool))
        scores["y"][:, [0, 3]] = True
        for e in run.ENCODERS:
            for arm in run.ARMS:
                scores[e+"_"+arm] = np.stack([x.copy() for _ in run.br.SEEDS])
        scores["bge_temperature"][2, :, 1] = 10
        pairs = run.reader_indices(scores, labels)
        self.assertEqual(pairs.shape, (32, 2, 2))
        np.testing.assert_array_equal(pairs[23], [[2, 0], [2, 0]])
        np.testing.assert_array_equal(pairs[0], [[0, 1], [0, 3]])
        np.testing.assert_array_equal(pairs[-2], pairs[0])
        np.testing.assert_array_equal(pairs[-1], [[3, 1], [1, 3]])
        labels[0]["order"] = [0, 0, 1, 3]
        with self.assertRaises(ValueError):
            run.reader_indices(scores, labels)

    def test_matched_fit(self):
        dataset = rows("musique")[:2]
        for r in dataset:
            r["p"] = np.pad(r["p"], ((0, 0), (0, 368)))
            r["q"] = np.pad(r["q"], (0, 368))
            r["groups"] = [[0, 2]]
            r["y"][4:] = 0.
        with patch.dict(run.br.BATCH, hotpot=256):
            b = run.prev.batches("hotpot", dataset, "cpu", True)
            v = run.prev.batches("hotpot", dataset, "cpu", False)
            for arm in run.ARMS:
                net, losses, change = run.fit_one(b, arm, 42, "cpu")
                self.assertEqual(len(losses), 6)
                self.assertGreater(change, 0)
                p = run.old.predict(net, v, 2)
                self.assertTrue(np.isfinite(p).all())
                self.assertEqual(p.shape, (2, 10))
                if arm == "temperature":
                    self.assertTrue(torch.isfinite(net.temp_head.weight).all())
