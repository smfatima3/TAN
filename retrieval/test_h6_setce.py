"""Regression checks for the matched-input joint passage selector."""
import hashlib
import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
from safetensors.torch import load_file
import torch

import h5_run
import h6_setce as joint


def example(n, count):
    rng = np.random.default_rng(n)
    gold = list(range(count))
    links = (np.arange(n)[:, None] + np.arange(1, 7)) % n
    return dict(y=np.isin(np.arange(n), gold).astype(np.float32), groups=[gold],
                q=rng.normal(size=16), p=rng.normal(size=(n, 16)),
                topic=links[:, :3], x=rng.normal(size=(n, 12)),
                edges=links, attributes=np.zeros((n, 6, 12), np.float32))


class TestJointScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.rows = [example(9, 2), example(7, 3), example(8, 4)]
        self.val = h5_run.batches("musique", self.rows, "cpu", False)
        self.inputs = self.val[0][1][:4]
        torch.manual_seed(23)
        self.model = joint.SetScorer(16).eval()

    @torch.inference_mode()
    def test_exhaustive_search_and_ordering(self):
        scores, singles = joint.search(self.model, *self.inputs)
        # Independent scalar enumeration using only real passages.
        for i, live in enumerate(self.inputs[3]):
            n = int(live.sum())
            x, q, p, mask = (t[i:i+1] for t in self.inputs)
            single, logits, values = self.model(x[:, :n], q, p[:, :n], mask[:, :n])
            def utility(members):
                ids = list(members)
                prob = logits[0, ids].softmax(0)
                vector = (prob[..., None] * values[0, ids]).sum(0).flatten()
                return float(single[0, ids].mean() + self.model.read(vector).squeeze())
            winner = max(itertools.combinations(range(n), 4), key=utility)
            expected = sorted(range(n), key=lambda j: (j not in winner, -float(singles[i, j])))
            self.assertEqual(scores[i].argsort(descending=True)[:n].tolist(), expected)
            torch.testing.assert_close(singles[i, :n], single[0])

    @torch.inference_mode()
    def test_invariance_and_ties(self):
        cache = self.model(*self.inputs)
        ids = torch.tensor([[[0, 1, 3, -1], [3, -1, 1, 0]]]).expand(3, -1, -1)
        sets = self.model.score(cache, ids)
        torch.testing.assert_close(sets[:, 0], sets[:, 1])
        for param in self.model.parameters():
            param.zero_()
        scores, _ = joint.search(self.model, *self.inputs)
        self.assertTrue(torch.equal(scores, -torch.arange(9).expand(3, -1)))

    def test_training_perturbations(self):
        y = self.val[0][2]
        mask = self.inputs[3]
        a, b = joint.perturbations(y, mask, random.Random(5))
        c, d = joint.perturbations(y, mask, random.Random(5))
        self.assertTrue(torch.equal(a, c) and torch.equal(b, d))
        for i in range(len(y)):
            self.assertEqual(int(b[i, 0]), 0)
            self.assertEqual(a[i, 0][a[i, 0] >= 0].tolist(), torch.where(y[i] > 0)[0].tolist())
            self.assertTrue((a[i] < mask[i].sum()).all())
        with self.assertRaises(ValueError):
            joint.perturbations(y + (~mask).float(), mask, random.Random(5))

    def test_fit_archive_and_replay(self):
        train = h5_run.batches("musique", self.rows, "cpu", True)
        rows = [dict(p=x["p"]) for x in self.rows]
        with tempfile.TemporaryDirectory() as work:
            args = work, "musique", "setce", 42, train, self.val, rows, "cpu"
            stats = joint.fit(*args)
            base = Path(work) / "musique" / "fits" / "setce-42"
            self.assertEqual(json.loads(base.with_suffix(".json").read_bytes()), stats)
            self.assertEqual(stats["epochs"], 6)
            self.assertEqual(stats["benchmark"]["repeats"], 10)
            self.assertGreater(stats["benchmark"]["median_ms"], 0.)
            self.assertIsNone(stats["benchmark"]["peak_extra_bytes"])
            for suffix, tag in ((".npz", "predictions"), (".safetensors", "weights")):
                digest = hashlib.sha256(base.with_suffix(suffix).read_bytes()).hexdigest()
                self.assertEqual(stats[tag + "_sha256"], digest)
            self.model.load_state_dict(load_file(str(base.with_suffix(".safetensors"))))
            replay = joint.evaluate(self.model, self.val, rows)
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as stored:
                np.testing.assert_array_equal(stored["lengths"], [9, 7, 8])
                for k in replay:
                    np.testing.assert_array_equal(replay[k], stored[k])
            with self.assertRaises(FileExistsError):
                joint.fit(*args)
            with self.assertRaises(ValueError):
                joint.evaluate(self.model, self.val * 2, rows)
            with self.assertRaises(ValueError):
                joint.evaluate(self.model, self.val, rows[::-1])


if __name__ == "__main__":
    unittest.main()
