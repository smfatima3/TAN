"""Synthetic checks for fixed-budget contrasts and exact selection."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save
import torch

import h5_model
import h5_run
import h6_setce
import h7_joint as joint


def example(n, count):
    rng = np.random.default_rng(n)
    gold = rng.choice(n, count, replace=False).tolist()
    links = (np.arange(n)[:, None] + np.arange(1, 7)) % n
    return dict(y=np.isin(np.arange(n), gold).astype(np.float32), groups=[gold],
                q=rng.normal(size=16), p=rng.normal(size=(n, 16)),
                topic=links[:, :3], x=rng.normal(size=(n, 12)),
                edges=links, attributes=np.zeros((n, 6, 12), np.float32))


class TestFourSets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.rows = [example(11, 2), example(7, 3), example(8, 4)]
        self.train = h5_run.batches("musique", self.rows, "cpu", True)
        self.val = h5_run.batches("musique", self.rows, "cpu", False)
        self.inputs = self.val[0][1]
        torch.manual_seed(23)
        self.weights = save(h5_model.Ranker(16, "learned1").state_dict())

    def test_matched_four_sets_and_refresh(self):
        y, mask, cos = self.train[0][2], self.inputs[3], self.inputs[0][..., 10]
        joint._validate_train(self.train)
        rng = torch.Generator().manual_seed(123)
        sets, ranks = joint.contrasts(y, mask, cos, rng)
        others, _ = joint.contrasts(y, mask, cos, rng)
        self.assertFalse(torch.equal(sets, others))
        again, _ = joint.contrasts(y, mask, cos, torch.Generator().manual_seed(123))
        torch.testing.assert_close(sets, again)
        for i, preds in enumerate(sets):
            live = set(torch.where(mask[i])[0].tolist())
            gold = set(torch.where(y[i] > 0)[0].tolist())
            positive = set(preds[0].tolist())
            self.assertEqual(int(ranks[i, 0]), 0)
            self.assertTrue(gold <= positive <= live)
            self.assertEqual(len(positive), 4)
            top = sorted(live - positive, key=lambda j: (-float(cos[i, j]), j))[:4]
            swapped = []
            for values, level in zip(preds[1:], ranks[i, 1:]):
                negative = set(values.tolist())
                if int(level) == -1:
                    self.assertEqual(positive, negative)
                    continue
                self.assertEqual(int(level), 1)
                self.assertEqual(len(negative), 4)
                self.assertEqual(len(positive - negative), 1)
                self.assertEqual(len(negative & gold), len(gold) - 1)
                self.assertTrue(negative - positive <= set(top))
                swapped.extend(positive - negative)
            self.assertEqual(sorted(swapped), sorted(gold))
        with self.assertRaises(ValueError):
            joint._validate_train([(None, self.inputs, y + (~mask).float())])

    @torch.inference_mode()
    def test_scoring_and_exhaustive_selection(self):
        for mode in joint.MODES:
            backbone, _ = joint._backbone(mode, 16, self.weights, "cpu")
            x = self.inputs
            model = joint.SetScorer(16, mode).eval()
            original = h6_setce.SetScorer(16).eval()
            original.load_state_dict(model.state_dict())
            raw = original(*x[:4])
            delta = (backbone(*x)["logits"] if backbone is not None
                     else torch.zeros_like(raw[0]))
            inputs = joint._inputs(x, backbone)
            rankings, single = h6_setce.search(model, *inputs)
            cache = model(*inputs)
            torch.testing.assert_close(cache[-1], raw[0])
            torch.testing.assert_close(single[x[3]], (raw[0]+delta)[x[3]])
            for i, live in enumerate(x[3]):
                n = int(live.sum())
                sets = torch.tensor(list(itertools.combinations(range(n), 4)))[None]
                utility = original.score(tuple(t[i:i+1] for t in raw), sets)
                expected = .5 * (utility + delta[i, sets].mean(2))
                actual = model.score(tuple(t[i:i+1] for t in cache), sets)
                torch.testing.assert_close(expected, actual)
                best = sets[0, int(expected.argmax())].tolist()
                order = sorted(range(n), key=lambda j: (j not in best, -float(single[i, j])))
                self.assertEqual(rankings[i].argsort(descending=True)[:n].tolist(), order)

    def test_no_leakage_and_frozen_backbone(self):
        backbone, _ = joint._backbone("tanjoint", 16, self.weights, "cpu")
        before = {k: v.clone() for k, v in backbone.state_dict().items()}
        fitted = []
        for mode in joint.MODES:
            b = backbone if mode == "tanjoint" else None
            model, losses = joint.train_one(self.train, 16, mode, 42, "cpu", b)
            fitted.append(losses)
            # Validation labels and references must never be consulted.
            inputs_only = [(ids, x) for ids, x, *_ in self.val]
            results = joint.evaluate(model, inputs_only, [dict(p=r["p"]) for r in self.rows], b)
            self.assertTrue(np.isfinite(results["scores"]).all())
        self.assertEqual(fitted[0][0], fitted[1][0])
        self.assertNotEqual(fitted[0][1:], fitted[1][1:])
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in backbone.parameters()))
        for k, v in backbone.state_dict().items():
            torch.testing.assert_close(before[k], v, rtol=0., atol=0.)
        with self.assertRaises(ValueError):
            joint._backbone("tanjoint", 16, None, "cpu")

    def test_fit_archive_and_replay(self):
        with tempfile.TemporaryDirectory() as work:
            for mode in joint.MODES:
                args = work, "musique", mode, 42, self.train, self.val, self.rows, "cpu"
                stats = joint.fit(*args, tan_path=self.weights)
                base = Path(work) / "musique" / "fits" / f"{mode}-42"
                self.assertEqual(json.loads(base.with_suffix(".json").read_bytes()), stats)
                self.assertEqual(len(stats["losses"]), 6)
                self.assertEqual(stats["train_queries"], 3)
                self.assertEqual(stats["benchmark"]["includes_tan1"], mode == "tanjoint")
                self.assertEqual(stats["valid_sets"], sum(math.comb(n, 4) for n in (11, 7, 8)))
                self.assertEqual(bool(stats["frozen_ranker_parameters"]), mode == "tanjoint")
                if mode == "tanjoint":
                    self.assertEqual(stats["tan1_sha256"], hashlib.sha256(self.weights).hexdigest())
                for suffix, tag in ((".npz", "predictions"), (".safetensors", "weights")):
                    digest = hashlib.sha256(base.with_suffix(suffix).read_bytes()).hexdigest()
                    self.assertEqual(stats[tag + "_sha256"], digest)
                weights = base.with_suffix(".safetensors").read_bytes()
                replay = joint.replay(mode, weights, self.val, self.rows, self.weights)
                with np.load(base.with_suffix(".npz"), allow_pickle=False) as stored:
                    for k in replay:
                        np.testing.assert_array_equal(replay[k], stored[k])
                with self.assertRaises(FileExistsError):
                    joint.fit(*args, tan_path=self.weights)


if __name__ == "__main__":
    unittest.main()
