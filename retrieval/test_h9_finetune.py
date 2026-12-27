"""CPU-only tests for all-layer updates, label isolation, inversion and resumption."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file, load_file
import torch

import h9_finetune as ft


class Tiny(torch.nn.Module):
    visits = []

    def __init__(self, path):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(.01))

    def forward(self, x):
        if self.training:
            self.visits.extend(x[:, 0].tolist())
        return x[:, 0].float()*self.w


class TestTune(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.root/"enc-ce"
        self.folder.mkdir()
        np.save(self.root/"enc-lengths-train.npy", np.array([5]*4))
        np.save(self.root/"enc-lengths-holdout.npy", np.array([4, 5]))
        np.savez(self.root/"train.npz", y=np.array([1, 0, 0, 1, 0]*4))
        self.order = np.random.default_rng(7).permutation(29)
        np.save(self.folder/"order.npy", self.order)
        self.enterContext(patch.object(ft.enc, "BLOCK", 7))
        self.enterContext(patch.object(ft, "BATCH", 2))
        for i in range(0, len(self.order), 7):
            ids = self.order[i:i+7]
            x = np.ones((len(ids), 8), np.int32)
            x[:, 0] = ids
            np.save(self.folder/f"tokens-{i}.npy", x)
        self.path = self.folder/"model.safetensors"
        self.path.write_bytes(b"fixture")
        self.enterContext(patch.dict(ft.enc.MODELS, ce=("test", "demo", ft._sha(self.path))))

    def test_resume_and_isolation(self):
        Tiny.visits = []
        with patch.object(ft, "Trainable", Tiny):
            # Each stage gets a fresh Python model, as on different allocations.
            self.assertFalse(ft.run(self.root, "cpu", 0.))
            with patch.object(ft.time, "monotonic", side_effect=[0., 0., 2., 2.]):
                self.assertFalse(ft.run(self.root, "cpu", 1.))
            self.assertTrue((self.root/"tuning.partial").exists())
            with patch.object(ft.time, "monotonic", side_effect=[0., 0., 0., 0., 0., 0., 2.]):
                self.assertFalse(ft.run(self.root, "cpu", 1.))
            self.assertTrue((self.root/"adapt-scoring.npy").exists())
            self.assertTrue(ft.run(self.root, "cpu", float("inf")))
            self.assertTrue(ft.run(self.root, "cpu", 0.))
            self.assertEqual(sorted(Tiny.visits), list(range(20)))
            result = np.load(self.root/"tuned.npy")
            w = load_file(str(self.root/"tuned.safetensors"))["w"].item()
            self.assertNotAlmostEqual(w, .01)
            np.testing.assert_allclose(result[0], np.array(list(range(20, 24))+[0]*6)*w)
            np.testing.assert_allclose(result[1], np.array(list(range(24, 29))+[0]*5)*w)
            info = json.loads((self.root/"tuned.json").read_bytes())
            self.assertEqual(info["steps"], 10)
            self.assertEqual(len(info["training_calls"]), 2)

    def test_corrupted_grid(self):
        np.save(self.folder/"order.npy", np.zeros(29, dtype=int))
        with self.assertRaises(ValueError):
            ft._grid(self.root)

    def test_all_layers_receive_gradients(self):
        torch.manual_seed(7)
        weights = {}

        def linear(key, out, inputs):
            weights[key+".weight"] = torch.randn(out, inputs)*.02
            weights[key+".bias"] = torch.zeros(out)

        def norm(key):
            weights[key+".weight"] = torch.ones(384)
            weights[key+".bias"] = torch.zeros(384)

        for key, n in (("word", 16), ("position", 8), ("token_type", 2)):
            weights[f"bert.embeddings.{key}_embeddings.weight"] = torch.randn(n, 384)*.02
        norm("bert.embeddings.LayerNorm")
        for i in range(6):
            base = f"bert.encoder.layer.{i}."
            for part in ("query", "key", "value"):
                linear(base+"attention.self."+part, 384, 384)
            linear(base+"attention.output.dense", 384, 384)
            norm(base+"attention.output.LayerNorm")
            linear(base+"intermediate.dense", 128, 384)
            linear(base+"output.dense", 384, 128)
            norm(base+"output.LayerNorm")
        linear("bert.pooler.dense", 384, 384)
        linear("classifier", 1, 384)
        save_file(weights, str(self.path))
        model = ft.Trainable(self.path)
        self.assertEqual(sum(x.numel() for x in model.parameters()), sum(x.numel() for x in weights.values()))
        x = torch.tensor([[1, 2, 32771, -1], [1, 4, 32773, 32774]], dtype=torch.int32)
        ref = ft.enc.FrozenBert(self.path, "ce")(x)[:, 0]
        pred = model(x)
        torch.testing.assert_close(pred, ref)
        pred.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        for i in range(6):
            grad = getattr(model, f"qkv_{i}_weight").grad
            self.assertTrue(all(g.abs().sum() > 0 for g in grad.chunk(3)))


if __name__ == "__main__":
    unittest.main()
