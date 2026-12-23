"""Small CPU-only fixtures for the V2 archive verifier."""
from io import BytesIO
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import save

import verify_v2 as v


class VerifierTests(unittest.TestCase):
    def test_grid_and_ablation(self):
        meta = dict(encoder=v.contextual.ENCODER, encoder_revision=v.contextual.REVISION,
                    token_limit=256, training_questions=2098, qasper_revision=v.data.REVISION,
                    fit_seeds=list(v.SEEDS), source={n: "fixture" for n in v.SOURCES},
                    optimizer="AdamW", batch_size=32, learning_rate=.002, auxiliary_weight=.25,
                    weight_decay=.01, clip=1., fits=[])
        for arm, seed in product(v.ARMS, v.SEEDS):
            meta["fits"].append(dict(mode=arm, seed=seed, parameters=27649, epochs=6,
                                     losses=[1.]*6, seconds=1.,
                                     diversity_weight=0. if arm in ("no_diversity", "v1") else .15,
                                     set_weight=0. if arm in ("no_set", "v1") else .15))
        def checksum(p):
            if p.name in v.SOURCES:
                return "fixture"
            if p.suffix == ".parquet":
                return v.data.MANIFEST[p.stem.split("-")[1]][1]
            return v.contextual.WEIGHTS[p.name]

        def check():
            return v.check_manifest(meta, Path("."), Path("."))

        with patch.object(v, "digest", side_effect=checksum):
            self.assertEqual(len(check()), 4)
            meta["fits"][0]["set_weight"] = 0
            with self.assertRaisesRegex(ValueError, "ablation"):
                check()
            meta["fits"][0]["set_weight"] = .15
            meta["source"]["app.py"] = "corrupt"
            with self.assertRaisesRegex(ValueError, "source digest"):
                check()
            meta["source"]["app.py"] = "fixture"
            meta["fits"].pop()
            with self.assertRaisesRegex(ValueError, "10 arms"):
                check()

    def test_checkpoint(self):
        model = v.BridgeRanker(384, "tan")
        weights = model.state_dict()
        in_memory = BytesIO()
        with ZipFile(in_memory, "w") as z:
            z.writestr("artifacts/tan-42.safetensors", save(weights))
            weights["read.bias"] = torch.tensor([float("nan")])
            z.writestr("artifacts/tan-73.safetensors", save(weights))
        with ZipFile(in_memory) as z:
            self.assertEqual(len(v.load_checkpoint(z, "tan", 42, model)), 64)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                v.load_checkpoint(z, "tan", 73, model)

    def test_concentration_and_legal_denominator(self):
        g = np.array([[1, 2, 3], [0, 2, 4], [1, 3, 0], [2, 4, 0], [3, 2, 0]])
        row = v.concentration(g, [4, 1, 0])
        np.testing.assert_allclose(row, [.6, 3, 1., 0., 1., 1., .2])
        g[1, 2] = 0
        with self.assertRaisesRegex(ValueError, "illegal"):
            v.concentration(g, [4, 1, 0])

    def test_paired_changes(self):
        fields = ("f1", "edge", "ndcg", "recall", "complete")
        controls = ("v1", "self", "mix")
        data = {}
        for arm, seed in product((*controls, "tan"), v.SEEDS):
            gain = int(arm == "tan" and seed != 211)
            data[arm, seed] = [{f: gain for f in fields}, {f: 0 for f in fields}]
        comp = {"contrasts": {m: {f: dict(points=40., low=0., high=50.) for f in fields}
                              for m in controls}}
        out = v.paired_changes(data, comp)["self"]["complete"]
        self.assertEqual(out["pooled"]["gained"], 4)
        self.assertEqual(out["pooled"]["tied"], 6)
        self.assertEqual(out["by_seed"]["211"]["gained"], 0)
        self.assertEqual(out["first_three_seeds"]["points"], 50.)


if __name__ == "__main__":
    unittest.main()
