"""Offline parity checks against local ModernBERT with the three pinned checkpoints.

Set H3_MODEL_CACHE to the retrieval26 models26 directory to enable the reference
tests. They require Transformers locally only. No model code is downloaded.
"""
import hashlib
import json
import os
from pathlib import Path
import unittest

from safetensors.torch import load_file
import torch

import h3_recent as native


class Contracts(unittest.TestCase):
    def test_files(self):
        self.assertEqual(set(native.MODELS), {"ettin", "bekko", "granite_r2"})
        for name, spec in native.MODELS.items():
            self.assertEqual(list(spec["files"]), native.FILES[name])
            self.assertEqual(len(spec["files"]), 6 if name == "ettin" else 3)
            for sha in spec["files"].values():
                self.assertRegex(sha, "^[a-f0-9]{64}$")

    def test_rotation(self):
        x = torch.tensor([1., 2., 3., 4.])
        r = native._rotate(x, torch.zeros_like(x), torch.ones_like(x))
        torch.testing.assert_close(r, torch.tensor([-3., -4., 1., 2.]))


def _ettin_head(hidden, root):
    # Independent construction from the original Sentence Transformers modules.
    layers = []
    for idx, incoming, outgoing, bias in ((2, 384, 384, False), (4, 384, 1, True)):
        dense = torch.nn.Linear(incoming, outgoing, bias=bias)
        state = load_file(str(root / f"{idx}_Dense" / "model.safetensors"))
        dense.load_state_dict({k.split(".")[1]: v for k, v in state.items()})
        layers.append(dense)
        if idx == 2:
            layers.append(torch.nn.GELU())
            norm = torch.nn.LayerNorm(384)
            state = load_file(str(root / "3_LayerNorm" / "model.safetensors"))
            norm.load_state_dict({k.split(".")[1]: v for k, v in state.items()})
            layers.append(norm)
    return torch.nn.Sequential(*layers).eval()(hidden[:, 0]).flatten()


@unittest.skipUnless(os.environ.get("H3_MODEL_CACHE"), "Requires local pinned models")
class Reference(unittest.TestCase):
    @torch.inference_mode()
    def compare(self, name):
        from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel

        spec = native.MODELS[name]
        root = Path(os.environ["H3_MODEL_CACHE"]) / spec["repo"].split("/")[-1]
        for filename, expected in spec["files"].items():
            with (root / filename).open("rb") as src:
                self.assertEqual(hashlib.file_digest(src, "sha256").hexdigest(), expected)
        qt = ["When?", "Who published the samples?", "What does the analysis show?"]
        passage = ["In 2024.", "A team from Utrecht. " * 22,
                   "The analysis shows that retrieval improves after tuning. " * 90]
        pairs = name == "ettin"
        items = list(zip(qt, passage)) if pairs else passage
        try:
            tok = AutoTokenizer.from_pretrained(str(root), trust_remote_code=False,
                                                local_files_only=True)
        except ValueError as e:
            if "TokenizersBackend" not in str(e):
                raise
            from transformers import PreTrainedTokenizerFast
            tok = PreTrainedTokenizerFast.from_pretrained(str(root), local_files_only=True)
        limit = native.PAIR_LIMIT if pairs else native.LIMIT
        inputs = tok(qt if pairs else passage, passage if pairs else None,
                     max_length=limit, truncation=True, padding=True, return_tensors="pt")
        ids, clipped = native.tokenize(name, root, items)
        self.assertEqual(clipped, 1)
        mask = inputs["attention_mask"]
        self.assertEqual(ids, [x[m.bool()].tolist() for x, m in zip(inputs["input_ids"], mask)])
        model = native.Native(name, root).eval()
        self.assertEqual(model.pad_id, tok.pad_token_id)
        y = model(inputs["input_ids"], mask)
        solo = model(torch.tensor(ids[0]).view(1, -1))
        torch.testing.assert_close(y[0], solo[0], atol=4e-5, rtol=1e-5)
        cfg = ModernBertConfig.from_pretrained(str(root), local_files_only=True)
        original = json.loads((root / "config.json").read_text())
        # Transformers v4 predates the v5 nested rope_parameters used by Ettin.
        if "rope_parameters" in original and hasattr(cfg, "local_rope_theta"):
            cfg.local_rope_theta = original["rope_parameters"]["sliding_attention"]["rope_theta"]
            cfg.global_rope_theta = original["rope_parameters"]["full_attention"]["rope_theta"]
        cfg.reference_compile = False
        cfg._attn_implementation = "sdpa"
        ref = ModernBertModel(cfg).eval()
        ref.load_state_dict(load_file(str(root / "model.safetensors")), strict=True)
        h = ref(input_ids=inputs["input_ids"], attention_mask=mask).last_hidden_state
        if pairs:
            target = _ettin_head(h, root)
        else:
            if name == "bekko":
                z = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            else:
                z = h[:, 0]
            target = torch.nn.functional.normalize(z, dim=1)
        print(name, "lengths", [len(row) for row in ids],
              "max abs error", (target - y).abs().max().item(), flush=True)
        torch.testing.assert_close(y, target, atol=2e-5, rtol=1e-5)

    def test_ettin(self):
        self.compare("ettin")

    def test_bekko(self):
        self.compare("bekko")

    def test_granite(self):
        self.compare("granite_r2")


if __name__ == "__main__":
    unittest.main()
