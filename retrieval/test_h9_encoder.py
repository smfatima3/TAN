"""Offline checks for the H9 encoders, packing and restarts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors

import h9_encoder as enc


def tokenizer():
    vocab = {"[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "q": 5, "a": 4, "b": 6}
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.BertProcessing(("[SEP]", 102), ("[CLS]", 101))
    tok.enable_truncation(max_length=enc.WIDTH)
    return tok


class TestEncoder(unittest.TestCase):
    def test_inputs_and_segments(self):
        texts = ["q", "a", "b"]
        groups = {"train": [{"qi": 0, "pi": [1, 2]}], "holdout": [{"qi": 0, "pi": [2]}]}
        self.assertEqual(enc._inputs(texts, groups, "bge"), [enc.PREFIX+"q", "a", "b"])
        items = enc._inputs(texts, groups, "ce")
        self.assertEqual(items, [("q", "a"), ("q", "b"), ("q", "b")])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stats = enc._pack(folder, tokenizer(), items+[("q", "a "*300)])
            self.assertEqual(stats["truncated"], 1)
            packed = np.load(folder/"tokens-0.npy")
            self.assertEqual(packed[0, :6].tolist(), [101, 5, 102, 32772, 32870, -1])
            self.assertEqual(packed.shape, (4, 256))
        groups["train"][0]["pi"] = [0]
        with self.assertRaises(ValueError):
            enc._inputs(texts, groups, "bge")

    def test_resume_and_order(self):
        with TemporaryDirectory() as tmp, patch.object(enc, "BLOCK", 2):
            root = Path(tmp)
            for kind in enc.MODELS:
                folder = root/("enc-"+kind)
                folder.mkdir()
                np.save(folder/"order.npy", np.array([2, 0, 1]))
            for split, length in zip(enc.SPLITS, (2, 1)):
                np.save(root/("enc-lengths-"+split+".npy"), np.array([length]))
            self.assertFalse(enc.encode(root, "cpu", 0))
            self.assertEqual(enc.remaining(root), 4)
            for kind in enc.MODELS:
                for i, (_, path) in enumerate(enc._paths(root, kind)):
                    arr = np.zeros((2-i, 384+int(kind == "ce")), np.float32)
                    arr[:, 0] = [5, 4] if i == 0 else [6]
                    arr[:, -1] = arr[:, 0]*.125
                    enc._save(path, arr)
            self.assertEqual(enc.remaining(root), 0)
            self.assertTrue(enc.encode(root, "cpu", 0))
            self.assertEqual(np.load(root/"bge.npy")[:, 0].tolist(), [4, 6, 5])
            self.assertEqual(np.load(root/"ce_train.npy")[0].tolist(), [4, 6]+[0]*8)
            self.assertEqual(np.load(root/"ce.npy")[0].tolist(), [5]+[0]*9)
            self.assertEqual(np.load(root/"hidden_train.npy")[0, 1, -1], .75)
            self.assertEqual(np.load(root/"hidden_holdout.npy")[0, 0, -1], .625)

    def test_transformers_parity(self):
        try:
            from transformers import BertModel, BertForSequenceClassification, BertConfig
        except ImportError:
            self.skipTest("Optional offline reference requires Transformers")
        torch.manual_seed(1)
        ids = torch.tensor([[101, 5, 102, 4, 102, 0], [101, 4, 102, 6, 5, 102]])
        with torch.inference_mode(), TemporaryDirectory() as tmp:
            for kind in ("bge", "ce"):
                config = BertConfig(hidden_size=384, num_attention_heads=12, vocab_size=128,
                                    intermediate_size=128, num_hidden_layers=12 if kind == "bge" else 6,
                                    max_position_embeddings=32, num_labels=1)
                cls = BertModel if kind == "bge" else BertForSequenceClassification
                model = cls(config).eval()
                path = Path(tmp)/(kind+".safetensors")
                save_file(model.state_dict(), str(path))
                segments = torch.zeros_like(ids)
                if kind == "ce":
                    segments[:, 3:] = 1
                mask = ids.ne(0)
                packed = (ids+(segments << 15)).masked_fill(~mask, -1).int()
                result = enc.FrozenBert(path, kind).eval()(packed)
                inputs = dict(input_ids=ids, attention_mask=mask, token_type_ids=segments)
                if kind == "bge":
                    expected = torch.nn.functional.normalize(model(**inputs).last_hidden_state[:, 0], dim=-1)
                else:
                    expected = torch.cat((model(**inputs).logits, model.bert(**inputs).pooler_output), 1)
                torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
                del model


if __name__ == "__main__":
    unittest.main()
