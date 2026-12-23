"""Frozen BGE-M3 dense encoder and Contriever with native PyTorch attention.

Inputs are unprompted, right-padded, single sequences. The study caps lengths
at 512 tokens, below the 8192 supported by BGE-M3. The latter uses normalized
CLS pooling. Contriever returns the unnormalized masked mean.
"""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer
import torch
from torch.nn import functional as F


REPO = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
FILES = {
    "config.json": "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa",
    "tokenizer.json": "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
    "pytorch_model.bin": "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
}
CONTRIEVER_REPO = "facebook/contriever"
CONTRIEVER_REVISION = "2bd46a25019aeea091fd42d1f0fd4801675cf699"
CONTRIEVER_FILES = {
    "config.json": "56dc991b1bc2b4c52208e2c4c88e46b9e4a31a4bbaa335f2319e3dcdb8ed33be",
    "tokenizer.json": "5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b",
    "pytorch_model.bin": "d0b6e2516913f812360475154323f50e2b1e1da0ce6a435175e08f218784c6fb",
}
LIMIT = 512


def tokenize(root, items):
    """Encode strings from a preverified tokenizer.json, preserving order."""
    tok = Tokenizer.from_file(str(Path(root) / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=LIMIT)
    return [row.ids for i in range(0, len(items), 512)
            for row in tok.encode_batch(items[i:i+512])]


class _Encoder(torch.nn.Module):
    """Shared BERT/XLM-R encoder. The pooling strategy follows model_type."""

    def __init__(self, cfg, state):
        super().__init__()
        self.pad_id = cfg["pad_token_id"]
        self.contriever = cfg["model_type"] == "bert"
        self.width = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.layers = cfg["num_hidden_layers"]
        self.eps = cfg["layer_norm_eps"]
        # Some archives include a base-model prefix. Require an unambiguous
        # namespace and never load a pooler or a language-model head.
        suffix = "embeddings.word_embeddings.weight"
        prefix, = [k[:-len(suffix)] for k in state if k.endswith(suffix)]

        def keep(key, tensor):
            self.register_buffer(key.replace(".", "__"), tensor, persistent=False)

        for emb in ("word", "position", "token_type"):
            keep(emb, state[prefix + "embeddings." + emb + "_embeddings.weight"])
        for field in ("weight", "bias"):
            norm = "embeddings.LayerNorm." + field
            keep(norm, state[prefix + norm])
            for i in range(self.layers):
                layer = f"encoder.layer.{i}."
                att = prefix + layer + "attention.self."
                keep(layer + "qkv." + field, torch.cat([
                    state[att + part + "." + field] for part in ("query", "key", "value")]))
                for part in ("attention.output.dense", "attention.output.LayerNorm",
                             "intermediate.dense", "output.dense", "output.LayerNorm"):
                    key = layer + part + "." + field
                    keep(key, state[prefix + key])

    def _get(self, key):
        return getattr(self, key.replace(".", "__"))

    def _norm(self, x, key):
        return F.layer_norm(x, (self.width,), self._get(key + ".weight"),
                            self._get(key + ".bias"), self.eps)

    def _linear(self, x, key):
        return F.linear(x, self._get(key + ".weight"), self._get(key + ".bias"))

    def forward(self, x, live=None):
        b, length = x.shape
        if length > LIMIT:
            raise ValueError("Input exceeds the study's 512-token limit")
        live = x.ne(self.pad_id) if live is None else live.bool()
        if self.contriever:
            pos = torch.arange(length, device=x.device)
        else:
            # XLM-R position IDs count non-padding tokens from pad_id + 1.
            valid = x.ne(self.pad_id)
            pos = valid.long().cumsum(1) * valid + self.pad_id
        h = F.embedding(x, self.word) + self.token_type[0] + F.embedding(pos, self.position)
        h = self._norm(h, "embeddings.LayerNorm")
        mask = live[:, None, None, :]
        for i in range(self.layers):
            layer = f"encoder.layer.{i}."
            qkv = self._linear(h, layer + "qkv")
            q, k, v = qkv.view(b, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            ctx = ctx.transpose(1, 2).reshape(b, length, self.width)
            h = self._norm(h + self._linear(ctx, layer + "attention.output.dense"),
                           layer + "attention.output.LayerNorm")
            ff = F.gelu(self._linear(h, layer + "intermediate.dense"))
            h = self._norm(h + self._linear(ff, layer + "output.dense"),
                           layer + "output.LayerNorm")
        if self.contriever:
            return (h.float() * live[..., None]).sum(1) / live.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(h[:, 0].float(), dim=-1)


class Native(_Encoder):
    def __init__(self, root, contriever=False):
        root = Path(root)
        pins = CONTRIEVER_FILES if contriever else FILES
        config = (root / "config.json").read_bytes()
        if hashlib.sha256(config).hexdigest() != pins["config.json"]:
            raise ValueError("Unexpected config digest")
        cfg = json.loads(config)
        shape = tuple(cfg[k] for k in ("model_type", "hidden_size", "num_hidden_layers",
                                      "num_attention_heads", "intermediate_size", "hidden_act"))
        expected = (("bert", 768, 12, 12, 3072, "gelu") if contriever else
                    ("xlm-roberta", 1024, 24, 16, 4096, "gelu"))
        if shape != expected or cfg.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("Unexpected encoder configuration")
        with (root / "pytorch_model.bin").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != pins["pytorch_model.bin"]:
                raise ValueError("Unexpected model digest")
            f.seek(0)
            state = torch.load(f, map_location="cpu", weights_only=True)
        super().__init__(cfg, state)
