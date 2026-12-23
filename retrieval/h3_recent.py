"""Inference only for the three pinned ModernBERT controls in retrieval26.

Use the files under MODELS[name]["files"] from models.json. The caller verifies
the hashes and prepares right-padded batches. Tokenization can be done on CPU
before allocating GPU time. No remote code or model training is involved.
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F


LIMIT = 256
PAIR_LIMIT = 512
_COMMON = ["config.json", "tokenizer.json", "model.safetensors"]
_EXTRA = ["2_Dense/model.safetensors", "3_LayerNorm/model.safetensors",
          "4_Dense/model.safetensors"]
FILES = {"granite_r2": _COMMON, "bekko": _COMMON, "ettin": _COMMON + _EXTRA}
_registry = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf8"))
MODELS = {
    name: {**_registry[name], "files": {k: _registry[name]["files"][k] for k in paths}}
    for name, paths in FILES.items()
}


def tokenize(name, root, items):
    """Return unpadded IDs and count of truncated items (pairs for Ettin)."""
    if name not in FILES:
        raise ValueError(name)
    tok = Tokenizer.from_file(str(Path(root) / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    maximum = PAIR_LIMIT if name == "ettin" else LIMIT
    ids, clipped = [], 0
    # Keep the tokenizers.Encoding objects bounded even with long paragraphs.
    for start in range(0, len(items), 512):
        batch = items[start:start + 512]
        if name == "ettin":
            if any(not isinstance(x, (tuple, list)) or len(x) != 2 for x in batch):
                raise ValueError("Ettin requires query-passage pairs")
        elif any(not isinstance(x, str) for x in batch):
            raise ValueError("Dense controls require strings")
        raw = [enc.ids for enc in tok.encode_batch(batch)]
        indices = [j for j, row in enumerate(raw) if len(row) > maximum]
        if indices:
            tok.enable_truncation(max_length=maximum, strategy="longest_first")
            short = tok.encode_batch([batch[j] for j in indices])
            tok.no_truncation()
            for j, enc in zip(indices, short):
                raw[j] = enc.ids
            clipped += len(indices)
        ids.extend(raw)
    return ids, clipped


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Native(torch.nn.Module):
    """Frozen ModernBERT embeddings (B,384) or Ettin relevance logits (B,)."""

    def __init__(self, name, root):
        super().__init__()
        if name not in FILES:
            raise ValueError(name)
        root = Path(root)
        cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
        if cfg["model_type"] != "modernbert" or cfg["hidden_size"] != 384:
            raise ValueError("Unexpected architecture")
        self.name = name
        self.pad_id = cfg["pad_token_id"]
        self.limit = PAIR_LIMIT if name == "ettin" else LIMIT
        self.heads = cfg["num_attention_heads"]
        self.dim = 384 // self.heads
        self.eps = cfg["norm_eps"]
        self.layers = cfg["num_hidden_layers"]
        self.radius = cfg["local_attention"] // 2
        self.stride = cfg["global_attn_every_n_layers"]
        self.act = {"gelu": F.gelu, "silu": F.silu}[cfg["hidden_activation"]]
        if "rope_parameters" in cfg:
            self.theta = tuple(cfg["rope_parameters"][k]["rope_theta"]
                               for k in ("full_attention", "sliding_attention"))
        else:
            self.theta = (cfg["global_rope_theta"], cfg["local_rope_theta"])
        for path in FILES[name]:
            if path.endswith(".safetensors"):
                prefix = str(Path(path).parent.name)
                for k, v in load_file(str(root / path), device="cpu").items():
                    key = (prefix + "." if prefix else "") + k
                    self.register_buffer(key.replace(".", "__"), v.float(), persistent=False)

    def _get(self, key):
        return getattr(self, key.replace(".", "__"))

    def _norm(self, x, key):
        return F.layer_norm(x, (384,), self._get(key + ".weight"), eps=self.eps)

    def _rope(self, x, pos, theta):
        freq = torch.arange(0, self.dim, 2, dtype=torch.float32, device=x.device)
        angle = torch.outer(pos.float(), 1.0 / (theta ** (freq / self.dim)))
        phase = torch.cat((angle, angle), dim=-1)
        return phase.cos().to(x.dtype), phase.sin().to(x.dtype)

    def forward(self, input_ids, attention_mask=None):
        b, n = input_ids.shape
        if n > self.limit:
            raise ValueError(f"Sequence exceeds {self.limit} tokens")
        live = input_ids.ne(self.pad_id) if attention_mask is None else attention_mask.bool()
        x = self._norm(F.embedding(input_ids, self._get("embeddings.tok_embeddings.weight")),
                       "embeddings.norm")
        pos = torch.arange(n, device=x.device)
        band = (pos[:, None] - pos[None, :]).abs() <= self.radius
        full = live[:, None, None, :]
        masks = (full, full & band)
        rotations = [self._rope(x, pos, theta) for theta in self.theta]
        for i in range(self.layers):
            layer = f"layers.{i}."
            local = int(i % self.stride != 0)
            h = self._norm(x, layer + "attn_norm") if i else x
            qkv = F.linear(h, self._get(layer + "attn.Wqkv.weight"))
            q, k, v = qkv.view(b, n, 3, self.heads, self.dim).transpose(1, 3).unbind(2)
            ctx = F.scaled_dot_product_attention(
                _rotate(q, *rotations[local]), _rotate(k, *rotations[local]), v,
                attn_mask=masks[local],
            )
            x = x + F.linear(ctx.transpose(1, 2).reshape(b, n, 384),
                             self._get(layer + "attn.Wo.weight"))
            h = self._norm(x, layer + "mlp_norm")
            a, gate = F.linear(h, self._get(layer + "mlp.Wi.weight")).chunk(2, -1)
            x = x + F.linear(self.act(a) * gate, self._get(layer + "mlp.Wo.weight"))
        h = self._norm(x, "final_norm")
        if self.name == "ettin":
            z = F.gelu(F.linear(h[:, 0], self._get("2_Dense.linear.weight")))
            z = F.layer_norm(z, (384,), self._get("3_LayerNorm.norm.weight"),
                             self._get("3_LayerNorm.norm.bias"))
            return F.linear(z, self._get("4_Dense.linear.weight"),
                            self._get("4_Dense.linear.bias")).squeeze(-1).float()
        if self.name == "bekko":
            mask = live.unsqueeze(-1)
            vec = (h.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        else:
            vec = h[:, 0].float()
        return F.normalize(vec, dim=1)
