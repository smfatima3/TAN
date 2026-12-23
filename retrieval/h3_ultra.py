"""Frozen dmis-lab/UltraBERT-Embed-150M for the matched retrieval controls.

The caller verifies config.json, model.safetensors and tokenizer.json against
models.json. Pass PROMPT + question for queries, plain text for passages.
"""
import json
from pathlib import Path

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F


PROMPT = "Instruct: Given a question, retrieve passages that answer the question\nQuery: "
LIMIT = 256


def tokenize(name, root, items):
    """Keep the tokenizer's initial token and match right truncation at 256."""
    if name != "ultrabert":
        raise ValueError(name)
    tok = Tokenizer.from_file(str(Path(root) / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    ids, clipped = [], 0
    for start in range(0, len(items), 1024):
        for encoded in tok.encode_batch(items[start:start+1024]):
            clipped += len(encoded) > LIMIT
            ids.append(encoded.ids[:LIMIT])
    return ids, clipped


def _rms(x, scale, eps):
    h = x.float()
    return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * scale


def _rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x*cos + torch.cat((-b, a), dim=-1)*sin


class _Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, m = config["hidden_size"], config["intermediate_size"]
        self.heads = config["num_attention_heads"]
        self.dim = config["head_dim"]
        self.eps = config["rms_norm_eps"]
        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(torch.empty(d))
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.weight = nn.Parameter(torch.empty(d))
        self.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self.self_attn, name, nn.Linear(d, d, bias=False))
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, m, bias=False)
        self.mlp.up_proj = nn.Linear(d, m, bias=False)
        self.mlp.down_proj = nn.Linear(m, d, bias=False)

    def forward(self, x, mask, cos, sin):
        b, n, _ = x.shape
        h = _rms(x, self.input_layernorm.weight, self.eps)
        att = self.self_attn
        q, k, v = (linear(h).view(b, n, self.heads, self.dim).transpose(1, 2)
                   for linear in (att.q_proj, att.k_proj, att.v_proj))
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + att.o_proj(context.transpose(1, 2).reshape(b, n, -1))
        h = _rms(x, self.post_attention_layernorm.weight, self.eps)
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(h))*self.mlp.up_proj(h))


class Native(nn.Module):
    """Bidirectional encoder, alternating local and full attention, normalized CLS."""
    limit = LIMIT

    def __init__(self, name, root):
        super().__init__()
        if name != "ultrabert":
            raise ValueError(name)
        root = Path(root)
        cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
        self.windows = cfg["attention_windows"]
        self.bases = cfg["rope_theta"]
        self.pad_id = int(cfg["pad_token_id"])
        self.eps = cfg["rms_norm_eps"]
        d, depth, head = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["head_dim"]
        if (cfg["model_type"] != "ultrabert" or cfg["hidden_act"] != "silu"
                or cfg["num_attention_heads"] != cfg["num_key_value_heads"]
                or d != head*cfg["num_attention_heads"] or head % 2
                or depth != len(self.windows) or depth != len(self.bases)
                or self.pad_id != cfg["bos_token_id"]):
            raise ValueError("Unexpected UltraBERT configuration")
        # Allocate only the checkpoint tensors, with no random initialization.
        with torch.device("meta"):
            self.embed_tokens = nn.Embedding(cfg["vocab_size"], d)
            self.layers = nn.ModuleList(_Layer(cfg) for _ in range(depth))
            self.norm = nn.Module()
            self.norm.weight = nn.Parameter(torch.empty(d))
        self.load_state_dict(load_file(str(root / "model.safetensors")), strict=True, assign=True)
        pos = torch.arange(self.limit, dtype=torch.float32)
        for i, theta in enumerate(dict.fromkeys(self.bases)):
            freq = 1. / (theta ** (torch.arange(0, head, 2).float() / head))
            phase = torch.outer(pos, freq).repeat(1, 2)
            self.register_buffer(f"cos_{i}", phase.cos(), persistent=False)
            self.register_buffer(f"sin_{i}", phase.sin(), persistent=False)
        self.register_buffer("distance", (pos[:, None]-pos).abs(), persistent=False)
        self.requires_grad_(False).eval()

    @torch.inference_mode()
    def forward(self, input_ids):
        n = input_ids.size(1)
        if not 1 <= n <= self.limit:
            raise ValueError("Expected one to 256 tokens")
        # The same ID marks BOS and padding. Mask only trailing padding.
        pos = torch.arange(n, device=input_ids.device)
        last = (pos * (input_ids != self.pad_id)).amax(1, keepdim=True)
        valid = (pos <= last)[:, None, None, :]
        masks = {w: valid if w is None or w >= n-1 else
                 (valid & (self.distance[:n, :n] <= w)) for w in set(self.windows)}
        rope = {t: (getattr(self, f"cos_{i}")[:n], getattr(self, f"sin_{i}")[:n])
                for i, t in enumerate(dict.fromkeys(self.bases))}
        x = self.embed_tokens(input_ids)
        for layer, window, theta in zip(self.layers, self.windows, self.bases):
            x = layer(x, masks[window], *rope[theta])
        pooled = _rms(x[:, 0], self.norm.weight, self.eps)
        return F.normalize(pooled.float(), dim=1)
