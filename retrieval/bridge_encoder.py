"""Frozen all-MiniLM-L6-v2 forward pass with the published BertModel weights.

Pre-tokenize using the matching tokenizer.json, including CLS and SEP, and
right pad with 0. Mean pooling includes the special tokens. No remote code.
"""
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


class MiniLM(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        weights = load_file(str(path), device="cpu")
        for key,value in weights.items():
            self.register_buffer(key.replace(".", "__"), value, persistent=False)

    def get(self, key):
        return getattr(self, key.replace(".", "__"))

    def linear(self, x, key):
        return F.linear(x, self.get(key+".weight"), self.get(key+".bias"))

    def norm(self, x, key):
        return F.layer_norm(x, (384,), self.get(key+".weight"), self.get(key+".bias"), 1e-12)

    def forward(self, ids):
        b, n = ids.shape
        live = ids.ne(0)
        x = F.embedding(ids, self.get("embeddings.word_embeddings.weight"))
        x = x + self.get("embeddings.token_type_embeddings.weight")[0]
        x = self.norm(x + self.get("embeddings.position_embeddings.weight")[:n],
                      "embeddings.LayerNorm")
        for i in range(6):
            base = f"encoder.layer.{i}."
            q, k, v = [self.linear(x, base+"attention.self."+name).reshape(
                b, n, 12, 32).transpose(1, 2) for name in ("query", "key", "value")]
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=live[:, None, None, :])
            ctx = self.linear(ctx.transpose(1, 2).reshape(b, n, 384), base+"attention.output.dense")
            x = self.norm(x+ctx, base+"attention.output.LayerNorm")
            ff = F.gelu(self.linear(x, base+"intermediate.dense"))
            x = self.norm(x+self.linear(ff, base+"output.dense"), base+"output.LayerNorm")
        vec = (x*live[...,None]).sum(1)/live.sum(1,keepdim=True)
        return F.normalize(vec.float(),dim=-1)
