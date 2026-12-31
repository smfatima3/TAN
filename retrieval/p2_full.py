"""Full supervised updates to the pinned H10 encoders and TAN.

Uses H10 token IDs with pad=0, including the BGE prefix for BGE queries.
MiniLM returns a normalized masked mean, BGE a normalized CLS vector.
The pretrained, unused BERT pooler is excluded from the optimizer.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from bridge_encoder import MiniLM


class Encoder(MiniLM):
    def __init__(self, root, kind):
        folder = {"mini": "raw", "bge": "enc-bge"}[kind]
        super().__init__(Path(root)/folder/"model.safetensors")
        self.kind = kind
        self.depth = {"mini": 6, "bge": 12}[kind]
        self.prefix = "bert." if hasattr(self, "bert__embeddings__word_embeddings__weight") else ""
        # Convert exactly the weights participating in the sentence encoding
        # into parameters. Preserve pretrained values and concatenate Q/K/V
        # once to avoid three separate projections within each block.
        for i in range(self.depth):
            base = self.prefix+f"encoder.layer.{i}.attention.self."
            for param in ("weight", "bias"):
                parts = [self.get(base+k+"."+param) for k in ("query", "key", "value")]
                self.register_parameter(f"qkv_{i}_{param}", nn.Parameter(torch.cat(parts).float()))
        for name, value in list(self.named_buffers()):
            delattr(self, name)
            key = name.replace("__", ".").removeprefix(self.prefix)
            if (key.startswith(("embeddings.", "encoder.layer."))
                    and key.endswith((".weight", ".bias")) and ".attention.self." not in key):
                self.register_parameter(name, nn.Parameter(value.float()))

    def forward(self, ids):
        b, n = ids.shape
        live = ids.ne(0)
        # Give all-pad slots a harmless key even on attention backends that
        # return NaN for an entirely masked row. Drop the slot after pooling.
        present = live.any(1, keepdim=True)
        keys = live | (~present & (torch.arange(n, device=ids.device) == 0))
        emb = self.prefix+"embeddings."
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            x = F.embedding(ids, self.get(emb+"word_embeddings.weight"), padding_idx=0)
            x = x + self.get(emb+"token_type_embeddings.weight")[0]
            x = self.norm(x + self.get(emb+"position_embeddings.weight")[:n], emb+"LayerNorm")
            for i in range(self.depth):
                layer = self.prefix+f"encoder.layer.{i}."
                qkv = F.linear(x, getattr(self, f"qkv_{i}_weight"), getattr(self, f"qkv_{i}_bias"))
                q, k, v = qkv.view(b, n, 3, 12, 32).permute(2, 0, 3, 1, 4).unbind()
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=keys[:, None, None, :])
                ctx = self.linear(ctx.transpose(1, 2).reshape(b, n, 384), layer+"attention.output.dense")
                x = self.norm(x+ctx, layer+"attention.output.LayerNorm")
                ff = F.gelu(self.linear(x, layer+"intermediate.dense"))
                x = self.norm(x+self.linear(ff, layer+"output.dense"), layer+"output.LayerNorm")
        if self.kind == "mini":
            pooled = (x.float()*live[..., None]).sum(1)/live.sum(1, keepdim=True).clamp_min(1)
        else:
            pooled = x[:, 0].float()
        return F.normalize(pooled, dim=-1).masked_fill(~present, 0.)


def encode(net, inputs):
    """Refresh both vectors and all three vector-derived feature channels."""
    x, _, _, mask, topic, destinations, attributes, nodes, links, qt, pt = inputs
    b, n = mask.shape
    q = net(qt)
    p = net(pt.flatten(0, 1)).reshape(b, n, 384).masked_fill(~mask[..., None], 0.)
    sim = (p*q[:, None]).sum(-1)
    centered = (sim-sim.sum(1, keepdim=True)/mask.sum(1, keepdim=True).clamp_min(1))
    x = torch.cat((x[..., :10], sim[..., None], centered.masked_fill(~mask, 0.)[..., None]), -1)
    pp = p @ p.transpose(1, 2)
    edge = pp.gather(2, destinations.clamp(0, n-1))
    edge = edge.masked_fill((destinations < 0) | (destinations >= n), 0.)
    attributes = torch.cat((attributes[..., :11], edge[..., None]), -1)
    return x, q, p, mask, topic, destinations, attributes, nodes, links, qt, pt


def groups(net):
    """Disjoint trainable parameter lists including the fused projections."""
    result = {"embeddings": [], **{f"layer_{i}": [] for i in range(net.depth)}}
    for name, param in net.named_parameters():
        if name.startswith("qkv_"):
            key = "layer_"+name.split("_")[1]
        else:
            path = name.replace("__", ".").removeprefix(net.prefix)
            key = "embeddings" if path.startswith("embeddings.") else "layer_"+path.split(".")[2]
        result[key].append(param)
    return result
