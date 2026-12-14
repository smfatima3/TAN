"""Dense Transformer classifiers with optional gated token neighborhoods.

Adapted from streamlined_topoformer.py, copyright (c) 2025 Anonymous_github.
The MIT notice is in ../legacy/submission/LICENSE.

Exact kNN and unrestricted attention both perform quadratic work in sequence
length. This reference model does not compute persistent homology or use LSH.
"""

import torch
from torch import Tensor, nn


def _neighbor_mean(projected: Tensor, valid: Tensor, k: int, variant: str) -> Tensor:
    """Pool up to k other valid tokens, falling back to self for singletons."""
    projected = projected.masked_fill(~valid[..., None], 0)
    if variant == "self":
        return projected

    batch, length, _ = projected.shape
    # Hard neighbor selection is discrete. Gather values outside this block so
    # gradients reach the projection through every selected neighbor.
    with torch.no_grad():
        if variant == "knn":
            points = projected.float()
            distances = torch.cdist(points, points)
        else:  # local
            positions = valid.long().cumsum(1)
            offsets = positions[:, None, :] - positions[:, :, None]
            # Rank by absolute distance, preferring left neighbors on ties.
            distances = (2 * offsets.abs() + (offsets > 0)).float()
        diagonal = torch.eye(length, device=valid.device, dtype=torch.bool)
        distances.masked_fill_(diagonal | ~valid[:, None, :], float("inf"))
        dist, indices = distances.topk(min(k, length), dim=-1, largest=False)
        selected = dist.isfinite()

    batch_ids = torch.arange(batch, device=projected.device)[:, None, None]
    neighbors = projected[batch_ids, indices]
    total = neighbors.masked_fill(~selected[..., None], 0).sum(dim=2)
    count = selected.sum(dim=-1, keepdim=True)
    pooled = torch.where(count > 0, total / count.clamp_min(1), projected)
    return pooled.masked_fill(~valid[..., None], 0)


class _EncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, k: int, dropout: float, variant: str):
        super().__init__()
        self.variant = variant
        self.k = k
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        if variant != "dense":
            self.project = nn.Linear(dim, dim // 2)
            self.encode = nn.Sequential(
                nn.Linear(dim // 2, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Dropout(dropout)
            )
            self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: Tensor, valid: Tensor, padding: Tensor) -> Tensor:
        context, _ = self.attention(x, x, x, key_padding_mask=padding, need_weights=False)
        if self.variant != "dense":
            pooled = _neighbor_mean(self.project(x), valid, self.k, self.variant)
            features = self.encode(pooled)
            gate = self.gate(torch.cat((context, features), dim=-1))
            context = gate * context + (1 - gate) * features
        x = self.norm1(x + self.dropout(context))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x.masked_fill(~valid[..., None], 0)


class TANClassifier(nn.Module):
    """Map token IDs and a 1-for-valid mask of shape [B, N] to [B, C] logits.

    All variants use full self-attention. The three gated variants differ only
    in how they pool projected values. "knn" uses nearest Euclidean neighbors,
    "local" uses nearest positions, and "self" uses each token's own value.
    "dense" removes the feature branch and its gate.
    """

    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        dim: int = 128,
        layers: int = 2,
        heads: int = 4,
        k: int = 8,
        max_length: int = 128,
        dropout: float = 0.1,
        variant: str = "knn",
    ):
        super().__init__()
        if variant not in {"knn", "dense", "self", "local"}:
            raise ValueError("variant must be knn, dense, self, or local")
        if dim < 2 or heads < 1 or dim % heads:
            raise ValueError("dim must be at least 2 and divisible by a positive head count")
        if min(vocab_size, num_labels, layers, k, max_length) < 1:
            raise ValueError("vocab_size, num_labels, layers, k and max_length must be positive")

        self.variant = variant
        self.max_length = max_length
        self.tokens = nn.Embedding(vocab_size, dim)
        self.positions = nn.Embedding(max_length, dim)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            _EncoderLayer(dim, heads, k, dropout, variant) for _ in range(layers)
        )
        self.classifier = nn.Linear(dim, num_labels)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape:
            raise ValueError("input_ids and attention_mask must both have shape [batch, length]")
        if not 1 <= input_ids.size(1) <= self.max_length:
            raise ValueError("sequence length must be between 1 and max_length")
        valid = attention_mask.bool()
        positions = (valid.long().cumsum(1) - 1).clamp_min(0)
        x = self.dropout(self.tokens(input_ids) + self.positions(positions))
        x = x.masked_fill(~valid[..., None], 0)
        # Keep one dummy key for empty rows so attention never softmaxes only
        # masked scores. Each layer zeroes padded outputs before pooling.
        padding = ~valid
        padding[:, 0] &= valid.any(dim=1)
        for layer in self.layers:
            x = layer(x, valid, padding)
        pooled = x.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        return self.classifier(pooled)
