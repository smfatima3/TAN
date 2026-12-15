"""Measure the dense attention branch of a saved TAN validation run.

    python -m tan.diagnostics runs/knn-42 --cache .cache --samples 64 --device cpu

Run once per variant with the same sample count. Compare validation SHA256,
row indices and input SHA256 before comparing outputs. Each layer/head reports
means over valid queries, calculated before averaging over tokens or examples.
The weights describe full self-attention before the feature gate. They do not
measure kNN edges, gate strength or causal importance. Requesting weights can
change the attention kernel and is unsuitable for timing benchmarks.
"""
import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import random

import torch

from .data import load
from .metrics import N_LABELS
from .model import TANClassifier
from .train import loader


def _head_sums(weights, valid):
    """Sum per-query statistics for [batch, heads, queries, keys] weights."""
    if weights is None or weights.ndim != 4 or weights.shape[2:] != (valid.size(1),) * 2:
        raise ValueError("Expected per-head self-attention weights")
    # Exclude both padded keys and queries, including the dummy key used for
    # all-padding inputs. Token distances count only valid positions.
    pairs = valid[:, None, :, None] & valid[:, None, None, :]
    p = weights.float().masked_fill(~pairs, 0)
    entropy = -torch.special.xlogy(p, p).sum(-1)
    # Singletons have zero entropy. Assign zero normalized entropy as well.
    scale = valid.sum(1).clamp_min(2).float().log()[:, None, None]
    pos = valid.long().cumsum(1)
    gaps = (pos[:, :, None] - pos[:, None, :]).abs()
    distance = (p * gaps[:, None]).sum(-1)
    return torch.stack((entropy, entropy / scale, distance), dim=-1).sum((0, 2), dtype=torch.float64)


def _request_weights(module, args, kwargs):
    kwargs.update(need_weights=True, average_attn_weights=False)
    return args, kwargs


@torch.inference_mode()
def measure(model, batches, device):
    """Inspect an eval-mode classifier without retaining full attention maps."""
    if model.training:
        raise ValueError("Call model.eval() before attention diagnostics")
    sums = torch.zeros(len(model.layers), model.layers[0].attention.num_heads, 3,
                       dtype=torch.float64, device=device)
    digest = hashlib.sha256()
    queries = 0

    def collect(index, module, args, output):
        context, weights = output
        sums[index] += _head_sums(weights, mask)
        return context, None

    with ExitStack() as hooks:
        for index, layer in enumerate(model.layers):
            attention = layer.attention
            hooks.enter_context(attention.register_forward_pre_hook(_request_weights, with_kwargs=True))
            hooks.enter_context(attention.register_forward_hook(partial(collect, index)))
        for ids, mask, _ in batches:
            for row, valid in zip(ids, mask):
                digest.update(json.dumps(row[valid].tolist()).encode("ascii"))
            queries += int(mask.sum())
            mask = mask.to(device)
            model(ids.to(device), mask)

    if not queries:
        raise ValueError("No valid queries to summarize")
    if not torch.isfinite(sums).all():
        raise ValueError("Non-finite attention statistics")
    heads = []
    for i, layer in enumerate((sums / queries).tolist()):
        for j, (entropy, normalized, distance) in enumerate(layer):
            heads.append({"layer": i, "head": j, "entropy_nats": entropy,
                          "normalized_entropy": normalized, "mean_distance_tokens": distance})
    return {"input_sha256": digest.hexdigest(), "queries_per_head": queries, "heads": heads}


def diagnose(run_directory, cache, samples, device, data=None):
    report = json.loads((run_directory / "metrics.json").read_text(encoding="utf-8"))
    task = report["task"]
    file = run_directory / "best.pt"
    if "checkpoint_sha256" in report and hashlib.sha256(file.read_bytes()).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if (config != report["model"] or config["num_labels"] != N_LABELS[task]
            or checkpoint["epoch"] != report["validation"]["epoch"]
            or len(checkpoint["vocab"]) + 2 != config["vocab_size"]):
        raise ValueError("best.pt is inconsistent with the run metadata")
    model = TANClassifier(**config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    rows, source = data if data is not None else load(task, cache)
    if source != report["source"]:
        raise ValueError("Dataset manifest differs from the training run")
    validation = rows["validation"]
    if not 1 <= samples <= len(validation):
        raise ValueError(f"--samples must be between 1 and {len(validation)}")
    # This sampling seed is independent of the training seed and variant.
    indices = sorted(random.Random(123).sample(range(len(validation)), samples))
    length = config["max_length"]
    # Bound the attention map to roughly one million scalars where possible.
    # Even one sequence requires O(heads * length**2) space.
    batch_size = min(8, max(1, (1 << 20) // (config["heads"] * length**2)))
    batches = loader([validation[i] for i in indices], task, checkpoint["vocab"],
                     length, batch_size, shuffle=False, seed=123)
    return {
        "task": task, "variant": model.variant, "seed": report["seed"],
        "epoch": checkpoint["epoch"], "max_length": length,
        "split": "validation", "validation_sha256": source["sha256"]["validation"],
        "samples": samples, "row_indices": indices,
        "attention": "dense self-attention before gating",
        "aggregation": "mean over valid queries per layer and head, zero-based indices",
        "normalization": "entropy / log(valid keys), zero for singleton sequences",
        **measure(model, batches, device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_directory", type=Path, help="Directory containing metrics.json and best.pt")
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = diagnose(args.run_directory, args.cache, args.samples, args.device)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
