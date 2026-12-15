"""Describe matched runs. Each input must be a real train.py run directory."""
import argparse
from itertools import product
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .metrics import score


def _sign_flip_p(deltas):
    """Two-sided paired test of the mean, including all ties and zero pairs."""
    n = len(deltas)
    if not 2 <= n <= 16:
        return None
    observed = abs(fsum(deltas))
    extreme = sum(
        abs(fsum(sign * d for sign, d in zip(signs, deltas))) >= observed
        for signs in product((-1, 1), repeat=n)
    )
    return extreme / (2 ** n)


def _holm(p_values):
    """Holm-adjust the family of non-reference contrasts in this comparison."""
    adjusted = {}
    floor = 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        floor = max(floor, (len(p_values) - rank) * p_values[name])
        adjusted[name] = min(1.0, floor)
    return adjusted


def _threshold(run, split):
    threshold = run["validation"]["threshold"]
    grid = run["validation_grid"]
    if run["task"] == "goemotions":
        if not all(type(t) in (int, float) and isfinite(t) and 0 <= t <= 1
                   for t in [*grid, threshold]):
            raise ValueError("Expected finite GoEmotions thresholds in [0, 1]")
    elif run["task"] != "ledgar" or grid != [None]:
        raise ValueError("Expected LEDGAR argmax without a threshold")
    if threshold not in grid or run[split].get("threshold") != threshold:
        raise ValueError("Inconsistent threshold in validation grid or split report")
    if run.get("history"):
        best = max(run["history"], key=lambda row: row["macro_f1"])
        if any(best[key] != run["validation"][key] for key in ("epoch", "threshold", "macro_f1")):
            raise ValueError("Selected epoch, threshold or macro F1 differs from training history")
    return threshold


def compare(paths, split, reference):
    groups = {}
    protocol = None
    ordered_truth = None
    for path in paths:
        run = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        variant = run["model"]["variant"]
        seed = run["seed"]
        if split not in run or split not in {"validation", "test"}:
            raise ValueError(f"No {split} results in {path}")
        current = {key: run[key] for key in (
            "task", "source", "train_rows", "subset_seed", "epochs", "lr", "batch_size",
            "validation_grid", "versions", "source_sha256", "device",
        )}
        # Older reports predate these fields. Missing metadata must not be
        # treated as equivalent to a specific digest or accelerator.
        current.update({key: run.get(key) for key in (
            "train_indices_sha256", "shots", "accelerator", "validation_indices_sha256",
            "validation_rows", "selection", "cuda_build", "precision",
        )})
        current["balance"] = run.get("balance", False)
        current["config"] = {k: v for k, v in run["model"].items() if k != "variant"}
        if protocol is None:
            protocol = current
        if current != protocol:
            raise ValueError("Mixed data, settings or source versions")
        group = groups.setdefault(variant, {})
        if seed in group:
            raise ValueError(f"Duplicate {variant} run for seed {seed}")
        threshold = _threshold(run, split)
        full_size = run["source"]["splits"][split]["rows"]
        expected = run.get("validation_rows", full_size) if split == "validation" else full_size
        with np.load(path / f"{split}.npz", allow_pickle=False) as data:
            y = data["truth"]
            if not 0 < expected <= full_size or len(y) != expected or run[split].get("n", expected) != expected:
                raise ValueError(f"Unexpected split size in {path}")
            if ordered_truth is None:
                ordered_truth = y
            elif not np.array_equal(ordered_truth, y):
                raise ValueError(f"Ordered ground truth differs between runs in {path}")
            actual = score(y, data["scores"], threshold)
        if not np.isclose(actual["macro_f1"], run[split]["macro_f1"], rtol=0, atol=1e-10):
            raise ValueError(f"Reported macro F1 differs from predictions in {path}")
        group[seed] = actual["macro_f1"]
    if reference not in groups or len(groups) < 2:
        raise ValueError("Need a reference and at least one other variant")
    seeds = sorted(groups[reference])
    if len(seeds) < 2 or any(sorted(g) != seeds for g in groups.values()):
        raise ValueError("Use identical sets of at least two seeds for every variant")
    result = {}
    p_values = {}
    for name, group in groups.items():
        values = [group[s] for s in seeds]
        delta = [group[s] - groups[reference][s] for s in seeds]
        p = _sign_flip_p(delta) if name != reference else None
        if p is not None:
            p_values[name] = p
        result[name] = {"macro_f1": values, "mean": mean(values), "sample_sd": stdev(values),
                        "paired_deltas": delta, "mean_delta": mean(delta),
                        "exact_sign_flip_p": p, "holm_p": None}
    for name, adjusted in _holm(p_values).items():
        result[name]["holm_p"] = adjusted
    return {"task": protocol["task"], "reference": reference, "split": split,
            "inference": (
                "Descriptive two-sided exact sign flips of paired seed differences in macro F1. "
                "Assumes independent, sign-symmetric differences under the null. Limited to "
                "2–16 pairs. Minimum attainable p is 2/2^n before ties. Holm covers only the "
                "non-reference contrasts supplied here. Shared evaluation examples and "
                "validation-based selection limit interpretation. This does not estimate "
                "uncertainty over new documents."
            ),
            "seeds": seeds, "variants": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--reference", default="self")
    args = parser.parse_args()
    print(json.dumps(compare(args.runs, args.split, args.reference), indent=2))
