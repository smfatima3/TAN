"""Describe matched runs. Each input must be a real train.py run directory."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .metrics import score


def compare(paths, split, reference):
    groups = {}
    protocol = None
    for path in paths:
        run = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        variant = run["model"]["variant"]
        seed = run["seed"]
        if split not in run or split not in {"validation", "test"}:
            raise ValueError(f"No {split} results in {path}")
        current = {key: run[key] for key in (
            "task", "source", "train_rows", "subset_seed", "epochs", "lr", "batch_size",
            "validation_grid", "balance", "versions", "source_sha256", "device",
        )}
        current["config"] = {k: v for k, v in run["model"].items() if k != "variant"}
        if protocol is None:
            protocol = current
        if current != protocol:
            raise ValueError("Mixed data, settings or source versions")
        group = groups.setdefault(variant, {})
        if seed in group:
            raise ValueError(f"Duplicate {variant} run for seed {seed}")
        with np.load(path / f"{split}.npz", allow_pickle=False) as data:
            y = data["truth"]
            if len(y) != run["source"]["splits"][split]["rows"]:
                raise ValueError(f"Unexpected split size in {path}")
            actual = score(y, data["scores"], run["validation"]["threshold"])
        if not np.isclose(actual["macro_f1"], run[split]["macro_f1"], rtol=0, atol=1e-10):
            raise ValueError(f"Reported macro F1 differs from predictions in {path}")
        group[seed] = actual["macro_f1"]
    if reference not in groups or len(groups) < 2:
        raise ValueError("Need a reference and at least one other variant")
    seeds = sorted(groups[reference])
    if len(seeds) < 2 or any(sorted(g) != seeds for g in groups.values()):
        raise ValueError("Use identical sets of at least two seeds for every variant")
    result = {}
    for name, group in groups.items():
        values = [group[s] for s in seeds]
        delta = [group[s] - groups[reference][s] for s in seeds]
        result[name] = {"macro_f1": values, "mean": mean(values), "sample_sd": stdev(values),
                        "paired_deltas": delta, "mean_delta": mean(delta)}
    return {"task": protocol["task"], "reference": reference, "split": split,
            "seeds": seeds, "variants": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--reference", default="self")
    args = parser.parse_args()
    print(json.dumps(compare(args.runs, args.split, args.reference), indent=2))
