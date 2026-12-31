"""Post hoc training by decoding comparison using the original paired predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
from p3_eval import validate, change, DRAWS, SIZES


def compare(folder):
    with np.load(folder / "scores.npz", allow_pickle=False) as file:
        values = dict(file)
    pairs = validate(values)
    gold = np.sort(np.where(values["y"])[1].reshape(-1, 2), axis=1)
    def complete(key):
        ordered = np.sort(pairs[key], axis=-1)
        return 100.0 * np.all(ordered == gold[None, :, :], axis=-1)

    effects, means = {}, {}
    for mode in ("independent", "joint", "set"):
        base = complete("control_" + mode)
        new = complete("revised_" + mode)
        effects[mode] = new - base
        means[mode] = dict(control=float(base.mean()), revised=float(new.mean()))
    # Resample the already paired differences, preserving all four outcomes.
    double = effects["joint"] - effects["independent"]
    return dict(means=means, revision={m: change(v, DRAWS) for m, v in effects.items()},
                conditional_minus_independent=change(double, DRAWS),
                note="Exploratory. Joint denotes the conditional second choice. "
                     "Set maximizes the unordered pair score. Units are percentage points. "
                     "Paired marginal 95% intervals resample both questions and seeds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("fresh"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for name in SIZES:
        report = compare(args.results / name)
        for method, row in {**report["revision"], "difference": report["conditional_minus_independent"]}.items():
            print(name, method, row["points"], row["ci95"], row["paired_seed_points"])
        if args.out is not None:
            dest = args.out / name
            dest.mkdir(exist_ok=True, parents=True)
            (dest / "decoding.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
