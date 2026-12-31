"""Independent CPU audit of paired H11 estimates using original ordered reader inputs.

python retrieval/check_h11_effects.py --old OLD --new NEW --summary summary.json --out effects.json

The folders must contain the two raw exports' scores.npz, reader.npz and
holdout.json. Uses only NumPy. Recomputes point estimates, not intervals.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS = (42, 73, 101, 151, 211)
FIELDS = ("complete2", "complete4", "em", "f1")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def match(a, b, name):
    check(np.allclose(a, b, rtol=0, atol=1e-8), "Estimate mismatch in " + name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(folder):
    with np.load(folder/"scores.npz", allow_pickle=False) as s, \
            np.load(folder/"reader.npz", allow_pickle=False) as r:
        check(np.array_equal(r["metrics"], s["qa"]) and
              np.array_equal(r["metrics"], r["unique_metrics"][r["index"]]),
              "Inconsistent saved reader outcomes")
        return dict(s), r["top2"], r["metrics"].astype(float)


def group(mask, answer):
    """Conditional metric change and contribution to the full-sample difference."""
    n = int(mask.sum())
    report = {"rows": n}
    for i, key in enumerate(("em", "f1")):
        d = answer[..., i][mask]
        report[key] = dict(better=int((d > 0).sum()), worse=int((d < 0).sum()),
                           unchanged=int((d == 0).sum()), mean_points=float(d.mean()) if n else None,
                           contribution_points=float(d.sum()/mask.size))
    return report


def audit(old, new, order, report):
    a, p, qa = old
    b, q, qb = new
    n = len(order)
    for k in ("lengths", "cluster", "y", "clean", "yesno", "seeds", "trees"):
        check(np.array_equal(a[k], b[k]), "Unpaired " + k)
    check(np.array_equal(SEEDS, a["seeds"]) and list(SEEDS) == report["seeds"], "Unexpected seeds")
    live = np.arange(10) < a["lengths"][:, None]
    check((a["y"].sum(1) == 2).all() and not a["y"][~live].any(), "Invalid supports")
    rows = np.arange(n)
    stats = report["results"]["all"]
    check(n == stats["questions"], "Wrong question count")
    values, pairs = {}, {}
    changed = 0
    # Use the original candidate positions directly. Replicate identical requests
    # by looking up the first archived score for each question and ordered pair.
    lookup = np.full((n, 10, 10, 2), np.nan)
    for data, pair, answer, arms in [(*old, ("tan", "weighted", "temperature")),
                                     (*new, ("global", "question"))]:
        check(pair.shape == answer.shape == (10*len(arms)+2, n, 2), "Unexpected reader layout")
        check(np.isfinite(answer).all() and (pair >= 0).all() and (pair < 10).all(), "Bad reader inputs")
        local = np.full_like(lookup, np.nan)
        schedule = [(e+"_"+arm, seed) for e in ("mini", "bge") for seed in SEEDS for arm in arms]
        for i, (key, seed) in enumerate(schedule + [("trees", None), ("gold", None)]):
            s = data["y"] if key == "gold" else data[key] if seed is None else data[key][SEEDS.index(seed)]
            ranks = np.argsort(np.where(live, -s.astype(float), np.inf), axis=1, kind="stable")
            expected = order[rows[:, None], ranks[:, :2]]
            check(np.array_equal(expected, pair[i]), "Reader order mismatch " + key)
            idx = (rows, pair[i, :, 0], pair[i, :, 1])
            seen = np.isfinite(local[idx][:, 0])
            check(np.array_equal(local[idx][seen], answer[i, seen]), "Conflicting reader scores")
            local[idx] = answer[i]
            lookup[idx] = np.where(np.isnan(lookup[idx]), answer[i], lookup[idx])
            canonical = lookup[idx]
            if seed is None:
                continue
            changed += int(np.any(canonical != answer[i], axis=1).sum())
            # Independent containment test using rank of the last gold support.
            inverse = np.argsort(ranks, axis=1) + 1
            last = np.where(data["y"], inverse, 0).max(1)
            val = np.column_stack([100.*(last <= 2), 100.*(last <= 4), canonical])
            values.setdefault(key, []).append(val)
            pairs.setdefault(key, []).append(pair[i])
            target = stats["by_seed"][key][str(seed)]
            match(val.mean(0), [target[k] for k in FIELDS], key+" "+str(seed))
    check(changed == report["reader"]["h11_neural_rows"]["changed"], "Reader reuse mismatch")
    for key, grid in values.items():
        match(np.mean(grid, axis=(0, 1)), [stats["means"][key][k] for k in FIELDS], key)
    result = {}
    for e in ("mini", "bge"):
        left = e+"_temperature"
        for c in ("global", "question"):
            right = e+"_"+c
            key = left+"_minus_"+right
            delta = np.subtract(values[left], values[right])
            effect = stats["contrasts"][key]
            for j, field in enumerate(FIELDS):
                d = delta[..., j]
                match(d.mean(1), effect[field]["paired_seed_points"], key+" "+field)
                match(d.mean(), effect[field]["points"], key+" "+field)
                check(int((d > 0).sum()) == effect[field]["better"] and
                      int((d < 0).sum()) == effect[field]["worse"], "Signed counts "+key)
            same = np.all(np.equal(pairs[left], pairs[right]), axis=2)
            same_set = np.all(np.sort(pairs[left], axis=-1) == np.sort(pairs[right], axis=-1), axis=2)
            check(not delta[same, 2:].any() and not delta[same_set, 0].any(), "Invalid pair outcomes")
            change = delta[..., 0]
            groups = {"gain": change > 0, "loss": change < 0, "unchanged": change == 0}
            details = {k: group(v, delta[..., 2:]) for k, v in groups.items()}
            for field in ("em", "f1"):
                match(sum(v[field]["contribution_points"] for v in details.values()),
                      effect[field]["points"], key+" decomposition")
            result[key] = dict(rows=int(same.size), ordered_changes=int((~same).sum()),
                               unordered_changes=int((~same_set).sum()), reversals=int((same_set & ~same).sum()),
                               points=dict(zip(FIELDS, delta.mean((0, 1)).tolist())),
                               by_complete2=details, order_only=group(same_set & ~same, delta[..., 2:]))
    return dict(questions=n, seed_order=list(SEEDS), matched_neural_rows=50*n,
                canonical_reader_rows_changed=changed, comparisons=result,
                notes="Source minus control. Rows are question-seed combinations. Complete@2 gain, "
                      "loss and unchanged partition all rows. Order-only reversals are a subset of "
                      "unchanged coverage. Contributions use all rows as denominator. Counts refer "
                      "to changes in recorded EM or F1, not to changes in answer strings. "
                      "No inference, refitting or interval estimation.")


def run(old, new, summary):
    file = json.loads(summary.read_bytes())
    for key, folder in (("h10", old), ("h11", new)):
        check(sha(folder/"scores.npz") == file["input_sha256"][key], "Wrong score archive")
    labels = json.loads((old/"holdout.json").read_bytes())
    check(labels == json.loads((new/"holdout.json").read_bytes()), "Different holdout rows")
    order = np.full((len(labels), 10), -1)
    for i, row in enumerate(labels):
        order[i, :len(row["order"])] = row["order"]
    result = audit(load(old), load(new), order, file)
    result["summary_sha256"] = sha(summary)
    result["reader_sha256"] = dict(h10=sha(old/"reader.npz"), h11=sha(new/"reader.npz"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "summary", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    check(args.out.suffix == ".json" and args.out.resolve() != args.summary.resolve() and
          args.out.resolve() not in {(d/"holdout.json").resolve() for d in (args.old, args.new)},
          "Choose a separate JSON output")
    result = run(args.old, args.new, args.summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    for k, row in result["comparisons"].items():
        print(k, row["ordered_changes"], row["unordered_changes"], row["points"])
