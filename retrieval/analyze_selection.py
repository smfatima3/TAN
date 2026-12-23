"""Post-hoc checks of complete evidence coverage on matched prediction archives.

Run analyze_repeats.py first. This script reads its report and the same four
archives. It never changes the label set, predictions or training parameters.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from analyze_h3 import SEEDS, REPEATS, RNG_SEED, intervals
from analyze_h4 import _proposals, _reference


def any_complete(groups, sets):
    """True if one individual proposal covers an entire eligible reference."""
    return any(set(g).issubset(s) for g in groups for s in sets)


def coverage(labels, sets, first, selected):
    if not (len(labels) == len(sets) == len(first) == len(selected)):
        raise ValueError("Unaligned questions")
    eligible = np.array([bool(row["groups"]) for row in labels])
    if not eligible.any():
        raise ValueError("No eligible questions")
    upper = np.array([any_complete(row["groups"], block)
                      for row, block in zip(labels, sets)])[eligible]
    p, r = first[eligible], selected[eligible]
    if any(not np.isin(v, [0, 100]).all() for v in (p, r)):
        raise ValueError("Complete scores must be zero or 100")
    if np.any((p > 0) & ~upper) or np.any((r > 0) & ~upper):
        raise ValueError("A selected success is missing from the candidate sets")
    return dict(eligible=len(p), feasible=int(upper.sum()), first=int((p > 0).sum()),
                selected=int((r > 0).sum()), recovered=int((r > p).sum()),
                lost=int((r < p).sum()))


def checked_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected archive " + path.name)
    return path


def get_array(z, name):
    return np.load(BytesIO(z.read("scores/" + name + ".npy")), allow_pickle=False)


def dataset(ds, runs, report, main, supplement):
    study = report["results"][ds]
    path = checked_file(runs/f"TAN-h3-{ds}.zip", study["run_sha256"])
    labels, scorer, values = _reference(path, ds, report["manifest"])
    counts, standalone = {}, []
    for seed in SEEDS:
        z = main if seed == SEEDS[0] else supplement
        suffix = "" if z is main else f"-{seed}"
        raw = z.read(f"scores/{ds}-paraset-{seed}-sets.npy")
        first = get_array(z, f"{ds}-paraset-{seed}")
        selected = get_array(z, f"{ds}-combined{suffix}")
        if not np.array_equal(first, get_array(main, f"{ds}-paraset-{seed}")):
            raise ValueError("Proposal replay differs from standalone scores")
        _proposals(raw, scorer, first, selected)
        sets = np.load(BytesIO(raw), allow_pickle=False)
        counts[str(seed)] = coverage(labels, sets, scorer(first)[:, 0], scorer(selected)[:, 0])
        standalone.append(scorer(get_array(z, f"{ds}-setce{suffix}")))
    total = {k: sum(r[k] for r in counts.values()) for k in counts[str(SEEDS[0])]}
    rates = {k: 100 * total[k] / total["eligible"] for k in ("feasible", "first", "selected")}
    for name, arm in (("first", "paraset"), ("selected", "combined")):
        if not np.isclose(rates[name], study["means"][arm]["complete"]):
            raise ValueError("Coverage mean mismatch " + arm)
    result = dict(by_seed=counts, question_seed_counts=total, percent=rates)
    if ds == "musique":
        values["setce"] = np.stack(standalone)
        clusters = np.array([str(row["cluster"]) for row in labels])
        hops = np.array([row["hops"] for row in labels])
        refs = ["setce", "uniform", "mix"]
        deltas = np.stack([values["hybrid"][:, :, 0] - values[m][:, :, 0] for m in refs], axis=2)
        result["by_hop"] = {}
        for hop in np.unique(hops):
            mask = hops == hop
            low, high = intervals(deltas[:, mask], clusters[mask])
            means = deltas[:, mask].mean(axis=(0, 1))
            recorded = study["by_hop"][str(hop)]["means"]
            comparisons = {}
            for i, name in enumerate(refs):
                expected = recorded["hybrid"]["complete"] - recorded[name]["complete"]
                if not np.isclose(means[i], expected):
                    raise ValueError("Subgroup mean mismatch")
                comparisons[name] = dict(points=means[i], low=low[i], high=high[i])
            result["by_hop"][str(hop)] = dict(questions=int(mask.sum()),
                    clusters=len(set(clusters[mask])), hybrid_minus=comparisons)
    return result


def analyze(runs, analysis):
    report = json.loads(analysis.read_bytes())
    a = checked_file(runs/"TAN-h4-complete.zip", report["archive_sha256"])
    b = checked_file(runs/"TAN-h4-repeats.zip", report["supplement_sha256"])
    with ZipFile(a) as main, ZipFile(b) as supplement:
        data = {ds: dataset(ds, runs, report, main, supplement) for ds in ("qasper", "musique")}
    return dict(exploratory=True, draws=REPEATS, rng_seed=RNG_SEED, seeds=list(SEEDS),
                analysis_sha256=hashlib.sha256(analysis.read_bytes()).hexdigest(),
                method="Paired first-component clusters and fitted seeds within each hop group",
                results=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.resolve() == args.analysis.resolve():
        parser.error("Choose a separate JSON output")
    report = analyze(args.runs, args.analysis)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    for ds, result in report["results"].items():
        print(ds, result["question_seed_counts"], result["percent"])
    print(json.dumps(report["results"]["musique"]["by_hop"], indent=2))
