"""Offline paired retrieval and fixed-reader analysis for one H10 dataset.

python retrieval/analyze_h10.py --input DIR --out report.json

DIR/scores.npz contains anonymous candidate scores. Optional QA outcomes are
percentages in [fit, question, (EM, F1)] order. The fit axis runs first by
encoder, then by seed, then by arm, followed by trees and gold evidence.
Use a separate invocation for each dataset. Only NumPy is required.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from analyze_h9 import ENCODERS, FIELDS, REPEATS, RNG_SEED, SEEDS, limits, metrics, require


ARMS = ("tan", "weighted", "temperature")
NEURAL = tuple(e + "_" + arm for e in ENCODERS for arm in ARMS)
QA_FIELDS = ("em", "f1")
PRIMARY = tuple((e + "_tan", e + "_" + other)
                for e in ENCODERS for other in ("weighted", "temperature"))
PAIRS = PRIMARY + tuple((e + "_temperature", e + "_weighted") for e in ENCODERS) + tuple(
    (e + "_tan", "trees") for e in ENCODERS)


def read_scores(data):
    required = {"seeds", "y", "lengths", "cluster", "clean", "trees", *NEURAL}
    require(required.issubset(data.keys()), "Incomplete score archive")
    require(np.array_equal(data["seeds"], SEEDS), "Unexpected seed order")
    lengths, y = data["lengths"], data["y"]
    n = lengths.size
    require(n > 0 and lengths.shape == (n,) and lengths.dtype.kind in "iu"
            and np.all((4 <= lengths) & (lengths <= 10)), "Invalid pool sizes")
    mask = np.arange(10) < lengths[:, None]
    require(y.shape == mask.shape and np.isin(y, [0, 1]).all()
            and (y.sum(1) == 2).all() and not y[~mask].any(), "Invalid support labels")
    cluster = data["cluster"]
    require(cluster.shape == (n,) and cluster.dtype.kind in "iu", "Invalid question clusters")

    def flag(name):
        arr = data[name]
        require(arr.shape == (n,) and np.isin(arr, [0, 1]).all(), "Invalid " + name)
        return arr.astype(bool)

    clean = flag("clean")
    yesno = flag("yesno") if "yesno" in data else None
    values = {}
    for name in (*NEURAL, "trees"):
        raw = data[name]
        shape = (len(SEEDS), *mask.shape) if name in NEURAL else mask.shape
        require(raw.shape == shape, "Invalid shape for " + name)
        values[name] = metrics(raw.reshape(-1, *mask.shape), y, mask)

    if "qa" in data:
        qa = data["qa"]
        require(yesno is not None, "QA replay requires the yesno mask")
        require(qa.shape == (len(NEURAL)*len(SEEDS) + 2, n, 2)
                and qa.dtype.kind in "fiu" and np.isfinite(qa).all()
                and np.all((0 <= qa) & (qa <= 100)) and np.isin(qa[..., 0], [0, 100]).all(),
                "Expected complete QA results in percent, with binary EM")
        neural = qa[:-2].reshape(len(ENCODERS), len(SEEDS), len(ARMS), n, 2)
        for i, enc in enumerate(ENCODERS):
            for j, arm in enumerate(ARMS):
                name = enc + "_" + arm
                values[name] = np.concatenate([values[name], neural[i, :, j]], axis=-1)
        values["trees"] = np.concatenate([values["trees"], qa[-2:-1]], axis=-1)
        values["gold"] = qa[-1:].astype(np.float64)
    return values, cluster, lengths, clean, yesno


def cohort(values, cluster, lengths, clean, yesno, use, repeats, primary=False, qa_only=False):
    n = int(use.sum())
    if not n:
        return None
    fields = QA_FIELDS if qa_only else FIELDS + (QA_FIELDS if "gold" in values else ())
    report = dict(questions=n, clusters=len(np.unique(cluster[use])),
                  clean_questions=int(clean[use].sum()),
                  yesno_questions=int(yesno[use].sum()) if yesno is not None else None,
                  candidates=int(lengths[use].sum()), trivial_at_four=int((lengths[use] == 4).sum()),
                  means={}, by_seed={}, contrasts={})
    for name, grid in values.items():
        names = QA_FIELDS if name == "gold" else fields
        rows = grid[:, use, -len(names):].mean(1)
        report["means"][name] = dict(zip(names, rows.mean(0).tolist()))
        if name in NEURAL:
            report["by_seed"][name] = {str(s): dict(zip(names, row.tolist()))
                                       for s, row in zip(SEEDS, rows)}

    # The fixed tree predictions broadcast across seed rows. Reuse the H9
    # batched bootstrap, drawing both axes once per replicate for every metric.
    delta = np.empty((len(SEEDS), n, len(PAIRS), len(fields)), dtype=np.float64)
    for i, (a, b) in enumerate(PAIRS):
        np.subtract(values[a][:, use, -len(fields):], values[b][:, use, -len(fields):],
                    out=delta[:, :, i])
    ci = limits(delta, cluster[use], repeats)
    for i, (a, b) in enumerate(PAIRS):
        contrast = report["contrasts"][a + "_minus_" + b] = {}
        for j, field in enumerate(fields):
            d = delta[:, :, i, j]
            paired = d.mean(1)
            lower, low, high, upper = ci[:, i, j].tolist()
            effect = dict(points=float(paired.mean()), low=low, high=high,
                          paired_seed_points=paired.tolist(), wins=int((paired > 1e-10).sum()),
                          better=int((d > 0).sum()), worse=int((d < 0).sum()))
            if primary and (a, b) in PRIMARY and field in ("complete2", "f1"):
                effect["bonferroni_98_75"] = [lower, upper]
            contrast[field] = effect
    return report


def summarize(data, repeats=REPEATS):
    require(isinstance(repeats, int) and repeats > 0, "Expected a positive draw count")
    args = read_scores(data)
    values, _, _, clean, yesno = args
    has_qa = "gold" in values
    results = dict(all=cohort(*args, np.ones_like(clean), repeats, primary=True),
                   clean=cohort(*args, clean, repeats) if clean.any() and not clean.all() else None,
                   non_yesno=cohort(*args, ~yesno, repeats, qa_only=True) if has_qa else None)
    return dict(seeds=list(SEEDS), encoders=list(ENCODERS), arms=list(ARMS), has_qa=has_qa,
                units="All metrics in percent, differences in percentage points.",
                primary_fields=["complete2", "f1"] if has_qa else ["complete2"],
                primary_pairs=[a + "_minus_" + b for a, b in PRIMARY],
                secondary="All other metrics, pairs and subsets have marginal intervals. "
                          "The clean subset is included only if nonempty and smaller than all. "
                          "Gold is the fixed reader with reference evidence.",
                counts="Wins count positive paired seed means. Better and worse count individual "
                       "question-seed outcomes. Trees and gold are fixed.",
                bootstrap=dict(draws=repeats, seed=RNG_SEED, confidence=.95,
                               method="Paired percentile intervals. Independently resample question "
                                      "clusters and matched seeds, sharing draws within a cohort.",
                               multiplicity="98.75% Bonferroni intervals across four comparisons "
                                            "per primary field, separately within this dataset."),
                results=results)


def analyze(folder, target, repeats=REPEATS):
    source = folder / "scores.npz"
    require(source.resolve() != target.resolve(), "Cannot overwrite scores")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            result = summarize(data, repeats)
    result["input_sha256"] = digest.hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory containing scores.npz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.input, args.out)
    for key in report["primary_pairs"]:
        for field in report["primary_fields"]:
            row = report["results"]["all"]["contrasts"][key][field]
            print(key, field, row["points"], row["bonferroni_98_75"])
