"""Paired HotpotQA holdout analysis, requiring only NumPy.

python retrieval/analyze_h9.py --input scores.npz --out summary.json

Rows must have the same order across methods. The runner stores five fitted
seeds per neural arm and one fixed prediction matrix per external comparator.
Rank full pools once. Read off both budgets without re-ranking or refitting.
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


SEEDS = (42, 73, 101, 151, 211)
REPEATS = 10_000
RNG_SEED = 7411
FIXED = ("trees", "ce", "adapted")
ENCODERS = ("mini", "bge")
NEURAL = tuple(e + "_" + arm for e in ENCODERS for arm in ("tan", "weighted"))
PAIRS = tuple((e + "_tan", control)
              for e in ENCODERS for control in (e + "_weighted", *FIXED))
FIELDS = ("complete2", "complete4", "recall2", "recall4", "mrr")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def metrics(scores, y, mask):
    """Return [fit, question, metric] in percent. Break ties by candidate order."""
    require(scores.dtype.kind in "fiu" and np.isfinite(scores[:, mask]).all(),
            "Scores must be finite on valid candidates")
    order = np.argsort(-np.where(mask, scores.astype(np.float64), -np.inf),
                       axis=-1, kind="stable")
    hits = np.take_along_axis(y[None], order, axis=-1)
    two, four = (hits[..., :k].sum(-1) for k in (2, 4))
    return 100. * np.stack((two == 2, four == 2, two / 2., four / 2.,
                            1. / (1 + hits.argmax(-1))), axis=-1)


def read_scores(data):
    y, lengths = data["y"], data["lengths"]
    n = len(lengths)
    require(n > 0 and lengths.shape == (n,) and lengths.dtype.kind in "iu"
            and np.all((4 <= lengths) & (lengths <= 10)), "Invalid lengths")
    mask = np.arange(10) < lengths[:, None]
    require(y.shape == mask.shape and np.isin(y, [0, 1]).all()
            and np.all(y.sum(1) == 2) and not y[~mask].any(), "Invalid evidence labels")
    cluster, clean = data["cluster"], data["clean"]
    require(cluster.shape == (n,) and cluster.dtype.kind in "iu", "Invalid clusters")
    require(clean.shape == (n,) and np.isin(clean, [0, 1]).all(), "Invalid subset")
    if "seeds" in data:
        require(np.array_equal(data["seeds"], SEEDS), "Unexpected seed order")
    values = {}
    for name in (*NEURAL, *FIXED, *(("tuned",) if "tuned" in data else ())):
        raw = data[name]
        shape = (len(SEEDS), *y.shape) if name in NEURAL else y.shape
        require(raw.shape == shape, "Unexpected score dimensions for " + name)
        values[name] = metrics(raw.reshape(-1, *y.shape), y, mask)
    return values, cluster, clean.astype(bool), lengths


def limits(delta, clusters, repeats=REPEATS):
    """Crossed paired bootstrap, preserving every member of a sampled cluster.

    The estimand weights each question equally. Divide by the actual number
    of questions in a draw, since normalized-question clusters can vary in size.
    """
    index = np.unique(clusters, return_inverse=True)[1].reshape(-1)
    sizes = np.bincount(index)
    n, m = len(sizes), delta.shape[0]
    totals = np.zeros((n, m, *delta.shape[2:]), dtype=np.float64)
    np.add.at(totals, index, delta.swapaxes(0, 1))
    draws = np.empty((repeats, *delta.shape[2:]))
    rng = np.random.default_rng(RNG_SEED)
    for start in range(0, repeats, 64):
        b = min(64, repeats - start)
        row = np.arange(b)[:, None]
        q = rng.integers(n, size=(b, n))
        seeds = rng.integers(m, size=(b, m))
        weights = np.bincount((q + row * n).ravel(), minlength=b*n).reshape(b, n)
        summ = (weights.astype(float) @ totals.reshape(n, -1)).reshape(b, m, -1)
        denom = (weights * sizes).sum(1, keepdims=True)
        draws[start:start+b] = (summ[row, seeds].mean(1) / denom).reshape(b, *delta.shape[2:])
    return np.quantile(draws, [.00625, .025, .975, .99375], axis=0)


def cohort(values, cluster, lengths, use, primary, repeats):
    if not use.any():
        return None
    report = dict(questions=int(use.sum()), clusters=len(np.unique(cluster[use])),
                  candidates=int(lengths[use].sum()), trivial_at_four=int((lengths[use] == 4).sum()),
                  means={}, by_seed={}, contrasts={})
    for name, metrics_by_fit in values.items():
        rows = metrics_by_fit[:, use].mean(1)
        report["means"][name] = dict(zip(FIELDS, rows.mean(0).tolist()))
        if name in NEURAL:
            report["by_seed"][name] = {str(s): dict(zip(FIELDS, row.tolist()))
                                       for s, row in zip(SEEDS, rows)}
    # Broadcasting a comparator with one row conditions on that fixed fit.
    pairs = PAIRS + (tuple((e + "_tan", "tuned") for e in ENCODERS) if "tuned" in values else ())
    delta = np.stack([values[a][:, use] - values[b][:, use] for a, b in pairs], axis=2)
    ci = limits(delta, cluster[use], repeats)
    for i, (a, b) in enumerate(pairs):
        contrast = report["contrasts"][a + "_minus_" + b] = {}
        for j, field in enumerate(FIELDS):
            lower, lo, hi, upper = ci[:, i, j].tolist()
            diff = delta[:, :, i, j]
            paired = diff.mean(1)
            effect = dict(points=float(paired.mean()), low=lo, high=hi,
                          paired_seed_points=paired.tolist(), wins=int((paired > 1e-10).sum()))
            if field in ("complete2", "complete4"):
                effect.update(better=int((diff > 0).sum()), worse=int((diff < 0).sum()))
                if primary and b.endswith("_weighted"):
                    effect["bonferroni_98_75"] = [lower, upper]
            contrast[field] = effect
    # Direct, paired difference in effects across budgets. Secondary only.
    contrasts = np.stack([delta[:, :, pairs.index((e+"_tan", e+"_weighted")), 0]
                         -delta[:, :, pairs.index((e+"_tan", e+"_weighted")), 1]
                          for e in ENCODERS], axis=-1)
    intervals = limits(contrasts, cluster[use], repeats)
    report["effect_at_two_minus_effect_at_four"] = {
        e:dict(points=float(contrasts[:, :, i].mean()), low=float(intervals[1,i]),
               high=float(intervals[2,i])) for i,e in enumerate(ENCODERS)}
    return report


def summarize(data, repeats=REPEATS):
    values, cluster, clean, lengths = read_scores(data)
    return dict(
        seeds=list(SEEDS), units="Percent (including MRR). Effects are percentage points.",
        primary="TAN minus Weighted for two encoders at Complete@2 and @4 in all questions.",
        secondary="Other metrics, contrasts against trees and cross-encoders, interaction and clean subset. "
                  "Clean excludes pools with any training candidate match.",
        counts="Wins count seeds with a positive mean difference. Better and worse count "
               "question-seed pairs won and lost on complete evidence coverage.",
        bootstrap=dict(draws=repeats, seed=RNG_SEED, confidence=.95,
                       method="Paired percentile. Independently resample fitted seeds and "
                              "normalized-question clusters. Share draws across all methods "
                              "and budgets within a cohort. Condition on tree and cross-encoder fits.",
                       multiplicity="98.75% Bonferroni intervals for the four primary effects."),
        results=dict(all=cohort(values, cluster, lengths, np.ones_like(clean), True, repeats),
                     clean=cohort(values, cluster, lengths, clean, False, repeats)))


def analyze(source, target):
    require(source.resolve() != target.resolve(), "Output would overwrite predictions")
    with source.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            result = summarize(data)
    result["input_sha256"] = digest
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = analyze(args.input, args.out)["results"]["all"]
    for pair, contrast in summary["contrasts"].items():
        for key in ("complete2", "complete4"):
            row = contrast[key]
            print(pair, key, row["points"], (row["low"], row["high"]),
                  row.get("bonferroni_98_75", ""))
