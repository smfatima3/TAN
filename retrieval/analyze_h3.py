"""Question-weighted H3 results from a verified prediction archive.

Use python analyze_h3.py RUN.zip --out analysis.json after verify_h3.py.
The two hybrid_* arms are frozen-weight interventions, not additional fits.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np


MODES = ("self", "local", "knn", "mix", "tan", "uniform", "hybrid")
EXTRA = {"hybrid_uniform": "scores_uniform", "hybrid_base": "scores_base"}
ARMS = (*MODES, *EXTRA)
SEEDS = (42, 73, 101, 151, 211)
FIELDS = ("complete", "f1", "recall", "ndcg", "complete5")
REPEATS = 10_000
RNG_SEED = 7411


class Scorer:
    """Precompute tie order and aligned reference indices once per ZIP."""

    def __init__(self, labels, budget):
        self.k = budget
        self.n = np.array([r["n"] for r in labels], dtype=np.int64)
        if not len(labels) or self.n.min() < 1:
            raise ValueError("Empty validation set or candidate pool")
        self.gold = np.zeros((len(labels), self.n.max()+1), dtype=bool)
        self.eligible = np.array([bool(r["groups"]) for r in labels])
        owners, refs = [], []
        for i, r in enumerate(labels):
            gold = set(r["gold"])
            if (not gold or len(gold) != len(r["gold"]) or
                    any(type(j) is not int or not 0 <= j < r["n"] for j in gold)):
                raise ValueError(f"Invalid union labels at row {i}")
            self.gold[i, r["gold"]] = True
            for group in r["groups"]:
                if not (1 <= len(group) <= budget and len(set(group)) == len(group)
                        and set(group) <= gold):
                    raise ValueError(f"Invalid reference at row {i}")
                # Repeating the first element leaves the final required rank unchanged.
                refs.append(group + [group[0]]*(budget-len(group)))
                owners.append(i)
        self.owners = np.asarray(owners, dtype=np.int64)
        self.refs = np.asarray(refs, dtype=np.int64).reshape(-1, budget)
        self.g = self.gold.sum(axis=1)
        self.discount = 1 / np.log2(np.arange(2, 12))
        self.ideal = self.discount.cumsum()[np.minimum(self.g, 10)-1]
        self.buckets = []
        starts = self.n.cumsum()-self.n
        for size in np.unique(self.n):
            which = np.flatnonzero(self.n == size)
            tie = np.random.default_rng(42).permutation(size)
            self.buckets.append((which, tie, starts[which, None] + tie))

    def __call__(self, scores):
        if (scores.dtype.kind != "f" or scores.shape != (self.n.sum(),)
                or not np.isfinite(scores).all()):
            raise ValueError("Invalid or nonfinite flattened scores")
        # Same seeded permutation and stable descending sort as V2.
        order = np.full((len(self.n), 10), -1, dtype=np.int64)
        for which, tie, ids in self.buckets:
            ranked = np.argsort(-scores[ids], axis=1, kind="stable")[:, :10]
            order[which, :ranked.shape[1]] = tie[ranked]
        q = np.arange(len(order))[:, None]
        rel = self.gold[q, order]  # -1 indexes an extra all-false column.
        tp = rel[:, :self.k].sum(axis=1)
        ranks = np.full(self.gold.shape, 11, dtype=np.uint8)
        ranks[q, order] = np.arange(1, 11)
        finish = np.full(len(order), 11, dtype=np.uint8)
        last = ranks[self.owners[:, None], self.refs].max(axis=1)
        np.minimum.at(finish, self.owners, last)
        return 100 * np.column_stack((
            np.where(self.eligible, finish <= self.k, np.nan),
            2*tp/(self.g + np.minimum(self.k, self.n)),
            tp/self.g,
            np.minimum(1., (rel*self.discount).sum(axis=1)/self.ideal),
            np.where(self.eligible, finish <= 5, np.nan),
        ))


def intervals(delta, clusters):
    """Paired 95% intervals for [seed, question, ...] differences.

    Resample clusters and fitted seed indices independently. All comparisons
    share one set of draws. A cluster with more questions has more weight.
    """
    _, inverse = np.unique(clusters, return_inverse=True)
    sizes = np.bincount(inverse)
    n, s = len(sizes), len(delta)
    totals = np.zeros((n, s, *delta.shape[2:]), dtype=np.float64)
    np.add.at(totals, inverse, np.swapaxes(delta, 0, 1))
    flat = totals.reshape(n, -1)
    estimates = np.empty((REPEATS, *delta.shape[2:]))
    rng = np.random.default_rng(RNG_SEED)
    for start in range(0, REPEATS, 256):
        b = min(256, REPEATS-start)
        draw = rng.integers(n, size=(b, n))
        seeds = rng.integers(s, size=(b, s))
        j = np.arange(b)[:, None]
        weights = np.bincount((draw + j*n).ravel(), minlength=b*n).reshape(b, n)
        sums = (weights.astype(float) @ flat).reshape(b, s, -1)
        numer = sums[j, seeds].mean(axis=1)
        denom = (weights * sizes).sum(axis=1, keepdims=True)
        estimates[start:start+b] = (numer/denom).reshape(b, *delta.shape[2:])
    return np.quantile(estimates, [.025, .975], axis=0)


def summarize(values, clusters, musique):
    """values[arm, seed, question, metric] in points, with NaNs for ineligible sets."""
    eligible = np.isfinite(values[0, 0, :, 0])
    others = [name for name in ARMS if name != "hybrid"]
    counts = dict(questions=len(clusters), clusters=len(set(clusters)),
                  eligible=int(eligible.sum()), eligible_clusters=len(set(clusters[eligible])))
    by_seed = {name: {str(seed): {} for seed in SEEDS} for name in ARMS}
    means = {name: {} for name in ARMS}
    contrasts = {name: {} for name in others}
    delta = values[ARMS.index("hybrid")] - values[[ARMS.index(m) for m in others]]
    delta = delta.transpose(1, 2, 0, 3)
    masks = [(np.ones(len(clusters), bool), [1, 2, 3]), (eligible, [0, 4])]
    if eligible.all():
        masks = [(eligible, list(range(len(FIELDS))))]
    for use, cols in masks:
        if not use.any():
            for name in ARMS:
                for col in cols:
                    means[name][FIELDS[col]] = None
                    for seed in SEEDS:
                        by_seed[name][str(seed)][FIELDS[col]] = None
            continue
        diffs = delta[:, use][:, :, :, cols]
        limits = intervals(diffs, clusters[use])
        if musique and 0 in cols:
            sensitivity = intervals(diffs[..., cols.index(0)], np.arange(use.sum()))
        for j, col in enumerate(cols):
            field = FIELDS[col]
            per_seed = values[:, :, use, col].mean(axis=2)
            for a, name in enumerate(ARMS):
                means[name][field] = float(per_seed[a].mean())
                for t, seed in enumerate(SEEDS):
                    by_seed[name][str(seed)][field] = float(per_seed[a, t])
            for i, name in enumerate(others):
                pairs = diffs[:, :, i, j]
                seed_deltas = pairs.mean(axis=1)
                better, worse = int((pairs > 1e-10).sum()), int((pairs < -1e-10).sum())
                lo, hi = limits[:, i, j]
                result = dict(points=float(seed_deltas.mean()), low=float(lo), high=float(hi),
                              paired_seed_points=seed_deltas.tolist(),
                              wins=int((seed_deltas > 1e-10).sum()),
                              questions=int(use.sum()), better=better, worse=worse,
                              tied=int(pairs.size)-better-worse)
                if musique and col == 0:
                    result.update(query_low=float(sensitivity[0, i]),
                                  query_high=float(sensitivity[1, i]))
                contrasts[name][field] = result
    return dict(counts=counts, means=means, by_seed=by_seed, contrasts=contrasts)


def analyze(path):
    with ZipFile(path) as archive:
        if len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("Duplicate ZIP entry")
        meta = json.loads(archive.read("manifest.json"))
        dataset, budget = meta["dataset"], meta["budget"]
        if (dataset, budget) not in (("musique", 4), ("qasper", 3)):
            raise ValueError("Unexpected dataset or budget")
        if list(SEEDS) != meta["seeds"] or list(MODES) != meta["modes"]:
            raise ValueError("Unexpected seed or method grid")
        label_bytes = archive.read("labels.json")
        labels = json.loads(label_bytes)
        score = Scorer(labels, budget)
        values = np.empty((len(ARMS), len(SEEDS), len(labels), len(FIELDS)))
        for i, mode in enumerate(MODES):
            for t, seed in enumerate(SEEDS):
                name = f"artifacts/{mode}-{seed}.npz"
                with np.load(BytesIO(archive.read(name)), allow_pickle=False) as npz:
                    if not np.array_equal(npz["lengths"], score.n):
                        raise ValueError("Candidate count mismatch in "+name)
                    values[i, t] = score(npz["scores"])
                    if mode == "hybrid":
                        for arm, key in EXTRA.items():
                            values[ARMS.index(arm), t] = score(npz[key])
    clusters = np.array([str(r["cluster"]) for r in labels])
    musique = dataset == "musique"
    report = summarize(values, clusters, musique)
    report["counts"]["fits"] = len(MODES)*len(SEEDS)
    report["by_hop"] = {}
    if musique:
        hops = np.array([r["hops"] for r in labels])
        for h in np.unique(hops):
            use = hops == h
            report["by_hop"][str(h)] = summarize(values[:, :, use], clusters[use], True)
    elif all("singleton" in r for r in labels):
        # Secondary only. Some QASPER items also admit a one-paragraph answer.
        use = score.eligible & ~np.array([r["singleton"] for r in labels], dtype=bool)
        if use.any():
            report["without_singleton"] = summarize(values[:, :, use], clusters[use], False)
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(dataset=dataset, budget=budget, seeds=list(SEEDS), modes=list(ARMS),
                run_sha256=digest, labels_sha256=hashlib.sha256(label_bytes).hexdigest(),
                frozen_hybrid=EXTRA, scale="0–100 points",
                metrics=dict(complete=f"any eligible reference fully retrieved at {budget}",
                             complete5="any eligible reference fully retrieved at 5",
                             f1=f"union F1@{budget}", recall=f"union Recall@{budget}",
                             ndcg="union nDCG@10"),
                bootstrap=dict(draws=REPEATS, seed=RNG_SEED, confidence=0.95,
                               cluster="first decomposition component" if musique else "paper",
                               direction="hybrid minus comparator", exploratory=True,
                               method="Paired percentile, resample clusters and fitted seeds independently",
                               sensitivity="MuSiQue query intervals resample questions and seeds",
                               units="better/tied/worse count question-seed pairs. wins counts seeds."),
                **report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.resolve() == args.run.resolve():
        cli.error("Choose a separate JSON output file")
    try:
        report = analyze(args.run)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(report["dataset"], report["counts"])
        print("hybrid", report["means"]["hybrid"])
        print("hybrid minus self", report["contrasts"]["self"].get("complete"))
    except (ValueError, TypeError, KeyError, OSError, BadZipFile) as error:
        raise SystemExit(f"FAIL: {error}") from error
