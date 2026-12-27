"""Exploratory MuSiQue-Ans development analysis from two archived score grids.

Run from the extracted supplement with NumPy installed:
python retrieval/support_budget.py --root . --out h8diag/support_budget.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


FILES = {
    "h7diag/musique.npz": "25df0fb647d3a1008840184b4b99b5270707552368503557336ba141a67db775",
    "h8diag/musique.npz": "37feb5bfd8cf3c7ce7c1a2900734ba689ae5a7e556d073157cf647fe43910e7d",
}
SEEDS = [42, 73, 101, 151, 211]
DRAWS, RNG_SEED = 10_000, 7411


def finish(scores, lengths, gold):
    """Rank of the last support. Use the development scorer's tie rule."""
    starts = lengths.cumsum() - lengths
    last = np.empty((len(SEEDS), len(lengths)), dtype=int)
    for size in np.unique(lengths):
        rows = np.flatnonzero(lengths == size)
        ids = starts[rows, None] + np.random.default_rng(42).permutation(size)
        order = np.argsort(-scores[:, ids], axis=-1, kind="stable")
        hits = np.take_along_axis(gold[ids][None], order, axis=-1)
        last[:, rows] = size - hits[..., ::-1].argmax(-1)
    return last


def intervals(delta, clusters):
    """Paired percentile intervals, sharing seed and cluster draws across cutoffs."""
    labels, group, sizes = np.unique(clusters, return_inverse=True, return_counts=True)
    n, s = len(labels), len(SEEDS)
    totals = np.zeros((n, s, delta.shape[-1]))
    np.add.at(totals, group, delta.swapaxes(0, 1))
    rng = np.random.default_rng(RNG_SEED)
    draws = np.empty((DRAWS, delta.shape[-1]))
    for start in range(0, DRAWS, 256):
        b = min(256, DRAWS - start)
        rows = np.arange(b)[:, None]
        q = rng.integers(n, size=(b, n))
        seeds = rng.integers(s, size=(b, s))
        weights = np.bincount((q + rows*n).ravel(), minlength=b*n).reshape(b, n)
        counts = (weights.astype(float) @ totals.reshape(n, -1)).reshape(b, s, -1)
        draws[start:start+b] = counts[rows, seeds].mean(1) / (weights @ sizes)[:, None]
    return np.quantile(draws, [.025, .975], axis=0).T


def analyze(root):
    for name, sha in FILES.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != sha:
            raise ValueError("Unexpected input or ordering in " + name)
    with np.load(root/"h7diag/musique.npz") as tan, np.load(root/"h8diag/musique.npz") as weighted:
        if tan["seeds"].tolist() != SEEDS or weighted["seeds"].tolist() != SEEDS:
            raise ValueError("Unpaired seeds")
        n, gold, clusters = tan["lengths"], tan["gold"], tan["cluster"]
        support = np.add.reduceat(gold, n.cumsum() - n)
        left = finish(tan["learned1"], n, gold)
        right = finish(weighted["weighted"], n, gold)

    results = {}
    for count in (2, 3, 4):
        use = support == count
        budgets = sorted({count, 4})
        a = 100. * (left[:, use, None] <= budgets)
        b = 100. * (right[:, use, None] <= budgets)
        delta = a - b
        names = [f"complete{k}" for k in budgets]
        if count < 4:
            delta = np.concatenate([delta, delta[..., :1] - delta[..., 1:]], axis=-1)
            names.append("effect_at_minimum_minus_effect_at_four")
        ci = intervals(delta, clusters[use])
        block = dict(questions=int(use.sum()), clusters=len(np.unique(clusters[use])))
        for j, name in enumerate(names):
            points = delta[..., j].mean(axis=1)
            block[name] = dict(points=float(points.mean()), ci95=ci[j].tolist(),
                               paired_seed_points=points.tolist(), wins=int((points > 0).sum()))
            if j < len(budgets):
                block[name].update(tan=float(a[..., j].mean()), weighted=float(b[..., j].mean()))
        results[str(count)] = block
    return dict(dataset="MuSiQue-Ans development", seeds=SEEDS, inputs_sha256=FILES,
                analysis="Post hoc. TAN-1 minus Weighted in percentage points. Means are percentages. "
                         "Both cutoffs use the same rankings trained at four slots. Gold support "
                         "counts define analysis subsets only. No refitting or model selection.",
                bootstrap=dict(draws=DRAWS, seed=RNG_SEED,
                               method="Marginal 95% paired percentile intervals. Independently "
                                      "resample first-component clusters and matched seeds within "
                                      "each subset. No multiplicity or development reuse correction."),
                by_support=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.root)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
