"""Synthetic hierarchy retrieval diagnostic, independent of any trained model.

Each paragraph combines independent Gaussian section and subsection effects
with its own noise. Shared effects deliberately favor geometric retrieval.
Group IDs define relevance only. Positions serve as a separate baseline.

H0 uses the Vietoris-Rips filtration on Euclidean distances. Vertices enter
at zero and an edge enters at its length. A component dies at each successful
merge. Pairwise merge times retain which paragraphs connect, information
lost in the unlabeled persistence barcode. This is equivalent to single
linkage and can fail when short edges bridge groups. It tests neither higher
homology nor learned text representations. Use small sizes, since the full
distance matrix takes quadratic space and sorting all edges adds log cost.
"""

import argparse
import json

import numpy as np


def h0_merges(distances):
    """Return pairwise first-connection scales and sorted finite H0 deaths.

    The one essential component is omitted. Zero-length merges are retained.
    """
    d = np.asarray(distances, dtype=float)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or not len(d):
        raise ValueError("expected a nonempty square distance matrix")
    if (not np.isfinite(d).all() or (d < 0).any()
            or not np.array_equal(d, d.T) or d.diagonal().any()):
        raise ValueError("expected symmetric nonnegative distances with a zero diagonal")

    n = len(d)
    component = np.arange(n)
    connected = np.zeros_like(d)
    deaths = []
    i, j = np.triu_indices(n, 1)
    for edge in np.argsort(d[i, j]):
        u, v = i[edge], j[edge]
        left, right = component[u], component[v]
        if left == right:
            continue
        # Kruskal's algorithm. Every cross-component pair connects now.
        a, b = component == left, component == right
        connected[np.ix_(a, b)] = connected[np.ix_(b, a)] = d[u, v]
        deaths.append(d[u, v])
        component[b] = left
        if len(deaths) == n - 1:
            break
    return connected, np.asarray(deaths)


def peer_recall(distances, labels, k):
    """Mean recall@k over paragraph queries with uniform tie breaking in expectation."""
    d = np.array(distances, dtype=float, copy=True)
    labels = np.asarray(labels)
    if d.shape != (len(labels), len(labels)) or not 1 <= k < len(labels):
        raise ValueError("incompatible distance, label or retrieval dimensions")
    relevant = labels[:, None] == labels[None, :]
    np.fill_diagonal(relevant, False)
    if not relevant.any(axis=1).all():
        raise ValueError("every query must have a relevant peer")
    np.fill_diagonal(d, np.inf)
    cutoff = np.partition(d, k - 1, axis=1)[:, k - 1, None]
    better, tied = d < cutoff, d == cutoff
    slots = k - better.sum(axis=1)
    expected_hits = (better & relevant).sum(axis=1)
    expected_hits = expected_hits + slots * (tied & relevant).sum(axis=1) / tied.sum(axis=1)
    return float(np.mean(expected_hits / relevant.sum(axis=1)))


def _trial(n, seed, trial):
    rng = np.random.default_rng([seed, n, trial])
    sections = rng.normal(size=(n // 8, 16))
    subsections = rng.normal(size=(n // 4, 16))
    x = (np.repeat(sections, 8, axis=0) + np.repeat(subsections, 4, axis=0)
         + rng.normal(size=(n, 16)))
    distance = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    merge, deaths = h0_merges(distance)
    index = np.arange(n)
    position = np.abs(index[:, None] - index)
    order, null = rng.permutation(n), rng.permutation(n)
    shuffled = np.ix_(order, order)
    scores = {}
    for target, width in (("subsection", 4), ("section", 8)):
        labels = index // width
        k = width - 1
        scores[target] = {}
        for name, d in (("adjacent", position), ("euclidean", distance), ("h0_merge", merge)):
            # Move vectors and labels together, then reassign paragraph positions.
            shuffled_d = position if name == "adjacent" else d[shuffled]
            scores[target][name] = peer_recall(d, labels, k)
            scores[target][name + "_shuffled_order"] = peer_recall(shuffled_d, labels[order], k)
            scores[target][name + "_shuffled_labels"] = peer_recall(d, labels[null], k)
    return scores, float(np.median(deaths))


def diagnose(sizes, trials=5, seed=42):
    if trials < 1 or seed < 0 or not sizes or any(n < 16 or n % 8 for n in sizes):
        raise ValueError("use positive trials, nonnegative seed and sizes divisible by 8, at least 16")
    rows = []
    for n in sizes:
        runs = [_trial(n, seed, trial) for trial in range(trials)]
        for target, k in (("subsection", 3), ("section", 7)):
            metrics = [scores[target] for scores, _ in runs]
            rows.append({
                "paragraphs": n, "target": target, "k": k,
                "random_expected": k / (n - 1),
                "recall_mean": {name: float(np.mean([m[name] for m in metrics]))
                                for name in metrics[0]},
                "mean_median_finite_h0_death": float(np.mean([d for _, d in runs])),
            })
    return {
        "scope": "Synthetic grouped Gaussian vectors, no trained model or text.",
        "metric": "Mean recall@k of other group members, averaging uniformly over cutoff ties.",
        "filtration": "Euclidean Vietoris-Rips H0, edge length threshold, first connection ranking.",
        "seed": seed, "trials": trials, "dimensions": 16, "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sizes", nargs="+", type=int, default=[32, 64],
                        help="paragraph counts divisible by 8, at least 16 each")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    try:
        result = diagnose(args.sizes, args.trials, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
