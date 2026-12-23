"""Offline diagnostic for graph reachability on the pinned validation sets."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from analyze_h4 import POOLS


def coverage(edges, groups, rng, draws=512):
    """Check a simple directed path through one reference, in any order.

    For the random extension, sample three extra outgoing links per source
    uniformly without replacement. Only rows used by a reference are needed.
    The same random graph is used for all alternative sets in a question.
    """
    n = len(edges)
    if edges.shape != (n, 6) or n < 7 or edges.min() < 0 or edges.max() >= n:
        raise ValueError("Expected six valid links per source")
    if (edges == np.arange(n)[:, None]).any() or (np.diff(np.sort(edges, axis=1)) == 0).any():
        raise ValueError("Self or repeated link")
    if any(not (2 <= len(g) <= 4 and len(g) == len(set(g))) for g in groups):
        raise ValueError("Invalid reference")
    nodes = np.unique(np.concatenate(groups))
    if nodes.min() < 0 or nodes.max() >= n:
        raise ValueError("Invalid subset")
    # Draw priorities on all admissible destinations, including distractors.
    choices = rng.random((draws, len(nodes), n))
    ix = np.arange(len(nodes))
    choices[:, ix, nodes] = 2
    choices[:, ix[:, None], edges[nodes, :3]] = 2
    random_links = np.argpartition(choices, 2, axis=2)[:, :, :3]
    fixed = {i: set(edges[i, :3]) for i in nodes}
    extended = {i: set(edges[i]) for i in nodes}
    random_mask = np.zeros(draws, bool)
    exists3 = exists6 = False
    for group in groups:
        for path in permutations(group):
            hops = list(zip(path, path[1:]))
            missing = [(i, j) for i, j in hops if j not in fixed[i]]
            if not missing:
                return True, True, np.ones(draws, bool)
            exists6 |= all(j in extended[i] for i, j in missing)
            ok = np.ones(draws, bool)
            for i, j in missing:
                ok &= np.any(random_links[:, np.searchsorted(nodes, i)] == j, axis=1)
            random_mask |= ok
    return exists3, exists6, random_mask


def report(work):
    seed, draws = 9021, 512
    rng = np.random.default_rng(seed)
    out = dict(seed=seed, draws=draws, results={})
    for ds in ("qasper", "musique"):
        folder = work/ds
        raw = (folder/"validation.json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != POOLS[ds]["labels_sha256"]:
            raise ValueError("Unexpected label order")
        labels = json.loads(raw)
        with np.load(folder/"validation.npz", allow_pickle=False) as z:
            edges, lengths = z["edges"], z["lengths"]
        if [r["n"] for r in labels] != lengths.tolist() or len(edges) != sum(lengths):
            raise ValueError("Alignment")
        groups = {}
        for row, pool in zip(labels, np.split(edges, lengths.cumsum()[:-1]), strict=True):
            if not row["groups"]:
                continue
            values = coverage(pool, row["groups"], rng, draws)
            groups.setdefault("all", []).append(values)
            if ds == "musique":
                groups.setdefault(str(row["hops"]), []).append(values)
        counts = {}
        for name, rows in groups.items():
            a, b, random_rows = zip(*rows)
            replicates = np.sum(random_rows, axis=0)
            counts[name] = dict(queries=len(rows), original=sum(a), extended=sum(b),
                                random_mean=float(replicates.mean()),
                                random_sd=float(replicates.std(ddof=1)))
        edge_hash = hashlib.sha256(edges.astype("<i4").tobytes()).hexdigest()
        out["results"][ds] = dict(counts=counts, labels_sha256=digest, edges_sha256=edge_hash)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    encoded = json.dumps(report(args.work), indent=2, allow_nan=False)
    args.out.write_bytes((encoded+"\n").encode())
    print(encoded)
