"""Post hoc frozen-temperature intervention on two-support H10 pools.

Place beside analyze_h9.py. For offline NumPy replay from scores.npz
and common_tau.npz, run
    python retrieval/common_tau.py --replay DIR --out report.json
Build a replay file directly from an extracted checkpoint export via
    python retrieval/common_tau.py --folder DIR --out report.json --threads 2
The second form adds DIR/common_tau.npz and requires the training packages.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"
import numpy as np

from analyze_h9 import ENCODERS, SEEDS, REPEATS, RNG_SEED, limits, metrics, require


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root, threads):
    import torch
    import verify_h10 as check
    torch.set_num_threads(threads)
    labels = json.loads((root / "holdout.json").read_bytes())
    graph = check.arrays(root / "holdout.npz")
    scores = check.arrays(root / "scores.npz")
    valid = check.validate(labels, graph, scores)
    dest = np.full((*valid.shape, 6), -1, np.int8)
    dest[valid] = graph["edges"]
    shape = (len(ENCODERS), len(SEEDS), *valid.shape)
    base, shared = (np.zeros(shape, np.float32) for _ in range(2))
    tau = np.ones(shape, np.float32)
    with np.load(root / "vectors.npz", allow_pickle=False) as vectors, torch.inference_mode():
        graph = check.compact(graph, vectors["ids"])
        for e, name in enumerate(ENCODERS):
            fits = [check.load_fit(root, scores, name, "temperature", seed)[0] for seed in SEEDS]
            for sl, args in check.inputs(graph, vectors[name], valid):
                edges = dest[sl]
                require(np.array_equal(edges, args[5].numpy()), "Inconsistent edge order")
                b, i, k = np.where(edges >= 0)
                j = edges[b, i, k]
                for s, net in enumerate(fits):
                    out = net(*args)
                    base[e, s, sl] = out["base"].numpy()
                    tau[e, s, sl] = out["temperature"].numpy()
                    logits = out["shared"].numpy()[b, i, k]
                    block = shared[e, s, sl]
                    block[b, j] = logits
                    require(np.array_equal(block[b, j], logits), "Inconsistent destination logits")
    # Only numeric fields, with no question IDs or text. Link exact saved scores.
    np.savez_compressed(root / "common_tau.npz", base=base, tau=tau, shared=shared, dest=dest,
                        scores_digest=np.frombuffer(bytes.fromhex(sha(root / "scores.npz")), np.uint8))


def route(base, shared, tau, edges, mask):
    """Apply both rules in float64 to the same frozen base and shared logits."""
    n = mask.sum(axis=1, keepdims=True)
    b, i, k = np.where(edges >= 0)
    j = edges[b, i, k]
    live = edges >= 0
    centered = np.where(mask, base, -np.inf)
    mass = np.exp(centered - centered.max(1, keepdims=True))
    mass /= mass.sum(1, keepdims=True)
    require((live.any(2) == mask).all(), "Every valid source must transfer")
    logits = np.zeros(edges.shape)
    logits[b, i, k] = shared[b, j]
    # Arithmetic mean of log temperatures across sources including distractors.
    mean = (np.log(tau) * mask).sum(1, keepdims=True) / n
    pooled = np.exp(mean)
    require(np.allclose(np.log(pooled), mean), "Invalid common temperature")
    for t in (tau, pooled):
        w = np.where(live, np.exp(logits / t[..., None]), 0.)
        den = w.sum(2, keepdims=True)
        w /= np.where(den > 0., den, 1.)
        recv = np.zeros_like(mass)
        np.add.at(recv, (b, j), mass[b, i] * w[b, i, k])
        require(np.allclose(recv.sum(1), 1., rtol=0., atol=1e-10), "Unconserved mass")
        yield base + np.log1p(n * recv)


def replay(root):
    with np.load(root / "scores.npz", allow_pickle=False) as scores:
        require(np.array_equal(scores["seeds"], SEEDS), "Unexpected seed order")
        y, cluster, lengths = (scores[k] for k in ("y", "cluster", "lengths"))
        saved = np.stack([scores[e + "_temperature"] for e in ENCODERS])
    with np.load(root / "common_tau.npz", allow_pickle=False) as z:
        require(z["scores_digest"].tobytes().hex() == sha(root / "scores.npz"), "Wrong scores")
        base, shared, tau = (z[k].astype(float) for k in ("base", "shared", "tau"))
        edges = z["dest"].astype(int)
    mask = np.arange(10) < lengths[:, None]
    n = len(lengths)
    require(n > 0 and cluster.shape == (n,) and np.all((lengths >= 4) & (lengths <= 10))
            and y.shape == mask.shape and np.isin(y, (0, 1)).all()
            and np.all(y.sum(1) == 2) and not y[~mask].any(), "Invalid labels")
    require(all(a.shape == (len(ENCODERS), len(SEEDS), n, 10)
                and np.isfinite(a[..., mask]).all() for a in (base, shared, tau, saved))
            and np.all((tau >= .25) & (tau <= 4.)) and np.all(tau[..., ~mask] == 1.)
            and np.max(np.abs(shared)) <= 3.00001, "Invalid temperature model outputs")
    sorted_edges = np.sort(edges, axis=2)
    require(edges.shape == (n, 10, 6) and ((edges >= -1) & (edges < lengths[:, None, None])).all()
            and (edges != np.arange(10)[None, :, None]).all()
            and not ((np.diff(sorted_edges, axis=2) == 0) & (sorted_edges[:, :, 1:] >= 0)).any()
            and np.array_equal((edges >= 0).sum(2), mask * np.minimum(lengths[:, None]-1, 6)),
            "Invalid directed graph")
    results, delta = {}, []
    for e, enc in enumerate(ENCODERS):
        a, b = (np.stack(v) for v in zip(*(route(base[e,s], shared[e,s], tau[e,s], edges, mask)
                                         for s in range(len(SEEDS)))))
        orig, common, ref = (metrics(x, y, mask)[..., :2] for x in (a, b, saved[e]))
        difference = orig - common
        delta.append(difference)
        err = float(np.abs(a[:, mask] - saved[e][:, mask]).max())
        require(err < .002, "Checkpoint replay drift above score tolerance")
        ra, rb = (np.argsort(-np.where(mask, x, -np.inf), axis=-1, kind="stable")
                  for x in (a, saved[e]))
        rec = results[enc] = dict(max_score_error=err, order_changes=int((ra != rb).any(-1).sum()))
        for j, k in enumerate((2, 4)):
            d = difference[..., j]
            rec[f"complete{k}"] = dict(
                original=float(orig[..., j].mean()), common=float(common[..., j].mean()),
                saved=float(ref[..., j].mean()), points=float(d.mean()),
                paired_seed_points=d.mean(1).tolist(), better=int((d > 0).sum()), worse=int((d < 0).sum()),
                saved_vs_original_changes=int((ref[..., j] != orig[..., j]).sum()),
                saved_vs_original_set_changes=int(
                    (np.sort(ra[..., :k], axis=-1) != np.sort(rb[..., :k], axis=-1)).any(-1).sum()))
    _, low, high, _ = limits(np.stack(delta, axis=2), cluster)
    for e, enc in enumerate(ENCODERS):
        for j, k in enumerate((2, 4)):
            results[enc][f"complete{k}"].update(low=float(low[e,j]), high=float(high[e,j]))
    return dict(questions=n, clusters=len(np.unique(cluster)), seeds=list(SEEDS),
                method="Post hoc, no retraining. Subtract complete retrieval with one geometric "
                       "mean temperature per question from retrieval with learned temperatures "
                       "per source in the same frozen model. Both use float64 routing. Percent "
                       "scores and percentage-point differences. Agreement counts compare the "
                       "CPU original rule with archived rankings over all question-seed pairs.",
                bootstrap=dict(draws=REPEATS, seed=RNG_SEED, confidence=.95,
                               method="Marginal percentile intervals, paired normalized question "
                                      "clusters and training seeds. No multiplicity correction."),
                scores_sha256=sha(root / "scores.npz"), inputs_sha256=sha(root / "common_tau.npz"),
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--folder", type=Path)
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    root = args.folder or args.replay
    require(args.out.suffix == ".json" and args.threads > 0, "Expected .json output and positive threads")
    if args.folder:
        build(root, args.threads)
    report = replay(root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps(report["results"], indent=2))
