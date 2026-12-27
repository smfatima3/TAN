"""Compare H9 and H10 HotpotQA refits on their shared questions and seeds.

Run python retrieval/check_refits.py from the combined reviewer folder or set
--previous H9_FOLDER --current H10_FOLDER --out REPORT.json. Never
interpret these as two independent question samples. Rank by descending score
with stable input-order ties. Report only aggregate outcomes and checksums.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


HERE = Path.cwd()
SEEDS = [42, 73, 101, 151, 211]
ENCODERS = ("mini", "bge")
NAMES = ("trees",) + tuple(e + "_" + a for e in ENCODERS for a in ("tan", "weighted"))
FIELDS = ("complete2", "complete4", "recall2", "recall4", "mrr")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(test, msg):
    if not test:
        raise ValueError(msg)


def provenance(previous, current):
    old = read(previous/"provenance.json")
    audit = read(previous/"audit.json")
    checks = {"h9_scores_digest": audit["input_sha256"]["scores.npz"] == digest(previous/"scores.npz")}
    for name in ("holdout.json", "holdout.npz"):
        if (current/name).is_file():
            checks[name] = digest(current/name) == audit["input_sha256"][name]
    if (current/"split.json").is_file():
        new = read(current/"split.json")
        for key in old["split"]:
            checks["split." + key] = old["split"][key] == new.get(key)
    if (current/"ready.json").is_file():
        run = read(current/"ready.json")
        for k in ("revision", "mini", "torch"):
            checks["ready." + k] = old["source"][k] == run.get(k)
        for k, v in old["source"]["source"].items():
            checks["source." + k] = run["source"].get(k) == v
    if (current/"encoders.json").is_file():
        enc = read(current/"encoders.json")
        for k in ("max_tokens", "query_prefix", "tokenizer_blob", "bge"):
            checks["encoders." + k] = old["models"][k] == enc.get(k)
    previous_fits = {(r["method"], r["seed"]): r for r in audit["fits"]}
    identical = {}
    for name in NAMES[1:]:
        count = 0
        for seed in SEEDS:
            path = current/"checkpoints"/f"{name}_{seed}.safetensors"
            if path.exists():
                count += digest(path) == previous_fits[(name, seed)]["weights_sha256"]
        if (current/"checkpoints").exists():
            identical[name] = count
    return dict(checks=checks, different=[k for k, v in checks.items() if not v],
                exact_checkpoint_hash_matches=identical)


def rank(grid, valid, gold):
    require(grid.ndim == 3 and grid.shape[1:] == valid.shape
            and np.isfinite(grid[:, valid]).all(), "Invalid scores")
    order = np.argsort(-np.where(valid, grid.astype(float), -np.inf), axis=-1, kind="stable")
    # Rank the two gold positions individually instead of summing top-K labels.
    inverse = np.argsort(order, axis=-1)
    supports = (1 + inverse[:, gold]).reshape(len(grid), len(gold), 2)
    first, last = supports.min(-1), supports.max(-1)
    return order, 100.*np.stack((last <= 2, last <= 4, (supports <= 2).mean(-1),
                                 (supports <= 4).mean(-1), 1./first), axis=-1)


def bootstrap(diff, cluster, draws=10000):
    """Paired percentile checks with identical sampled seeds and clusters across refits."""
    keys, index, sizes = np.unique(cluster, return_inverse=True, return_counts=True)
    n, s = len(keys), len(SEEDS)
    aggregate = np.zeros((n, s, diff.shape[-1]))
    np.add.at(aggregate, index.reshape(-1), diff.swapaxes(0, 1))
    rng = np.random.default_rng(7411)
    result = np.empty((draws, diff.shape[-1]))
    for j in range(0, draws, 64):
        b = min(draws - j, 64)
        ids = rng.integers(n, size=(b, n))
        seeds = rng.integers(s, size=(b, s))
        counts = np.bincount((ids + np.arange(b)[:, None] * n).ravel(), minlength=n*b).reshape(b, n)
        w = np.bincount((seeds + np.arange(b)[:, None] * s).ravel(), minlength=b*s).reshape(b, s)
        total = (counts.astype(float) @ aggregate.reshape(n, -1)).reshape(b, s, -1)
        result[j:j+b] = np.einsum("bs,bsf->bf", w, total) / (s*(counts @ sizes))[:, None]
    return np.quantile(result, [.00625, .025, .975, .99375], axis=0).T


def compare(a, b):
    matches = {k: np.array_equal(a[k], b[k]) for k in ("lengths", "y", "cluster", "clean", "seeds")}
    require(all(matches.values()), "Row or seed alignment failed for " +
            ", ".join(k for k, same in matches.items() if not same))
    lengths = a["lengths"]
    valid = np.arange(10) < lengths[:, None]
    y = a["y"].astype(bool)
    require(a["seeds"].tolist() == SEEDS and np.all((lengths >= 4) & (lengths <= 10))
            and y.shape == valid.shape and np.array_equal(y, a["y"])
            and not y[~valid].any() and (y.sum(1) == 2).all(), "Bad labels or metadata")
    report = dict(questions=len(y), candidates=int(valid.sum()), clusters=len(np.unique(a["cluster"])),
                  clean=int(a["clean"].sum()), matching_arrays=matches, methods={}, effects={})
    changes = {}
    for name in NAMES:
        nfits = 1 if name == "trees" else len(SEEDS)
        expected = valid.shape if nfits == 1 else (nfits, *valid.shape)
        require(a[name].shape == b[name].shape == expected, "Wrong shape for " + name)
        left, right = [d[name].reshape(nfits, *valid.shape) for d in (a, b)]
        lo, lm = rank(left, valid, y)
        ro, rm = rank(right, valid, y)
        drift = np.abs(left[:, valid].astype(float)-right[:, valid])
        rows = report["methods"][name] = dict(
            question_fits=nfits*len(valid), exact_scores=bool((drift == 0.).all()),
            max_abs_score_change=float(drift.max()), mean_abs_score_change=float(drift.mean()),
            order_changes=int(np.any(lo != ro, axis=-1).sum()),
            h9=dict(zip(FIELDS, lm.mean((0, 1)).tolist())),
            h10=dict(zip(FIELDS, rm.mean((0, 1)).tolist())))
        for col, k in enumerate((2, 4)):
            l, r = lo[..., :k], ro[..., :k]
            rows[f"top{k}_order_changes"] = int(np.any(l != r, axis=-1).sum())
            rows[f"top{k}_set_changes"] = int(np.any(np.sort(l) != np.sort(r), axis=-1).sum())
            rows[f"complete{k}_changes"] = int((lm[..., col] != rm[..., col]).sum())
        changes[name] = np.stack((lm[..., :2], rm[..., :2], rm[..., :2] - lm[..., :2]), axis=-1)
    contrasts = np.stack([changes[e+"_tan"] - changes[e+"_weighted"] for e in ENCODERS], axis=2)
    ci = bootstrap(contrasts.reshape(len(SEEDS), len(y), -1), a["cluster"]).reshape(2, 2, 3, 4)
    for i, e in enumerate(ENCODERS):
        block = report["effects"][e] = {}
        for j, k in enumerate((2, 4)):
            field = block[f"complete{k}"] = {}
            for z, name in enumerate(("h9", "h10", "h10_minus_h9")):
                per_seed = contrasts[:, :, i, j, z].mean(1)
                adj_l, lo, hi, adj_h = ci[i, j, z].tolist()
                field[name] = dict(points=float(per_seed.mean()), paired_seed_points=per_seed.tolist(),
                                   ci95=[lo, hi], ci98_75=[adj_l, adj_h])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=HERE/"h9diag")
    parser.add_argument("--current", type=Path, default=HERE/"h10diag/hotpot")
    parser.add_argument("--out", type=Path, default=HERE/"refits.json")
    args = parser.parse_args()
    prev, curr = args.previous/"scores.npz", args.current/"scores.npz"
    require(args.out.resolve() not in (prev.resolve(), curr.resolve()), "Would overwrite input")
    audit = provenance(args.previous, args.current)
    print("Metadata differences:", audit["different"])
    with np.load(prev, allow_pickle=False) as a, np.load(curr, allow_pickle=False) as b:
        report = compare(a, b)
    report.update(provenance=audit, inputs_sha256=dict(h9=digest(prev), h10=digest(curr)),
                  scope="Same question holdout and five seeds. No independent replication. "
                        "All metrics in percent. Effects are TAN minus Weighted in points. "
                        "10,000 paired cluster and seed draws, RNG 7411, percentile intervals. "
                        "Refit comparisons are descriptive, including the wider intervals.")
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(report["questions"], "questions,", report["candidates"], "candidates,", report["clean"],
          "clean. Matching labels, lengths, clusters, clean masks and seeds.")
    for name, r in report["methods"].items():
        print(name, "max drift %.6g" % r["max_abs_score_change"], "rank changes", r["order_changes"],
              "/", r["question_fits"], "top2/4 set changes", r["top2_set_changes"], r["top4_set_changes"],
              "complete changes", r["complete2_changes"], r["complete4_changes"])
    for enc, block in report["effects"].items():
        for field, effect in block.items():
            print(enc, field, "%.3f to %.3f pp" % (effect["h9"]["points"], effect["h10"]["points"]),
                  "change %.3f [%.3f, %.3f]" % (effect["h10_minus_h9"]["points"],
                                                *effect["h10_minus_h9"]["ci95"]))


if __name__ == "__main__":
    main()
