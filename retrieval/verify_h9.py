"""CPU checkpoint replay on the privately archived HotpotQA holdout.

python retrieval/verify_h9.py --folder extracted --out audit.json --threads 2

Uses only the model definitions from the study. Rebuild features and batches
independently, then recompute routing and transfer with NumPy in float64.
Verifies agreement given the stored graph and embeddings. Does not re-encode
the original text, repeat training or refit any of the external comparators.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from h5_model import Ranker
from h8_run import Weighted


SEEDS = (42, 73, 101, 151, 211)
ENCODERS = ("mini", "bge")
ARMS = ("tan", "weighted")
FIXED = ("trees", "ce", "adapted")
SCORE_TOL = 2e-3  # As in the H6 verification.
ROUTE_TOL = 2e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def validate(labels, graph, scores):
    """Check the flattened graph, ordered reference labels and padded targets."""
    n = len(labels)
    lengths = graph["lengths"]
    require(n > 0 and lengths.shape == (n,) and lengths.dtype.kind in "iu"
            and np.all((4 <= lengths) & (lengths <= 10))
            and np.array_equal(scores["lengths"], lengths), "Invalid pool lengths")
    valid = np.arange(10) < lengths[:, None]
    count = int(lengths.sum())
    shapes = dict(base=(count, 10), y=(count,), attributes=(count, 6, 12),
                  topic=(count, 3), edges=(count, 6), pi=(count,), qi=(n,))
    for k, shape in shapes.items():
        require(graph[k].shape == shape and np.isfinite(graph[k]).all(), "Invalid " + k)
    for k in ("pi", "qi", "edges", "topic"):
        require(graph[k].dtype.kind in "iu", "Invalid integer index " + k)
    for k in ("pi", "qi"):
        require(graph[k].min() >= 0, "Negative vector index " + k)
    gold = scores["y"]
    require(gold.shape == valid.shape and np.isin(gold, [0, 1]).all()
            and not gold[~valid].any() and np.all(gold.sum(1) == 2)
            and np.array_equal(gold[valid], graph["y"]), "Target alignment")
    for i, row in enumerate(labels):
        supports = np.flatnonzero(gold[i]).tolist()
        require(row["n"] == lengths[i] and row["gold"] == supports
                and row["groups"] == [supports] and not row["singleton"] and row["hops"] == 2
                and sorted(row["order"]) == list(range(lengths[i])), "Label mismatch at row " + str(i))
    require(len({r["qid"] for r in labels}) == n, "Repeated question ID")
    cluster = np.unique([r["cluster"] for r in labels], return_inverse=True)[1].reshape(-1)
    require(np.array_equal(scores["cluster"], cluster), "Cluster order mismatch")
    require(scores["clean"].shape == (n,) and np.isin(scores["clean"], [0, 1]).all(),
            "Invalid candidate overlap mask")
    e = graph["edges"]
    sizes = np.repeat(lengths, lengths)[:, None]
    pos = np.where(valid)[1][:, None]
    ordered = np.sort(e, axis=1)
    require(np.array_equal(e[:, :3], graph["topic"]) and (e[:, :3] >= 0).all()
            and ((e >= -1) & (e < sizes) & (e != pos)).all()
            and not ((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)).any()
            and np.array_equal((e >= 0).sum(1), np.minimum(6, sizes[:, 0] - 1)),
            "Invalid transfer graph")
    require(not graph["base"][:, 4:6].any(), "Position features enabled")
    if "seeds" in scores:
        require(np.array_equal(scores["seeds"], SEEDS), "Unexpected seed order")
    fixed = (*FIXED, "tuned") if "tuned" in scores else FIXED
    for k in [*fixed, *(enc + "_" + arm for enc in ENCODERS for arm in ARMS)]:
        shape = valid.shape if k in fixed else (len(SEEDS), *valid.shape)
        require(scores[k].shape == shape and np.isfinite(scores[k][..., valid]).all(),
                "Invalid predictions for " + k)
    return valid


def inputs(graph, vectors, valid, batch_size=128):
    """Reconstruct inference batches in original row order, with no labels."""
    require(vectors.ndim == 2 and vectors.shape[1] == 384 and vectors.dtype.kind == "f"
            and max(graph["pi"].max(), graph["qi"].max()) < len(vectors),
            "Invalid vector table or references")
    offsets = np.r_[0, graph["lengths"].cumsum()]
    for i in range(0, len(valid), batch_size):
        sl = slice(i, i + batch_size)
        flat = slice(int(offsets[i]), int(offsets[min(i + batch_size, len(valid))]))
        mask = valid[sl]

        def pad(name, fill, dtype):
            a = graph[name][flat]
            padded = np.full((*mask.shape, *a.shape[1:]), fill, dtype)
            padded[mask] = a
            return padded

        q = vectors[graph["qi"][sl]].astype(np.float32)
        p = np.zeros((*mask.shape, 384), np.float32)
        p[mask] = vectors[graph["pi"][flat]]
        for a in (p[mask], q):
            require(np.allclose(np.linalg.norm(a, axis=-1), 1., atol=.002),
                    "Missing, nonfinite or unnormalized embedding")
        cos = (p @ q[:, :, None]).squeeze(-1)
        center = (cos.sum(1) / mask.sum(1)).astype(np.float32)
        x = np.concatenate((pad("base", 0., np.float32), cos[..., None],
                            (cos - center[:, None])[..., None]), axis=-1)
        x[~mask] = 0.
        edges = pad("edges", -1, np.int64)
        attrs = pad("attributes", 0., np.float32)
        row, src, slot = np.where(edges >= 0)
        attrs[row, src, slot, 11] = np.einsum("ij,ij->i", p[row, src], p[row, edges[row, src, slot]])
        yield sl, tuple(map(torch.from_numpy, (x, q, p, mask, pad("topic", -1, np.int64),
                                                edges, attrs)))


def independent(out, edges, mask, weighted):
    """Use a dense source-by-destination matrix to rederive one transfer."""
    base = out["base"].numpy().astype(np.float64)
    mass = np.where(mask, np.exp(base - np.where(mask, base, -np.inf).max(1, keepdims=True)), 0.)
    mass /= mass.sum(1, keepdims=True)
    b, i, s = np.where(edges >= 0)
    j = edges[b, i, s]
    require(np.array_equal(out["live"].numpy(), edges >= 0)
            and np.array_equal(out["read_edges"].numpy(), edges[..., :3]), "Edge masks differ")
    bounded = out["bounded" if weighted else "edge_logits"].numpy()
    require(np.max(np.abs(bounded[b, i, s])) <= 3., "Out-of-bounds sender scores")
    raw = np.full((*mask.shape, mask.shape[1]), np.nan)
    raw[b, i, j] = bounded[b, i, s]
    if weighted:
        w = np.where(np.isfinite(raw), mass[:, :, None], 0.)
        den = w.sum(1)
        num = (w * np.nan_to_num(raw)).sum(1)
        means = np.divide(num, den, out=np.zeros_like(den), where=den > 0)
        raw[b, i, j] = means[b, j]
    exp = np.where(np.isfinite(raw), np.exp(raw), 0.)
    denom = exp.sum(-1, keepdims=True)
    route = np.divide(exp, denom, out=np.zeros_like(exp), where=denom > 0)
    prob = np.zeros_like(edges, dtype=float)
    prob[b, i, s] = route[b, i, j]
    received = (mass[..., None] * route).sum(1)
    require(np.allclose(received.sum(1), 1.), "Transfer lost mass")
    expected = base + np.log1p(mask.sum(1, keepdims=True) * received)
    return dict(edge_error=float(np.max(np.abs(out["edge_logits"].numpy()[b, i, s] - raw[b, i, j]))),
                routing_error=float(np.max(np.abs(out["weights"].numpy() - prob))),
                transfer_error=float(np.max(np.abs(out["logits"].numpy()[mask] - expected[mask]))))


def differences(saved, repeated, valid, gold):
    """Count within-pool changes, set changes and coverage changes separately."""
    err = np.abs(saved[valid].astype(float) - repeated[valid])
    require(np.isfinite(err).all(), "Nonfinite replay")
    ref, cpu = [np.argsort(np.where(valid, -a, np.inf), axis=1, kind="stable")
                for a in (saved, repeated)]
    stats = dict(max_score_error=float(err.max()), mean_score_error=float(err.mean()),
                 order_changes=int((ref != cpu).any(1).sum()))
    for k in (2, 4):
        a, b = (np.sort(rank[:, :k], axis=1) for rank in (ref, cpu))
        success, replay = (np.take_along_axis(gold, pick, axis=1).sum(1) == 2 for pick in (a, b))
        stats[f"top{k}_set_changes"] = int((a != b).any(1).sum())
        stats[f"complete{k}_changes"] = int((success != replay).sum())
        stats[f"complete{k}_saved"] = int(success.sum())
        stats[f"complete{k}_cpu"] = int(replay.sum())
    return stats


@torch.inference_mode()
def replay(folder, graph, scores, valid, enc):
    vectors = np.load(folder / (enc + ".npy"), mmap_mode="r", allow_pickle=False)
    jobs = []
    for arm in ARMS:
        for num, seed in enumerate(SEEDS):
            key = enc + "_" + arm
            path = folder / "checkpoints" / f"{key}_{seed}.safetensors"
            net = (Weighted(384) if arm == "weighted" else Ranker(384, "learned1")).eval()
            net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
            require(sum(p.numel() for p in net.parameters()) == 29505
                    and all(torch.isfinite(p).all() for p in net.parameters()), "Bad checkpoint " + path.name)
            record = dict(method=key, seed=seed, weights_sha256=digest(path))
            if path.with_suffix(".json").exists() or path.with_suffix(".npy").exists():
                meta = json.loads(path.with_suffix(".json").read_bytes())
                pred = path.with_suffix(".npy")
                require((meta["encoder"], meta["arm"], meta["seed"]) == (enc, arm, seed)
                        and meta["parameters"] == 29505 and len(meta["losses"]) == 6
                        and np.isfinite(meta["losses"]).all() and 0 < meta["sender_change"] < np.inf
                        and meta["checkpoint"] == record["weights_sha256"]
                        and meta["scores"] == digest(pred)
                        and np.array_equal(np.load(pred, allow_pickle=False), scores[key][num]),
                        "Inconsistent saved training artifacts for " + path.name)
                record.update(scores_sha256=meta["scores"], parameters=meta["parameters"],
                              epochs=len(meta["losses"]))
            jobs.append((net, record, scores[key][num], np.full(valid.shape, np.nan, np.float32)))
    for sl, args in inputs(graph, vectors, valid):
        for net, record, saved, cpu in jobs:
            out = net(*args)
            cpu[sl] = out["logits"].numpy()
            checks = independent(out, args[-2].numpy(), valid[sl], net.variant == "weighted")
            for k, error in checks.items():
                require(np.isfinite(error), "Invalid routing computation")
                record[k] = max(error, record.get(k, 0.))
    for _, record, saved, cpu in jobs:
        record.update(differences(saved, cpu, valid, scores["y"]))
        yield record


def adapted_replay(folder, scores, valid):
    """Re-evaluate the fitted logistic head conditional on saved pair features."""
    head = arrays(folder / "head.npz")
    hidden = np.load(folder / "hidden_holdout.npy", mmap_mode="r", allow_pickle=False)
    require(hidden.shape == (*valid.shape, 384) and head["coef"].shape == (1, 384)
            and head["intercept"].size == 1, "Invalid adapted head")
    cpu = np.zeros_like(valid, dtype=float)
    for i in range(0, len(valid), 128):
        sl = slice(i, i+128)
        cpu[sl] = np.einsum("ijd,d->ij", hidden[sl].astype(float), head["coef"][0]) + head["intercept"][0]
    row = differences(scores["adapted"], cpu, valid, scores["y"])
    require(row["max_score_error"] < 1e-8, "Adapted logits do not match the saved head")
    return row


def verify(folder):
    labels = json.loads((folder / "holdout.json").read_bytes())
    graph = arrays(folder / "holdout.npz")
    scores = arrays(folder / "scores.npz")
    valid = validate(labels, graph, scores)
    paths = ["holdout.json", "holdout.npz", "scores.npz", "mini.npy", "bge.npy"]
    if (folder / "targets.npz").exists():
        paths.append("targets.npz")
        targets = arrays(folder / "targets.npz")
        require(all(np.array_equal(targets[k], scores[k])
                    for k in ("y", "lengths", "cluster", "clean", "trees")), "Targets changed")
    adapted = None
    if (folder / "head.npz").exists() or (folder / "hidden_holdout.npy").exists():
        paths.extend(("head.npz", "hidden_holdout.npy"))
        adapted = adapted_replay(folder, scores, valid)
    hashes = {name: digest(folder / name) for name in paths}
    if (folder / "split.json").exists():
        hashes["split.json"] = digest(folder / "split.json")
        split = json.loads((folder / "split.json").read_bytes())
        size = split["holdout"]
        require(size["labels_sha256"] == hashes["holdout.json"]
                and size["questions"] == len(valid) and size["candidates"] == valid.sum()
                and size["clusters"] == len(np.unique(scores["cluster"]))
                and split["holdout_vs_train"]["unseen_pools"] == scores["clean"].sum()
                and not any(split["shared_normalized_questions"].values())
                and not any(split["shared_ids"].values()), "Split counts disagree")
        if "targets.npz" in hashes:
            require(split["targets_sha256"] == hashes["targets.npz"], "Target digest mismatch")
    fits = [row for enc in ENCODERS for row in replay(folder, graph, scores, valid, enc)]
    require(len(fits) == len({r["weights_sha256"] for r in fits}) == 20, "Missing or repeated checkpoint")
    changes = {k: sum(r[k] for r in fits) for k in fits[0] if k.endswith("_changes")}
    errors = {k: max(r[k] for r in fits) for k in
              ("max_score_error", "edge_error", "routing_error", "transfer_error")}
    agreement = all(v <= (SCORE_TOL if k == "max_score_error" else ROUTE_TOL)
                    for k, v in errors.items())
    return dict(questions=len(valid), candidates=int(valid.sum()), completed=len(fits),
                question_model_pairs=len(valid)*len(fits), input_sha256=hashes,
                torch=torch.__version__, numpy=np.__version__, device="cpu",
                score_tolerance=SCORE_TOL, routing_tolerance=ROUTE_TOL,
                within_tolerance=agreement, maxima=errors, changes=changes, fits=fits,
                adapted_head=adapted,
                scope="Twenty TAN and Weighted predictors conditional on archived encoder outputs. "
                      "Logistic head replayed when hidden states are present. "
                      "Other comparators checked for shape and finite scores only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    result = verify(args.folder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(result["question_model_pairs"], "question-model pairs", result["changes"], result["maxima"])
    if not result["within_tolerance"]:
        raise SystemExit("Numerical discrepancy exceeds tolerance. Inspect the audit.")
