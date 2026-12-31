"""CPU replay of trained global and question-level temperature controls.

python retrieval/verify_h11.py --folder NEW --old OLD --out audit.json --threads 2

NEW and OLD are extracted H11 and H10 checkpoint exports for one dataset.
Checks exact graph, split and vector alignment and compares shared reader
outcomes. Reconstructs every fitted control's routing in NumPy float64
using exported inputs and the checkpoint's base and bounded edge scores.
No downloads, training, re-encoding, tree fitting or reader inference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from h11_model import ranker
import verify_h10 as prior
from verify_h9 import (ENCODERS, SEEDS, ROUTE_TOL, SCORE_TOL, arrays, digest,
                       differences, inputs, require)


ARMS = ("global", "question")
PARAMS = {"global": 29506, "question": 29519}
JOBS = [(e, a, s) for e in ENCODERS for s in SEEDS for a in ARMS]
ERRORS = ("max_score_error", "edge_error", "shared_error", "temperature_error",
          "routing_error", "transfer_error", "permuted_score_error", "permuted_tau_error")
FILES = ("holdout.json", "holdout.npz", "scores.npz", "vectors.npz", "ready.json",
         "split.json", "encoders.json", "calls.json", "packed.json", "reader.npz", "reader.json")


def read(folder, key):
    return json.loads((folder / (key + ".json")).read_bytes())


def check_scores(scores, reference, valid):
    for key in ("seeds", "lengths", "cluster", "clean", "y", "trees", "yesno"):
        require(np.array_equal(scores[key], reference[key]), "Changed " + key)
    for e in ENCODERS:
        for a in ARMS:
            key = e + "_" + a
            grid = scores[key]
            require(grid.shape == (len(SEEDS), *valid.shape)
                    and np.isfinite(grid[:, valid]).all(), "Invalid predictions for " + key)
    qa = scores["qa"]
    require(qa.shape == (len(JOBS)+2, len(valid), 2) and np.isfinite(qa).all()
            and ((0 <= qa) & (qa <= 100)).all() and np.isin(qa[..., 0], [0, 100]).all(),
            "Invalid QA outcomes")


def reader_pairs(scores, labels, valid):
    """Resolve the trained models' stable top two back to unpermuted offsets."""
    order = np.full(valid.shape, -1, int)
    for i, row in enumerate(labels):
        order[i, :row["n"]] = row["order"]
    selected = []
    for enc, arm, seed in JOBS:
        raw = scores[enc + "_" + arm][SEEDS.index(seed)]
        idx = np.argsort(-np.where(valid, raw, -np.inf), kind="stable")[:, :2]
        selected.append(np.take_along_axis(order, idx, 1))
    tree = np.argsort(-np.where(valid, scores["trees"], -np.inf), kind="stable")[:, :2]
    selected.append(np.take_along_axis(order, tree, 1))
    selected.append(order[scores["y"].astype(bool)].reshape(-1, 2))
    return np.stack(selected)


def check_reader(folder, scores, pairs):
    reader = arrays(folder / "reader.npz")
    report = prior.check_reader(scores, pairs, reader, read(folder, "packed"))
    spec = read(folder, "reader")
    require(report["order_verified"] and spec["methods"] == len(pairs)
            and spec["questions"] == pairs.shape[1] and spec["yesno"] == scores["yesno"].sum()
            and spec["unique"] == report["unique_reader_requests"]
            and 0 <= spec["truncated"] <= spec["unique"], "Reader metadata differs")
    report["truncated"] = spec["truncated"]
    return report


def overlap(new_pairs, new_qa, old_pairs, old_qa):
    """Match by question index and ordered source offsets, even across arms."""
    require(np.array_equal(new_pairs[-2:], old_pairs[-2:]), "Trees or gold input changed")

    def keys(p):
        require(np.all((0 <= p) & (p < 10)), "Invalid paragraph index")
        return 100 * np.arange(p.shape[1])[None, :] + 10 * p[..., 0] + p[..., 1]

    current, previous = keys(new_pairs), keys(old_pairs)
    _, new_idx, old_idx = np.intersect1d(current, previous, return_indices=True)
    diff = new_qa.reshape(-1, 2)[new_idx].astype(float) - old_qa.reshape(-1, 2)[old_idx]
    common = np.isin(current, previous)
    changed = np.isin(current, current.ravel()[new_idx[(diff != 0).any(axis=1)]])
    return dict(unique_shared_ordered_inputs=len(new_idx),
                unique_shared_em_changes=int(np.count_nonzero(diff[:, 0])),
                unique_shared_f1_changes=int(np.count_nonzero(diff[:, 1])),
                max_abs_f1_change=float(np.abs(diff[:, 1]).max()),
                control_requests=int(current[:-2].size),
                shared_control_requests=int(common[:-2].sum()),
                changed_control_requests=int(changed[:-2].sum()),
                tree_changes=int(changed[-2].sum()), gold_changes=int(changed[-1].sum()))


def compare_inputs(folder, old):
    """Verify split and feature identity with the archived source comparison."""
    labels = read(folder, "holdout")
    graph = arrays(folder / "holdout.npz")
    scores = arrays(folder / "scores.npz")
    ref = arrays(old / "scores.npz")
    require(labels == read(old, "holdout"), "Question IDs, ordering or labels differ")
    old_graph = arrays(old / "holdout.npz")
    require(graph.keys() == old_graph.keys() and all(
        np.array_equal(graph[k], old_graph[k]) for k in graph), "Graph arrays differ")
    valid = prior.validate(labels, graph, ref)
    check_scores(scores, ref, valid)
    ready, original = read(folder, "ready"), read(old, "ready")
    ds = ready["dataset"]
    require(ds in ("wiki", "hotpot") and ready["questions"] == len(valid)
            and tuple(ready["seeds"]) == SEEDS and [tuple(j) for j in ready["jobs"]] == JOBS
            and [tuple(j) for j in original["jobs"]] == prior.JOBS, "Invalid schedule or dataset")
    for key in ("dataset", "train", "questions", "mini", "revision", "seeds"):
        require(ready[key] == original[key], "Changed ready field " + key)
    require(ready.get("protocol") == "H11" and all(
        ready["source"].get(k) == v for k, v in original["source"].items()),
        "Original run source code or protocol changed")
    require(read(folder, "encoders") == read(old, "encoders"), "Encoder metadata differs")
    split, original_split = read(folder, "split"), read(old, "split")
    require(all(split.get(k) == v for k, v in original_split.items()
                if k not in ("versions", "targets_sha256")), "Split metadata differs")
    require(split["train"]["questions"] == ready["train"]
            and split["holdout_vs_train"]["unseen_pools"] == int(scores["clean"].sum()),
            "Training count or overlap mismatch")
    details = read(folder, "reader")
    previous = read(old, "reader")
    for key in ("model", "revision", "sha256", "width", "max_span", "metrics", "units",
                "input", "decoding"):
        require(details[key] == previous[key], "Changed reader field " + key)
    pairs, old_pairs = reader_pairs(scores, labels, valid), prior.reader_pairs(ref, labels, valid)
    reader = check_reader(folder, scores, pairs)
    check_reader(old, ref, old_pairs)
    reader["overlap_with_h10"] = overlap(pairs, scores["qa"], old_pairs, ref["qa"])
    return ds, graph, scores, valid, reader


def reference_temperature(net, arm, x, mask, rel):
    """One independently calculated temperature per question."""
    if arm == "global":
        raw = np.repeat(float(net.log_scale.detach().item()), len(x))
    else:
        require(arm == "question", "Unrecognized control")
        feats = np.concatenate((x, np.clip(rel, -8., 0.)[..., None]/4.), axis=2)
        means = np.where(mask[..., None], feats, 0.).sum(axis=1) / mask.sum(1)[:, None]
        w = net.temp_head.weight.detach().numpy()[0].astype(float)
        raw = means @ w + float(net.temp_head.bias.detach().item())
    return np.exp(np.log(4.) * np.tanh(raw))


def independent(net, arm, out, args):
    """Rebuild the dense source-to-destination probabilities in NumPy."""
    x, mask, dest = (args[i].numpy() for i in (0, 3, 5))
    base = out["base"].numpy().astype(float)
    live = dest >= 0
    require(np.array_equal(live, out["live"].numpy())
            and np.array_equal(dest[..., :3], out["read_edges"].numpy()), "Edge masks differ")
    b, i, k = np.where(live)
    j = dest[b, i, k]
    raw = out["bounded"].numpy()[live].astype(float)
    prob = out["weights"].numpy().astype(float)
    logits = out["edge_logits"].numpy().astype(float)
    shared = out["shared"].numpy().astype(float)
    require((np.abs(raw) <= 3.).all() and not prob[~live].any()
            and np.isfinite(prob).all() and (prob[live] > 0.).all(), "Invalid edge values")
    rel = base - np.where(mask, base, -np.inf).max(1, keepdims=True)
    mass = np.exp(np.where(mask, rel, -np.inf))
    mass /= mass.sum(1, keepdims=True)
    dense = np.full((*mask.shape, mask.shape[1]), -np.inf)
    dense[b, i, j] = raw
    den = np.where(np.isfinite(dense), mass[..., None], 0.).sum(1)
    num = (np.where(np.isfinite(dense), dense, 0.) * mass[..., None]).sum(1)
    pooled = np.divide(num, den, out=np.zeros_like(num), where=den > 0.)
    tau = reference_temperature(net, arm, x, mask, rel)
    observed = out["temperature"].numpy().astype(float)
    require(observed.shape == mask.shape and ((.25 <= observed) & (observed <= 4.)).all()
            and (observed[~mask] == 1.).all()
            and np.all((observed == observed[:, :1]) | ~mask), "Not one scale per question")
    for value in (shared, logits):
        table = np.zeros_like(base)
        table[b, j] = value[live]
        require(np.array_equal(table[b, j], value[live]), "Inconsistent destination values")
    pairs = prior._check_order(shared, logits, prob, live)
    dense[b, i, j] = pooled[b, j] / tau[b]
    exp = np.exp(dense)
    total = exp.sum(-1, keepdims=True)
    routes = np.divide(exp, total, out=np.zeros_like(exp), where=total > 0.)
    received = (mass[..., None] * routes).sum(1)
    require(np.allclose(received.sum(1), 1., rtol=0., atol=1e-10), "Lost mass")
    rebuilt = base + np.log1p(mask.sum(1, keepdims=True) * received)
    stats = dict(shared_error=float(np.max(np.abs(shared[live]-pooled[b, j]))),
                 edge_error=float(np.max(np.abs(logits[live]-dense[b, i, j]))),
                 temperature_error=float(np.max(np.abs(observed[:, 0]-tau))),
                 routing_error=float(np.max(np.abs(prob[live]-routes[b, i, j]))),
                 transfer_error=float(np.max(np.abs(out["logits"].numpy()[mask]-rebuilt[mask]))),
                 neighbor_pairs=pairs)
    require(all(np.isfinite(v) for v in stats.values()), "Nonfinite diagnostic")
    return stats


def reversed_inputs(args):
    """Reverse the live vertices and relabel every edge, leaving padding fixed."""
    x, q, p, mask, topic, dest, attrs = args
    row = torch.arange(len(mask))[:, None]
    col = torch.arange(mask.shape[1])[None, :]
    order = torch.where(mask, mask.sum(1, keepdim=True)-1-col, col)

    def remap(edges):
        permuted = edges[row, order]
        return torch.where(permuted >= 0, order[row[..., None], permuted.clamp_min(0)], -1)

    return (x[row, order], q, p[row, order], mask, remap(topic), remap(dest),
            attrs[row, order]), order


def permutation_check(net, args, out):
    """Compare a fixed subset with the vertices relabeled in reverse order."""
    permuted, order = reversed_inputs(args)
    moved = net(*permuted)
    row = torch.arange(len(order))[:, None]
    live = args[3]

    def error(key):
        return float((moved[key][row, order][live] - out[key][live]).abs().max().item())

    return dict(permuted_score_error=error("logits"), permuted_tau_error=error("temperature"),
                permuted_questions=len(order))


def load_fit(folder, scores, enc, arm, seed):
    key = enc + "_" + arm
    path = folder / "checkpoints" / f"{key}_{seed}.safetensors"
    meta = json.loads(path.with_suffix(".json").read_bytes())
    pred = path.with_suffix(".npy")
    reference = scores[key][SEEDS.index(seed)]
    require((meta["encoder"], meta["arm"], meta["seed"]) == (enc, arm, seed)
            and meta["parameters"] == PARAMS[arm] and len(meta["losses"]) == 6
            and np.isfinite(meta["losses"]).all() and 0 < meta["sender_change"] < np.inf
            and meta["checkpoint"] == digest(path) and meta["scores"] == digest(pred)
            and np.array_equal(np.load(pred, allow_pickle=False), reference),
            "Inconsistent checkpoint or scores for " + key)
    net = ranker(384, arm).eval()
    net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    require(sum(p.numel() for p in net.parameters()) == PARAMS[arm]
            and all(torch.isfinite(p).all() for p in net.parameters()), "Invalid parameters")
    head = net.log_scale if arm == "global" else net.temp_head.weight
    require(head.detach().abs().sum().item() > 0., "Untrained scale")
    trajectory = np.asarray(meta["epoch_head"], dtype=float)
    geometric = float(meta["train_geometric_tau"])
    require(trajectory.shape == ((6,) if arm == "global" else (6, 2))
            and np.isfinite(trajectory).all() and .25 <= geometric <= 4.,
            "Invalid fitted head history")
    if arm == "global":
        final = np.exp(np.log(4.) * np.tanh(float(head.detach().item())))
        require(np.allclose([geometric, trajectory[-1]], final, atol=1e-6, rtol=0.),
                "Stored global temperature differs from checkpoint")
    else:
        final = [net.temp_head.bias.detach().item(), head.detach().norm().item()]
        require(np.allclose(trajectory[-1], final, atol=1e-6, rtol=1e-6),
                "Stored question head differs from checkpoint")
    record = dict(method=key, arm=arm, seed=seed, parameters=PARAMS[arm], epochs=6,
                  train_geometric_tau=geometric, epoch_head=trajectory.tolist(),
                  weights_sha256=meta["checkpoint"], scores_sha256=meta["scores"])
    return net, record, reference, np.full(reference.shape, np.nan, np.float32), np.empty(len(reference))


def temperature_stats(tau, arm):
    require(np.isfinite(tau).all() and ((tau >= .25) & (tau <= 4.)).all(), "Invalid scale")
    distinct = len(np.unique(tau))
    require(distinct == 1 if arm == "global" else distinct > 1, "Wrong between-question variation")
    return dict(tau_min=float(tau.min()), tau_max=float(tau.max()), tau_mean=float(tau.mean()),
                tau_sd=float(tau.std()), distinct_scales=distinct)


@torch.inference_mode()
def replay(folder, graph, scores, valid, enc, vectors):
    jobs = [load_fit(folder, scores, e, a, s) for e, a, s in JOBS if e == enc]
    for sl, args in inputs(graph, vectors, valid):
        for net, record, _, cpu, tau in jobs:
            out = net(*args)
            cpu[sl] = out["logits"].numpy()
            tau[sl] = out["temperature"][:, 0].numpy()
            if sl.start == 0:
                record.update(permutation_check(net, args, out))
            checks = independent(net, record["arm"], out, args)
            for k, value in checks.items():
                if k == "neighbor_pairs":
                    record[k] = record.get(k, 0) + value
                else:
                    record[k] = max(record.get(k, 0.), value)
    for _, record, saved, cpu, tau in jobs:
        record.update(differences(saved, cpu, valid, scores["y"]))
        record.update(temperature_stats(tau, record["arm"]))
        yield record


def vector_check(table, other):
    require(table.shape == other.shape and table.dtype == other.dtype
            and np.isfinite(other).all(), "Incompatible embedding tables")
    rows, err = 0, 0.
    for i in range(0, len(table), 2048):
        x, y = table[i:i+2048], other[i:i+2048]
        rows += int((x != y).any(axis=1).sum())
        err = max(err, float(np.max(np.abs(x.astype(float)-y))))
    return dict(rows=len(table), changed_rows=rows, max_abs_error=err, exact=rows == 0)


def vector_path(folder, old):
    """A compact export omits vectors only on an exact NPZ digest match."""
    path = folder / "vectors.npz"
    if (folder / "reuse.json").exists():
        reuse = read(folder, "reuse")
        require(reuse == {"vectors.npz": digest(old / "vectors.npz")}, "Bad vector reuse digest")
        if not path.is_file():
            return old / "vectors.npz"
        require(digest(path) == reuse["vectors.npz"], "Incorrect rehydrated vectors")
    require(path.is_file(), "Missing vectors or reuse record")
    return path


def verify(folder, old):
    ds, graph, scores, valid, reader = compare_inputs(folder, old)
    vectors = vector_path(folder, old)
    hashes = {name: digest(vectors if name == "vectors.npz" else folder / name) for name in FILES}
    if (folder / "reuse.json").exists():
        hashes["reuse.json"] = digest(folder / "reuse.json")
    old_hashes = {name: digest(old / name) for name in FILES}
    fits, comparisons = [], {}
    with np.load(vectors, allow_pickle=False) as new, \
            np.load(old / "vectors.npz", allow_pickle=False) as previous:
        ids = new["ids"]
        require(np.array_equal(ids, previous["ids"]), "Changed embedding IDs")
        compact_graph = prior.compact(graph, ids)
        for enc in ENCODERS:
            table = new[enc]
            require(len(table) == len(ids), "Unexpected number of embeddings")
            comparisons[enc] = vector_check(table, previous[enc])
            fits.extend(replay(folder, compact_graph, scores, valid, enc, table))
            del table
    require(len(fits) == len({r["weights_sha256"] for r in fits}) == len(JOBS),
            "Missing or repeated fit")
    errors = {k: max(r[k] for r in fits) for k in ERRORS}
    limits = {k: SCORE_TOL if k in ("max_score_error", "permuted_score_error") else ROUTE_TOL
              for k in ERRORS}
    ok = all(v <= limits[k] for k, v in errors.items())
    changes = {k: sum(r[k] for r in fits) for k in fits[0] if k.endswith("_changes")}
    temp = {}
    for arm in ARMS:
        scales = [r for r in fits if r["arm"] == arm]
        temp[arm] = dict(min=min(r["tau_min"] for r in scales), max=max(r["tau_max"] for r in scales),
                         mean=float(np.mean([r["tau_mean"] for r in scales])),
                         mean_within_fit_sd=float(np.mean([r["tau_sd"] for r in scales])))
    return dict(dataset=ds, questions=len(valid), candidates=int(valid.sum()), completed=len(fits),
                question_model_pairs=len(valid)*len(fits), input_sha256=hashes,
                h10_input_sha256=old_hashes, exact_graph_and_labels=True,
                reused_vector_digest="reuse.json" in hashes,
                exact_embeddings=all(r["exact"] for r in comparisons.values()),
                embeddings=comparisons, torch=torch.__version__, numpy=np.__version__, device="cpu",
                score_tolerance=SCORE_TOL, routing_tolerance=ROUTE_TOL, within_tolerance=ok,
                maxima=errors, changes=changes, fits=fits, reader=reader, temperature=temp,
                neighbor_pairs_checked=sum(r["neighbor_pairs"] for r in fits),
                permuted_question_model_pairs=sum(r["permuted_questions"] for r in fits),
                scope="CPU checkpoint inference from saved features and vectors. Independent "
                      "double-precision pooling, temperature, routing and transfer. Live vertices "
                      "reversed in the first batch of each fit. Reader alignment and cross-run "
                      "checks compare original saved metrics before any outcome reuse. "
                      "No encoder or reader inference, training or lexical tree fitting.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path, help="Extracted H11 archive")
    parser.add_argument("--old", required=True, type=Path, help="Extracted H10 archive")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    require(args.threads > 0 and args.out.suffix == ".json", "Expected positive threads and JSON path")
    torch.set_num_threads(args.threads)
    result = verify(args.folder, args.old)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(result["question_model_pairs"], "question-model pairs", result["changes"],
          result["maxima"], result["temperature"], result["reader"]["overlap_with_h10"])
    if not result["within_tolerance"] or not result["exact_embeddings"]:
        raise SystemExit("Numerical discrepancy or changed embeddings. Inspect the audit.")
