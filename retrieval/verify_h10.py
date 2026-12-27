"""Offline CPU audit of an extracted H10 checkpoint export.

python retrieval/verify_h10.py --folder extracted --out audit.json --threads 2

Rebuild the model inputs using only archived features and compact vectors.
The NumPy reference below recomputes the one-step transfer in float64. Only
aggregate diagnostics and file hashes are written to the report.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from analyze_h10 import ARMS, ENCODERS, SEEDS, read_scores
from h10_model import ranker
from verify_h9 import (ROUTE_TOL, SCORE_TOL, arrays, differences, digest, inputs,
                       require)


JOBS = [(e, a, seed) for e in ENCODERS for seed in SEEDS for a in ARMS]
PARAMS = {"tan": 29505, "weighted": 29505, "temperature": 29519}
ERRORS = ("max_score_error", "edge_error", "shared_error", "temperature_error",
          "routing_error", "transfer_error")


def validate(labels, graph, scores):
    """Verify candidate alignment, support labels and live transfer indices."""
    read_scores(scores)
    lengths = scores["lengths"]
    valid = np.arange(10) < lengths[:, None]
    n, count = len(lengths), int(lengths.sum())
    require(len(labels) == n and np.array_equal(graph["lengths"], lengths),
            "Pool sizes differ")
    shapes = dict(base=(count, 10), y=(count,), attributes=(count, 6, 12),
                  topic=(count, 3), edges=(count, 6), pi=(count,), qi=(n,))
    for k, shape in shapes.items():
        require(graph[k].shape == shape and np.isfinite(graph[k]).all(), "Invalid " + k)
    for k in ("pi", "qi", "topic", "edges"):
        require(graph[k].dtype.kind in "iu", "Invalid integer field " + k)
    require(min(graph["pi"].min(), graph["qi"].min()) >= 0, "Negative embedding index")
    require(not graph["base"][:, 4:6].any(), "Unexpected position features")
    require(np.array_equal(scores["y"][valid], graph["y"]), "Mismatched labels")
    for i, row in enumerate(labels):
        gold = np.flatnonzero(scores["y"][i]).tolist()
        require(row["n"] == lengths[i] and row["gold"] == gold and row["groups"] == [gold]
                and not row["singleton"] and row["hops"] == 2
                and sorted(row["order"]) == list(range(lengths[i])), "Misaligned reference")
    cluster = np.unique([r["cluster"] for r in labels], return_inverse=True)[1].reshape(-1)
    require(len({r["qid"] for r in labels}) == n and np.array_equal(cluster, scores["cluster"]),
            "Repeated question IDs or misaligned clusters")
    edges = graph["edges"]
    sizes = np.repeat(lengths, lengths)
    positions = np.where(valid)[1]
    ordered = np.sort(edges, axis=1)
    require(np.array_equal(edges[:, :3], graph["topic"]) and (edges[:, :3] >= 0).all()
            and ((edges >= -1) & (edges < sizes[:, None]) & (edges != positions[:, None])).all()
            and not ((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)).any()
            and np.array_equal((edges >= 0).sum(1), np.minimum(6, sizes - 1)), "Invalid graph")
    return valid


def compact(graph, ids):
    """Remap the original embedding references into the compact export."""
    require(ids.ndim == 1 and ids.dtype.kind in "iu"
            and np.array_equal(ids, np.unique(np.r_[graph["qi"], graph["pi"]])),
            "Incomplete or reordered embedding IDs")
    return dict(graph, qi=np.searchsorted(ids, graph["qi"]), pi=np.searchsorted(ids, graph["pi"]))


def _check_order(shared, edge, prob, live):
    """Test every live neighbor pair, allowing rounding to create only ties."""
    a, b = np.triu_indices(live.shape[-1], k=1)
    both = live[..., a] & live[..., b]
    ref = shared[..., a] - shared[..., b]
    for value in (edge, prob):
        gap = value[..., a] - value[..., b]
        require(not (both & ((ref * gap < 0.) | ((ref == 0.) & (gap != 0.)))).any(),
                "Reversed common order or broken tie")
    return int(both.sum())


def independent(net, arm, out, args):
    """Recompute shared scores, temperature and directed mass in NumPy."""
    x, mask, dest = (args[i].numpy() for i in (0, 3, 5))
    base = out["base"].numpy().astype(float)
    live = dest >= 0
    require(np.array_equal(live, out["live"].numpy())
            and np.array_equal(dest[..., :3], out["read_edges"].numpy()), "Edge masks differ")
    b, i, slot = np.where(live)
    j = dest[b, i, slot]
    native = out["edge_logits"].numpy().astype(float)
    prob = out["weights"].numpy().astype(float)
    require(not prob[~live].any() and np.isfinite(prob).all() and (prob[live] > 0.).all(),
            "Invalid transition probabilities")
    bounded = out["edge_logits" if arm == "tan" else "bounded"].numpy()[live]
    require((np.abs(bounded) <= 3.).all(), "Unbounded sender")
    rel = base - np.where(mask, base, -np.inf).max(1, keepdims=True)
    mass = np.exp(np.where(mask, rel, -np.inf))
    mass /= mass.sum(1, keepdims=True)
    edges = np.full((*mask.shape, mask.shape[1]), -np.inf)
    edges[b, i, j] = bounded
    checks = dict(shared_error=0., temperature_error=0., neighbor_pairs=0)
    if arm != "tan":
        # Columns are destinations. Use the dense support graph to sum over
        # sources independently from H8's flattened scatter implementation.
        den = np.where(np.isfinite(edges), mass[..., None], 0.).sum(1)
        num = (np.where(np.isfinite(edges), edges, 0.) * mass[..., None]).sum(1)
        mean = np.divide(num, den, out=np.zeros_like(num), where=den > 0.)
        shared = out["shared"].numpy().astype(float) if arm == "temperature" else native
        # All incoming slots for each destination must be exactly identical.
        table = np.zeros_like(mask, dtype=float)
        table[b, j] = shared[live]
        require(np.array_equal(table[b, j], shared[live]), "Inconsistent shared scores")
        checks["shared_error"] = float(np.max(np.abs(shared[live] - mean[b, j])))
        checks["neighbor_pairs"] = _check_order(shared, native, prob, live)
        edges[b, i, j] = mean[b, j]
        if arm == "temperature":
            features = np.concatenate((x, rel.clip(-8., 0.)[..., None]/4.), -1)
            weight = net.temp_head.weight.detach().numpy()[0].astype(float)
            bias = float(net.temp_head.bias.detach().item())
            tau = np.exp(np.log(4.) * np.tanh(features @ weight + bias))
            actual = out["temperature"].numpy().astype(float)
            require(actual.shape == mask.shape and ((actual >= .25) & (actual <= 4.)).all()
                    and (actual[~mask] == 1.).all(), "Invalid temperature")
            edges[b, i, j] /= tau[b, i]
            checks.update(temperature_error=float(np.max(np.abs(actual[mask] - tau[mask]))),
                          tau_min=float(actual[mask].min()), tau_max=float(actual[mask].max()),
                          tau_sum=float(actual[mask].sum()))
    exp = np.exp(edges)
    norm = exp.sum(-1, keepdims=True)
    route = np.divide(exp, norm, out=np.zeros_like(exp), where=norm > 0.)
    received = (mass[..., None] * route).sum(1)
    require(np.allclose(received.sum(1), 1., rtol=0., atol=1e-10), "Transfer lost mass")
    expected = base + np.log1p(mask.sum(1, keepdims=True) * received)
    checks.update(edge_error=float(np.max(np.abs(native[live] - edges[b, i, j]))),
                  routing_error=float(np.max(np.abs(prob[live] - route[b, i, j]))),
                  transfer_error=float(np.max(np.abs(out["logits"].numpy()[mask] - expected[mask]))))
    require(all(np.isfinite(v) for v in checks.values()), "Nonfinite numerical diagnostic")
    return checks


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
    if arm == "temperature":
        require(net.temp_head.weight.abs().sum().item() > 0., "Untrained temperature")
    record = dict(method=key, seed=seed, parameters=PARAMS[arm], epochs=6,
                  weights_sha256=meta["checkpoint"], scores_sha256=meta["scores"])
    return net, record, reference, np.full(reference.shape, np.nan, np.float32)


@torch.inference_mode()
def replay(folder, graph, scores, valid, enc, vectors):
    jobs = [load_fit(folder, scores, e, a, s) for e, a, s in JOBS if e == enc]
    for sl, args in inputs(graph, vectors, valid):
        for net, record, _, cpu in jobs:
            out = net(*args)
            cpu[sl] = out["logits"].numpy()
            checks = independent(net, record["method"].split("_", 1)[1], out, args)
            for k, value in checks.items():
                if k in ("neighbor_pairs", "tau_sum"):
                    record[k] = record.get(k, 0) + value
                elif k == "tau_min":
                    record[k] = min(record.get(k, np.inf), value)
                else:
                    record[k] = max(record.get(k, 0.), value)
    for _, record, saved, cpu in jobs:
        record.update(differences(saved, cpu, valid, scores["y"]))
        if "tau_sum" in record:
            record["tau_mean"] = record.pop("tau_sum") / int(valid.sum())
        yield record


def reader_pairs(scores, labels, valid):
    """Resolve the first two stable ranks back to each source context."""
    order = np.full(valid.shape, -1, int)
    for i, row in enumerate(labels):
        order[i, :row["n"]] = row["order"]
    result = []
    for e, a, s in JOBS:
        raw = scores[e + "_" + a][SEEDS.index(s)]
        idx = np.argsort(-np.where(valid, raw, -np.inf), kind="stable")[:, :2]
        result.append(np.take_along_axis(order, idx, 1))
    tree = np.argsort(-np.where(valid, scores["trees"], -np.inf), kind="stable")[:, :2]
    result.append(np.take_along_axis(order, tree, 1))
    result.append(order[scores["y"].astype(bool)].reshape(-1, 2))
    return np.stack(result)


def check_reader(scores, pairs, reader, meta):
    require(np.array_equal(reader["yesno"], scores["yesno"])
            and tuple(meta["shape"]) == pairs.shape, "Reader labels or shape differ")
    code = 10 * pairs[..., 0] + pairs[..., 1]
    idx = np.argsort(code, axis=0, kind="stable")
    equal = np.diff(np.take_along_axis(code, idx, axis=0), axis=0) == 0
    answers = np.take_along_axis(scores["qa"], idx[..., None], axis=0)
    require(np.array_equal(answers[1:][equal], answers[:-1][equal]),
            "Inconsistent QA results on identical ordered inputs")
    unique = int(code.size - equal.sum())
    require(unique == meta["unique"], "Unique reader request count differs")
    direct = "top2" in reader or "pairs" in reader
    if direct:
        observed = reader["top2"] if "top2" in reader else reader["pairs"]
        require(np.array_equal(observed, pairs), "Reader input order differs")
    if "metrics" in reader:
        require(np.array_equal(reader["metrics"], scores["qa"]), "Reader outcomes changed")
    dedup = None
    if "index" in reader or "unique_metrics" in reader:
        index, metrics = reader["index"], reader["unique_metrics"]
        dedup = len(metrics)
        require(metrics.shape == (dedup, 2) and index.shape == code.shape
                and index.dtype.kind in "iu" and np.array_equal(np.unique(index), np.arange(dedup))
                and np.array_equal(metrics[index], scores["qa"]),
                "Inconsistent reader deduplication or QA outcomes")
        ids = np.take_along_axis(index, idx, axis=0)
        require(np.array_equal(ids[1:][equal], ids[:-1][equal]),
                "Identical reader requests have different deduplication keys")
        # Distinct offsets may encode identical candidate text in one question.
        question = np.empty(dedup, int)
        question[index] = np.arange(code.shape[1])[None, :]
        require((question[index] == np.arange(code.shape[1])[None, :]).all(),
                "Reader request reused across questions")
    return dict(requests=int(code.size), unique=unique, unique_reader_requests=dedup,
                order_verified=direct,
                repeated_request_metrics_identical=True)


def verify(folder):
    labels = json.loads((folder / "holdout.json").read_bytes())
    graph = arrays(folder / "holdout.npz")
    scores = arrays(folder / "scores.npz")
    valid = validate(labels, graph, scores)
    files = ["holdout.json", "holdout.npz", "scores.npz", "vectors.npz",
             "ready.json", "split.json", "encoders.json", "calls.json"]
    meta = json.loads((folder / "ready.json").read_bytes())
    split = json.loads((folder / "split.json").read_bytes())
    ds = meta["dataset"]
    require(ds in ("hotpot", "wiki") and meta["questions"] == len(valid)
            and tuple(meta["seeds"]) == SEEDS and [tuple(j) for j in meta["jobs"]] == JOBS,
            "Run metadata differs")
    require(split["holdout_vs_train"]["unseen_pools"] == int(scores["clean"].sum()),
            "Candidate overlap metadata differs")
    size = split["holdout" if ds == "hotpot" else "holdout_graph"]
    require(size["questions"] == len(valid) and size["candidates"] == int(valid.sum()),
            "Sample size differs")
    if ds == "hotpot":
        require(size["labels_sha256"] == digest(folder / "holdout.json")
                and not any(split["shared_ids"].values())
                and not any(split["shared_normalized_questions"].values()), "Split mismatch")
    else:
        require(scores["clean"].all() and all(
            split["overlap"][k] == 0 for k in
            ("ids", "normalized_questions", "normalized_bodies", "normalized_title_body")),
            "Unexpected overlap in disjoint evaluation")
        require(split["test"]["questions"] == len(valid)
                and split["test"]["candidates"] == int(valid.sum()), "Wrong wiki holdout size")
    require(split["train"]["questions"] == meta["train"], "Wrong training count")
    reader = None
    if "qa" in scores:
        files.extend(["reader.json", "reader.npz", "packed.json"])
        with np.load(folder / "reader.npz", allow_pickle=False) as info:
            reader = check_reader(scores, reader_pairs(scores, labels, valid), info,
                                  json.loads((folder / "packed.json").read_bytes()))
        details = json.loads((folder / "reader.json").read_bytes())
        require(details["methods"] == len(JOBS)+2 and details["questions"] == len(valid)
                and details["yesno"] == scores["yesno"].sum()
                and details["unique"] == reader["unique_reader_requests"]
                and 0 <= details["truncated"] <= details["unique"], "Reader metadata differs")
        reader["truncated"] = details["truncated"]
    hashes = {name: digest(folder / name) for name in files}
    with np.load(folder / "vectors.npz", allow_pickle=False) as vectors:
        ids = vectors["ids"]
        compact_graph = compact(graph, ids)
        fits = []
        for enc in ENCODERS:
            table = vectors[enc]
            require(len(table) == len(ids), "Unexpected number of embeddings")
            fits.extend(replay(folder, compact_graph, scores, valid, enc, table))
            del table
    require(len(fits) == len({r["weights_sha256"] for r in fits}) == len(JOBS),
            "Missing or repeated fit")
    errors = {k: max(r[k] for r in fits) for k in ERRORS}
    ok = all(v <= (SCORE_TOL if k == "max_score_error" else ROUTE_TOL)
             for k, v in errors.items())
    changes = {k: sum(r[k] for r in fits) for k in fits[0] if k.endswith("_changes")}
    temp = [r for r in fits if "tau_min" in r]
    return dict(dataset=ds, questions=len(valid), candidates=int(valid.sum()), completed=len(fits),
                question_model_pairs=len(valid)*len(fits), input_sha256=hashes,
                torch=torch.__version__, numpy=np.__version__, device="cpu",
                score_tolerance=SCORE_TOL, routing_tolerance=ROUTE_TOL, within_tolerance=ok,
                maxima=errors, changes=changes, fits=fits, reader=reader,
                temperature=dict(min=min(r["tau_min"] for r in temp),
                                 max=max(r["tau_max"] for r in temp),
                                 mean=float(np.mean([r["tau_mean"] for r in temp])),
                                 neighbor_pairs_checked=sum(r["neighbor_pairs"] for r in temp)),
                scope="Checkpoint inference conditional on the exported graph and embeddings. "
                      "No training, re-encoding, tree refitting or reader inference. "
                      "Reader checks use saved ordered requests and outcomes when available.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    require(args.threads > 0, "Expected a positive thread count")
    torch.set_num_threads(args.threads)
    result = verify(args.folder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(result["question_model_pairs"], "question-model pairs", result["changes"],
          result["maxima"], result["temperature"])
    if not result["within_tolerance"]:
        raise SystemExit("Numerical discrepancy exceeds tolerance. Inspect the audit.")
