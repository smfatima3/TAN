"""Frozen inference diagnostic for H10 Temperature and H11 control exports.

python retrieval/scale_sensitivity_h11.py --folder EXTRACTED --out REPORT.json

Run once per dataset and archive. All fixed scales are reported. The grid
is diagnostic only and must not be used to choose a model on these questions.
The question-conditioned control also uses each checkpoint's training-only
geometric mean scale, when available. No fitting, encoding or reader calls.
"""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import torch

from analyze_h9 import ENCODERS, SEEDS, REPEATS, RNG_SEED, limits, metrics
from common_tau import route
import verify_h10 as prior
from verify_h9 import SCORE_TOL, arrays, differences, digest, inputs, require


GRID = (.25, .30, .40, .50, .75, 1.)
BUDGETS = ("complete2", "complete4")


def intervention_scales(arm, metadata):
    scales = {f"{t:.2f}": t for t in GRID}
    if arm == "question" and "train_geometric_tau" in metadata:
        t = float(metadata["train_geometric_tau"])
        require(.25 <= t <= 4., "Invalid training-only scale")
        scales["training_geometric_mean"] = t
    return scales


def summarize_scales(tau, valid, arm):
    require(tau.shape == valid.shape and valid.ndim == 2 and valid.any(1).all(),
            "Invalid scale mask")
    live = tau[valid].astype(float)
    require(((live >= .25) & (live <= 4.)).all() and (tau[~valid] == 1.).all(),
            "Invalid live or padding scale")
    if arm in ("global", "question"):
        require((tau[valid] == np.broadcast_to(tau[:, :1], valid.shape)[valid]).all(),
                "Shared scale varies among sources")
        unique = len(np.unique(live))
        require(unique == 1 if arm == "global" else unique > 1, "Invalid between-question variation")
    row_log = np.log(tau.astype(float))
    row_log_mean = row_log.sum(axis=1) / valid.sum(1)
    variance = (((row_log - row_log_mean[:, None])**2) * valid).sum(1) / valid.sum(1)
    return dict(min=float(live.min()), max=float(live.max()), mean=float(live.mean()),
                geometric_mean=float(np.exp(row_log_mean.mean())),
                between_question_log_sd=float(row_log_mean.std()),
                within_question_log_rmsd=float(np.sqrt(variance.mean())))


def evaluate_fit(base, shared, tau, edges, valid, gold, saved, arm, metadata):
    """All rules reuse the original node scores, graph and shared destination logits."""
    scales = intervention_scales(arm, metadata)
    stats = summarize_scales(tau, valid, arm)
    base, shared, tau = (np.asarray(x, dtype=np.float64) for x in (base, shared, tau))
    require(np.isfinite(base[valid]).all() and np.isfinite(shared).all()
            and np.max(np.abs(shared)) <= 3.00001, "Invalid base or shared logits")

    def infer(t):
        # The first output uses the supplied scale directly. The unused
        # second output would replace it by a per-question geometric mean.
        return next(route(base, shared, t, edges, valid))

    native = infer(tau)
    agreement = differences(saved, native, valid, gold)
    require(agreement["max_score_error"] <= SCORE_TOL, "Replay drift exceeds tolerance")
    variants = [infer(np.where(valid, t, 1.)) for t in scales.values()]
    scores = metrics(np.stack([native, *variants]), gold, valid)[..., :2]
    record = dict(checkpoint=metadata["checkpoint"], native_tau=stats, agreement=agreement,
                  overrides=scales, native=dict(zip(BUDGETS, scores[0].mean(0).tolist())))
    return record, scores


def summarize(records, values, clusters, repeats=REPEATS):
    """Matched seed and cluster draws for all interventions in the given arm."""
    names = list(records[0]["overrides"])
    require(all(list(r["overrides"]) == names for r in records)
            and values.shape == (len(records), len(names)+1, len(clusters), 2),
            "Inconsistent intervention grid")
    delta = (values[:, 1:] - values[:, :1]).swapaxes(1, 2)
    _, lo, hi, _ = limits(delta, clusters, repeats)
    effects = {}
    for i, name in enumerate(names):
        effects[name] = {}
        for j, key in enumerate(BUDGETS):
            rows = values[:, i+1, :, j].mean(1)
            d = delta[:, :, i, j]
            paired = d.mean(1)
            effects[name][key] = dict(override=float(rows.mean()), points=float(paired.mean()),
                                      low=float(lo[i, j]), high=float(hi[i, j]),
                                      by_seed=rows.tolist(), paired_seed_points=paired.tolist(),
                                      wins=int((paired > 0).sum()), better=int((d > 0).sum()),
                                      worse=int((d < 0).sum()))
    changes = {k:sum(r["agreement"][k] for r in records)
               for k in records[0]["agreement"] if k.endswith("_changes")}
    return dict(native=dict(zip(BUDGETS, values[:, 0].mean((0, 1)).tolist())),
                native_tau_geometric_mean=float(np.exp(np.mean(
                    [np.log(r["native_tau"]["geometric_mean"]) for r in records]))),
                agreement=changes, by_seed=records, override_minus_native=effects)


@torch.inference_mode()
def run_arm(folder, graph, vectors, valid, scores, enc, arm, edges):
    if arm == "temperature":
        verifier = prior
    else:
        import verify_h11 as verifier
    models = [verifier.load_fit(folder, scores, enc, arm, seed)[0] for seed in SEEDS]
    shape = (len(SEEDS), *valid.shape)
    base, shared = (np.zeros(shape, np.float32) for _ in range(2))
    tau = np.ones(shape, np.float32)
    for sl, args in inputs(graph, vectors, valid):
        a = edges[sl]
        require(np.array_equal(a, args[5].numpy()), "Graph replay mismatch")
        b, i, k = np.where(a >= 0)
        j = a[b, i, k]
        for s, net in enumerate(models):
            out = net(*args)
            base[s, sl] = out["base"].numpy()
            tau[s, sl] = out["temperature"].numpy()
            logits = out["shared"].numpy()[b, i, k]
            block = shared[s, sl]
            block[b, j] = logits
            require(np.array_equal(block[b, j], logits), "Shared destination logits differ")
    records, values = [], []
    for s, seed in enumerate(SEEDS):
        meta = json.loads((folder/"checkpoints"/f"{enc}_{arm}_{seed}.json").read_bytes())
        saved = scores[f"{enc}_{arm}"][s]
        record, outcome = evaluate_fit(base[s], shared[s], tau[s], edges, valid, scores["y"],
                                       saved, arm, meta)
        records.append(dict(seed=seed, **record))
        values.append(outcome)
    return summarize(records, np.stack(values), scores["cluster"])


def analyze(folder):
    torch.set_num_threads(1)
    scores = arrays(folder/"scores.npz")
    graph = arrays(folder/"holdout.npz")
    ready = json.loads((folder/"ready.json").read_bytes())
    labels = json.loads((folder/"holdout.json").read_bytes())
    arms = ("temperature",) if "mini_temperature" in scores else ("global", "question")
    valid = np.arange(10) < scores["lengths"][:, None]
    require(ready["dataset"] in ("wiki", "hotpot") and ready["questions"] == len(valid)
            and np.array_equal(scores["seeds"], SEEDS) and np.array_equal(graph["lengths"], scores["lengths"])
            and np.all((scores["lengths"] >= 4) & (scores["lengths"] <= 10))
            and np.array_equal(scores["y"][valid], graph["y"]) and not scores["y"][~valid].any()
            and np.all(scores["y"].sum(1) == 2) and np.isin(scores["y"], [0, 1]).all(),
            "Unexpected cohort, labels or seeds")
    require(len(labels) == len(valid) and all(label["gold"] == np.flatnonzero(y).tolist()
                                              for label, y in zip(labels, scores["y"]))
            and np.array_equal(np.unique([r["cluster"] for r in labels], return_inverse=True)[1].reshape(-1),
                               scores["cluster"]), "Misaligned labels or clusters")
    edges = np.full((*valid.shape, 6), -1, np.int64)
    edges[valid] = graph["edges"]
    require(((edges >= -1) & (edges < scores["lengths"][:, None, None])).all()
            and np.array_equal((edges >= 0).sum(2), valid * np.minimum(scores["lengths"][:, None]-1, 6)),
            "Invalid graph")
    results = {}
    with np.load(folder/"vectors.npz", allow_pickle=False) as z:
        graph = prior.compact(graph, z["ids"])
        for enc in ENCODERS:
            vectors = z[enc]
            for arm in arms:
                results[f"{enc}_{arm}"] = run_arm(folder, graph, vectors, valid, scores, enc, arm, edges)
            del vectors
    return dict(dataset=ready["dataset"], questions=len(valid), clusters=len(np.unique(scores["cluster"])),
                seeds=list(SEEDS), grid=list(GRID), scores_sha256=digest(folder/"scores.npz"),
                method="Exploratory frozen inference, no model selection or retraining. Compute transfer "
                       "in float64 from CPU-extracted logits. Percent complete retrieval. Effects are "
                       "override minus native in percentage points. Where available, the question arm "
                       "also uses one geometric mean training scale per checkpoint. No reader inference.",
                scale_summary="Geometric means weight questions equally, then seeds equally. Arithmetic "
                              "means and extrema summarize live source rows. Log SD uses population "
                              "moments. Within-question RMSD uses equal weight per question.",
                bootstrap=dict(draws=REPEATS, seed=RNG_SEED, confidence=.95,
                               method="Marginal paired percentile intervals. Independently resample "
                                      "training seeds and question clusters. No multiplicity correction."),
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(args.out.suffix == ".json" and not args.out.resolve().is_relative_to(args.folder.resolve()),
            "Use a JSON output path outside the source archive")
    report = analyze(args.folder)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    for name, data in report["results"].items():
        print(name, "mean scale", round(data["native_tau_geometric_mean"], 4), "native", data["native"])
        for scale, block in data["override_minus_native"].items():
            print(scale, *(f"{k} {v['points']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]"
                           for k, v in block.items()))
