"""Exploratory H10 source-temperature interventions after inspecting H11 2Wiki.

python retrieval/source_assignment_h11.py --folder EXTRACTED_H10 --out FILE.json

Use the original candidate order, already keyed by a hash of the question,
title and body in h6_hotpot.row_for for both datasets. No fitting, shuffling
of passages, changes to reader weights or re-encoding. Only aggregates leave
the analysis. This diagnostic was not prespecified.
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

from analyze_h9 import ENCODERS, SEEDS, REPEATS, RNG_SEED, metrics
from common_tau import route
from scale_sensitivity_h11 import BUDGETS, summarize, summarize_scales
import verify_h10 as prior
from verify_h9 import SCORE_TOL, arrays, differences, digest, inputs, require


RULES = ("within_question_geometric_mean", "mean_over_nonidentity_rotations")


def rotations(tau, valid):
    """Yield one positive cyclic shift per eligible question, ignoring padding."""
    lengths = valid.sum(1)
    position = np.arange(valid.shape[1])
    require(tau.shape == valid.shape and (lengths >= 2).all()
            and np.array_equal(valid, position < lengths[:, None]), "Invalid live prefix")
    for shift in range(1, int(lengths.max())):
        use = lengths > shift
        donor = (position - shift) % lengths[use, None]
        rotated = np.take_along_axis(tau[use], donor, axis=1)
        yield use, np.where(valid[use], rotated, 1.)


def evaluate_fit(base, shared, tau, edges, valid, gold, saved, checkpoint):
    """Return percentages per question. Average outcomes, never logits, over shifts."""
    stats = summarize_scales(tau, valid, "temperature")
    base, shared, tau = (np.asarray(x, dtype=np.float64) for x in (base, shared, tau))
    require(np.isfinite(base[valid]).all() and np.isfinite(shared).all()
            and np.max(np.abs(shared)) <= 3.00001, "Invalid base or pooled scores")
    native, pooled = route(base, shared, tau, edges, valid)
    agreement = differences(saved, native, valid, gold)
    require(agreement["max_score_error"] <= SCORE_TOL, "CPU replay exceeds tolerance")
    native_hits, pooled_hits = metrics(np.stack([native, pooled]), gold, valid)[..., :2]
    total = np.zeros_like(native_hits)
    count = np.zeros(len(valid), dtype=int)
    for use, rotated in rotations(tau, valid):
        value = next(route(base[use], shared[use], rotated, edges[use], valid[use]))
        total[use] += metrics(value[None], gold[use], valid[use])[0, :, :2]
        count[use] += 1
    require(np.array_equal(count, valid.sum(1)-1), "Incorrect rotation count")
    record = dict(checkpoint=checkpoint, native_tau=stats, agreement=agreement,
                  overrides=list(RULES), native=dict(zip(BUDGETS, native_hits.mean(0).tolist())))
    return record, np.stack([native_hits, pooled_hits, total/count[:, None]])


@torch.inference_mode()
def run_encoder(folder, graph, vectors, valid, scores, enc, edges):
    fits = [prior.load_fit(folder, scores, enc, "temperature", seed) for seed in SEEDS]
    shape = (len(fits), *valid.shape)
    base, shared = (np.zeros(shape, np.float32) for _ in range(2))
    tau = np.ones(shape, np.float32)
    for sl, args in inputs(graph, vectors, valid):
        a = edges[sl]
        require(np.array_equal(a, args[5].numpy()), "Graph replay mismatch")
        b, i, k = np.where(a >= 0)
        j = a[b, i, k]
        for s, (model, *_) in enumerate(fits):
            out = model(*args)
            base[s, sl] = out["base"].numpy()
            tau[s, sl] = out["temperature"].numpy()
            logits = out["shared"].numpy()[b, i, k]
            block = shared[s, sl]
            block[b, j] = logits
            require(np.array_equal(block[b, j], logits), "Inconsistent shared logits")
    records, values = [], []
    for s, (_, metadata, saved, _) in enumerate(fits):
        row, value = evaluate_fit(base[s], shared[s], tau[s], edges, valid, scores["y"],
                                  saved, metadata["weights_sha256"])
        records.append(dict(seed=metadata["seed"], **row))
        values.append(value)
    return summarize(records, np.stack(values), scores["cluster"])


def analyze(folder):
    torch.set_num_threads(1)
    scores, graph = (arrays(folder/name) for name in ("scores.npz", "holdout.npz"))
    ready = json.loads((folder/"ready.json").read_bytes())
    labels = json.loads((folder/"holdout.json").read_bytes())
    valid = prior.validate(labels, graph, scores)
    require(ready["dataset"] in ("wiki", "hotpot") and ready["questions"] == len(valid),
            "Unexpected H10 cohort")
    edges = np.full((*valid.shape, 6), -1, np.int64)
    edges[valid] = graph["edges"]
    with np.load(folder/"vectors.npz", allow_pickle=False) as z:
        graph = prior.compact(graph, z["ids"])
        results = {enc+"_temperature": run_encoder(folder, graph, z[enc], valid, scores, enc, edges)
                   for enc in ENCODERS}
    return dict(dataset=ready["dataset"], questions=len(valid), clusters=len(np.unique(scores["cluster"])),
                seeds=list(SEEDS), scores_sha256=digest(folder/"scores.npz"),
                rotations_per_checkpoint=int((valid.sum(1)-1).sum()),
                status="Exploratory, added after seeing 2Wiki H11. No retraining or reader evaluation.",
                method="Frozen H10 Source. Use float64 transfer on CPU. Collapse to the geometric mean "
                       "over live sources of each question or rotate temperatures in archived content-hash "
                       "order. Average complete retrieval percentages over all n-1 nonidentity shifts "
                       "within each question, then equally over questions and seeds. Identical values "
                       "may recur. Effects are override minus native in percentage points.",
                bootstrap=dict(draws=REPEATS, seed=RNG_SEED, confidence=.95,
                               method="Marginal paired percentile intervals. Independently resample seeds "
                                      "and normalized question clusters. No multiplicity correction."),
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
        print(name, "native", data["native"], "replay", data["agreement"])
        for rule, block in data["override_minus_native"].items():
            print(rule, *(f"{k} {v['points']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]"
                          for k, v in block.items()))
