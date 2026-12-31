"""Exploratory scale transfer. No retraining or evaluation-set scale fitting.
Run after verify_h11.py. Use the Question checkpoint's training-only
geometric mean as the constant temperature in the matching Global model.
This requires a fitted Question head. It is not a stand-alone competitor.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

from analyze_h9 import ENCODERS, SEEDS, REPEATS, RNG_SEED, metrics, limits
from verify_h9 import inputs, arrays, differences, require, SCORE_TOL, digest
import verify_h10
import verify_h11
import h5_model


@torch.inference_mode()
def evaluate(old, new):
    torch.set_num_threads(1)
    scores = arrays(new/"scores.npz")
    before = arrays(old/"scores.npz")
    for key in ("y", "lengths", "seeds", "cluster"):
        require(np.array_equal(before[key], scores[key]), "Changed inputs")
    valid = np.arange(10) < scores["lengths"][:, None]
    outcomes = {}
    with np.load(verify_h11.vector_path(new, old), allow_pickle=False) as vec:
        graph = verify_h10.compact(arrays(new/"holdout.npz"), vec["ids"])
        for e in ENCODERS:
            fits = [verify_h11.load_fit(new, scores, e, "global", s)[0] for s in SEEDS]
            scales = [verify_h11.load_fit(new, scores, e, "question", s)[1]["train_geometric_tau"] for s in SEEDS]
            original = scores[e+"_global"]
            reference = before[e+"_temperature"]
            calibrated, replay = np.empty_like(original), np.empty_like(original)
            vectors = vec[e]
            for sl, args in inputs(graph, vectors, valid):
                mask = args[3]
                dst = args[5].clamp(0, mask.size(1)-1)
                for si, net in enumerate(fits):
                    y = net(*args)
                    replay[si, sl] = y["logits"].numpy()
                    prob = h5_model.masked_prob(y["shared"]/scales[si], y["live"])
                    z, _ = h5_model.transfer(y["base"], mask, dst, prob, 1)
                    calibrated[si, sl] = z.numpy()
            agreement = [differences(left, right, valid, scores["y"]) for left, right in zip(original, replay)]
            require(max(a["max_score_error"] for a in agreement) <= SCORE_TOL, "Replay drift")
            require(np.isfinite(calibrated[:, valid]).all(), "Non-finite output")
            native, adj, src = [metrics(p, scores["y"], valid)[..., :2] for p in (original, calibrated, reference)]
            effects = np.stack([adj-native, src-adj], axis=2)
            _, lo, hi, _ = limits(effects, scores["cluster"])
            rep = outcomes[e] = dict(training_scales=scales, replay=agreement)
            for j, field in enumerate(("complete2", "complete4")):
                r = rep[field] = dict(global_native=float(native[...,j].mean()), global_adjusted=float(adj[...,j].mean()),
                                      source=float(src[...,j].mean()))
                for i, key in enumerate(("adjusted_minus_global","source_minus_adjusted")):
                    arr = effects[:,:,i,j]
                    r[key] = dict(points=float(arr.mean()), paired=arr.mean(1).tolist(),
                                  low=float(lo[i,j]), high=float(hi[i,j]))
    return dict(results=outcomes, seeds=list(SEEDS), n=len(valid), repeats=REPEATS, rng_seed=RNG_SEED,
                h10_scores=digest(old/"scores.npz"), h11_scores=digest(new/"scores.npz"),
                interpretation="Exploratory, added after 2Wiki. Override the frozen Global temperature "
                "with the matching Question training-pool geometric mean. All other weights fixed. "
                "Does not change the scale used at training time. No reader rerun. "
                "Marginal 95% bootstrap intervals across paired seeds and question clusters.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("old","new","out"):
        p.add_argument("--"+arg, required=True, type=Path)
    args = p.parse_args()
    report = evaluate(args.old, args.new)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    for enc, rec in report["results"].items():
        print(enc, rec["complete2"])
