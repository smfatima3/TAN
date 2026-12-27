"""Exploratory HotpotQA training-by-inference crossover on frozen checkpoints.

python retrieval/crossover_h9.py --folder raw --out h9diag --threads 2
python retrieval/crossover_h9.py --replay h9diag

The first command uses the extracted run archive and writes crossover.npz
and crossover.json. The second checks the statistical report with NumPy
alone. No network access, parameter updates or model selection occur.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

import analyze_h9 as study
from analyze_h9 import ENCODERS, SEEDS, require


ARMS = {"F": "tan", "S": "weighted"}
CELLS = ("FF", "FS", "SF", "SS")
FIELDS = ("complete2", "complete4")
KEYS = tuple(enc+"_"+cell for enc in ENCODERS for cell in CELLS)
CHECKS = ("max_score_error", "order_changes", "top2_set_changes", "top4_set_changes",
          "complete2_changes", "complete4_changes")


def reroute(lengths, edges, base, bounded):
    """Use the H8 intervention on one fit, modifying only its routing rule."""
    from frozen_order import intervene

    n = int(lengths.sum())
    require(base.shape == (n,) and edges.shape == bounded.shape == (n, 6)
            and np.isfinite(base).all() and np.max(np.abs(bounded)) <= 3.,
            "Missing or invalid reader/sender output")
    free, shared, _ = intervene(lengths, edges, base.astype(float), bounded.astype(float),
                                "weighted_softmax")
    return free, shared


def recover(folder, target, threads):
    """Recover both inference rules from each fit's own reader and sender."""
    import torch
    import verify_h9 as audit
    from safetensors.torch import load_file

    torch.set_num_threads(threads)
    labels = json.loads((folder/"holdout.json").read_bytes())
    graph = audit.arrays(folder/"holdout.npz")
    scores = audit.arrays(folder/"scores.npz")
    valid = audit.validate(labels, graph, scores)
    lengths = scores["lengths"]
    offsets = np.r_[0, lengths.cumsum()]
    packed = {k: scores[k] for k in ("y", "cluster", "lengths")}
    packed["seeds"] = np.array(SEEDS)
    packed["source_sha256"] = np.frombuffer(bytes.fromhex(audit.digest(folder/"scores.npz")), np.uint8)
    packed["drift"] = np.empty((len(ENCODERS), len(ARMS), len(SEEDS), len(CHECKS)))
    digests = set()
    with torch.inference_mode():
        for e, enc in enumerate(ENCODERS):
            vectors = np.load(folder/(enc+".npy"), mmap_mode="r", allow_pickle=False)
            jobs = []
            for a, (train, name) in enumerate(ARMS.items()):
                for i, seed in enumerate(SEEDS):
                    fit = f"{enc}_{name}_{seed}"
                    path = folder/"checkpoints"/(fit+".safetensors")
                    digest = audit.digest(path)
                    require(digest not in digests, "Repeated checkpoint " + fit)
                    digests.add(digest)
                    if path.with_suffix(".json").exists():
                        info = json.loads(path.with_suffix(".json").read_bytes())
                        require((info["encoder"], info["arm"], info["seed"]) == (enc, name, seed)
                                and info["checkpoint"] == digest, "Checkpoint mismatch " + fit)
                    # Weighted and TAN have identical parameterizations. The
                    # unrestricted forward exposes the unpooled bounded logits.
                    net = audit.Ranker(384, "learned1").eval()
                    net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
                    base = np.full(offsets[-1], np.nan, dtype=np.float32)
                    bounded = np.full(graph["edges"].shape, np.nan, dtype=np.float32)
                    jobs.append((a, train, i, net, base, bounded))
            for sl, args in audit.inputs(graph, vectors, valid):
                mask = args[3]
                flat = slice(int(offsets[sl.start]), int(offsets[min(sl.stop, len(valid))]))
                require(np.array_equal(args[-2][mask].numpy(), graph["edges"][flat]),
                        "Source or neighbor changed")
                for _, _, _, net, base, bounded in jobs:
                    out = net(*args)
                    require(torch.equal(out["read_edges"], args[-2][..., :3])
                            and torch.equal(out["live"], args[-2] >= 0), "Unexpected graph")
                    base[flat] = out["base"][mask].numpy()
                    bounded[flat] = out["edge_logits"].masked_fill(~out["live"], 0.)[mask].numpy()
            for cell in CELLS:
                packed[enc+"_"+cell] = np.zeros((len(SEEDS), *valid.shape))
            for a, train, i, _, base, bounded in jobs:
                both = reroute(lengths, graph["edges"], base, bounded)
                for infer, values in zip(ARMS, both):
                    packed[enc+"_"+train+infer][i, valid] = values
                drift = audit.differences(scores[enc+"_"+ARMS[train]][i],
                                          packed[enc+"_"+train+train][i], valid, scores["y"])
                require(drift["max_score_error"] <= audit.SCORE_TOL, "Native scores disagree")
                packed["drift"][e, a, i] = [drift[k] for k in CHECKS]
            print("Recovered both inference rules for", enc, len(jobs), "fits", flush=True)
    # Include only numeric anonymous arrays. Drift compares the rerouted
    # diagonal cells against the primary predictions, which remain separate.
    np.savez_compressed(target, **packed)


def effects(cells):
    ff, fs, sf, ss = (cells[key] for key in CELLS)
    return dict(FS_minus_SS=fs-ss, FF_minus_SF=ff-sf, FF_minus_FS=ff-fs,
                SS_minus_SF=ss-sf, FF_minus_SS=ff-ss, interaction=(ff-fs)-(sf-ss))


def summarize(data, repeats=study.REPEATS):
    expected = {*KEYS, "y", "lengths", "cluster", "seeds", "source_sha256", "drift"}
    require(set(data) == expected and np.array_equal(data["seeds"], SEEDS),
            "Crossover fields or fitted seed order differ")
    lengths, group, gold = data["lengths"], data["cluster"], data["y"]
    n = len(lengths)
    require(n > 0 and lengths.shape == group.shape == (n,) and group.dtype.kind in "iu"
            and lengths.dtype.kind in "iu" and np.all((4 <= lengths) & (lengths <= 10)),
            "Invalid pools")
    valid = np.arange(10) < lengths[:, None]
    require(gold.shape == valid.shape and np.isin(gold, [0, 1]).all()
            and not gold[~valid].any() and np.all(gold.sum(1) == 2), "Invalid supports")
    drift = data["drift"]
    require(drift.shape == (len(ENCODERS), len(ARMS), len(SEEDS), len(CHECKS))
            and np.isfinite(drift).all() and (drift >= 0).all()
            and (drift[..., 0] <= 2e-3).all() and (drift[..., 1:] <= n).all()
            and np.array_equal(drift[..., 1:], np.floor(drift[..., 1:])), "Invalid native audit")
    source = data["source_sha256"]
    require(source.shape == (32,) and source.dtype == np.uint8, "Invalid source digest")
    report = dict(questions=n, clusters=len(np.unique(group)), seeds=list(SEEDS),
                  scores_sha256=source.tobytes().hex(),
                  analysis="Exploratory intervention on fitted models. F is unrestricted TAN-1. "
                           "S is relevance-weighted sharing. Training is first, inference second. "
                           "Means are percentages. Contrasts are percentage points.",
                  contrasts="FS minus SS and FF minus SF change training with inference held fixed. "
                            "FF minus FS and SS minus SF each favor the native inference rule "
                            "when positive. Interaction is (FF minus FS) minus (SF minus SS).",
                  caveat="Post hoc comparisons with unadjusted intervals. No new fits. All cells "
                         "use float64 transfer from CPU float32 logits. Stored native checks "
                         "count changes from original predictions over question-seed pairs.",
                  bootstrap=dict(draws=repeats, seed=study.RNG_SEED, confidence=.95,
                                 method="Paired percentile. Independently resample normalized-question "
                                        "clusters and matched seeds. Use common draws across cells."),
                  results={})
    for e, enc in enumerate(ENCODERS):
        cells = {}
        for cell in CELLS:
            scores = data[enc+"_"+cell]
            require(scores.shape == (len(SEEDS), *valid.shape) and scores.dtype == np.float64,
                    "Invalid matrix " + enc+"_"+cell)
            cells[cell] = study.metrics(scores, gold, valid)[..., :2]
        contrasts = effects(cells)
        ci = study.limits(np.stack(list(contrasts.values()), axis=2), group, repeats)
        section = report["results"][enc] = {"native_replay": {}}
        for a, train in enumerate(ARMS):
            rows = drift[e, a]
            section["native_replay"][train+train] = dict(
                max_score_error=float(rows[:, 0].max()),
                **{k: int(rows[:, i].sum()) for i, k in enumerate(CHECKS) if i})
        for j, field in enumerate(FIELDS):
            block = section[field] = dict(
                means={k: float(x[..., j].mean()) for k, x in cells.items()},
                by_seed={k: x[..., j].mean(1).tolist() for k, x in cells.items()}, contrasts={})
            for i, (name, delta) in enumerate(contrasts.items()):
                d = delta[..., j]
                block["contrasts"][name] = dict(points=float(d.mean()),
                                                 ci95=ci[1:3, i, j].tolist(),
                                                 seed_points=d.mean(1).tolist())
    return report


def matches(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=0., abs_tol=1e-9)
    return a == b


def run(out, folder=None, threads=2):
    archive = out/"crossover.npz"
    summary = out/"crossover.json"
    if folder is not None:
        out.mkdir(parents=True, exist_ok=True)
        recover(folder, archive, threads)
    with np.load(archive, allow_pickle=False) as z:
        report = summarize(dict(z))
    report["crossover_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    if folder is None:
        require(matches(report, json.loads(summary.read_bytes())), "Crossover summary mismatch")
        if (out/"scores.npz").is_file():
            digest = hashlib.sha256((out/"scores.npz").read_bytes()).hexdigest()
            require(digest == report["scores_sha256"], "Primary score digest differs")
        print("Verified both encoders and budgets.")
    else:
        summary.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--folder", type=Path)
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if bool(args.folder) != bool(args.out):
        parser.error("Supply --out only with --folder")
    report = run(args.out or args.replay, args.folder, args.threads)
    for enc, result in report["results"].items():
        for field in FIELDS:
            print(enc, field, result[field]["means"])
            for key, item in result[field]["contrasts"].items():
                print(key, item["points"], item["ci95"])
