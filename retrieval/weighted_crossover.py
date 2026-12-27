"""Exploratory training-by-inference crossover on existing development pools.

First run analyze_h8.py to create h8diag/. From the extracted supplement root:
  python retrieval/weighted_crossover.py --archive runs/TAN-h8-10.zip --threads 2
  python retrieval/weighted_crossover.py --replay

Only the first command requires PyTorch and the H8 checkpoint archive. Replay
uses NumPy and the anonymous arrays in h7diag and h8diag. All four predictions
are recomputed in double precision from the fitted networks' float32 logits.
No training, tuning or question text is needed.
"""
import argparse
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

import analyze_h8 as study
from frozen_order import intervene
from frozen_pool import ROOT, check, ref, sha


def inputs(ds, root, folder, provenance):
    """Reuse the exact unrestricted logits, graph, labels, clusters and seed order."""
    original = study.pinned(root, "provenance.json")["datasets"][ds]
    prior = study.pinned(root, "audit.json")["datasets"][ds]
    path = root/(ds+".npz")
    check(sha(path) == original["anonymous_sha256"], ds+" H7 digest")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in ("lengths", "gold", "owners", "refs", "cluster",
                                   "singleton", "seeds", "learned1")}
    anchor = json.loads((root/"frozen"/"sensitivity.json").read_bytes())
    prior_cells = anchor["datasets"][ds]["weighted_softmax"]
    path = root/"frozen"/(ds+".npz")
    check(sha(path) == prior_cells["frozen_sha256"], ds+" unrestricted logits digest")
    with np.load(path, allow_pickle=False) as z:
        free = dict(z)
    edges = free.pop("edges")
    info = provenance["datasets"][ds]
    check(study._sha(edges.astype("<i4").tobytes()) == prior["graph_sha256"] == info["graph_sha256"]
          and prior["labels_sha256"] == info["labels_sha256"], ds+" graph or label digest")
    path = folder/(ds+".npz")
    check(sha(path) == info["anonymous_sha256"], ds+" weighted scores digest")
    with np.load(path, allow_pickle=False) as z:
        check(np.array_equal(data["seeds"], z["seeds"]), ds+" seed alignment")
        data["weighted"] = z["weighted"]
    return data, edges, free, prior_cells


def recover(ds, archive, data, edges, path, provenance, threads):
    """Obtain pre-pooling sender outputs by loading the trained shared model into TAN-1."""
    import torch
    from safetensors.torch import load
    import h5_model
    import h5_run
    import h8_run
    from verify_h6 import arrays, rows_from_replay

    torch.set_num_threads(threads)
    h8_run.configure()
    n = data["lengths"]
    starts = n.cumsum()-n
    base = np.empty_like(data["weighted"])
    bounded = np.empty((*base.shape, edges.shape[1]), dtype=np.float32)
    with ZipFile(archive) as z, torch.inference_mode():
        meta, fits = study.validate(z, Path(__file__).resolve().parent)
        check(meta["source"] == provenance["source"]
              and study._sha(z.read("manifest.json")) == provenance["manifest_sha256"],
              "archive and H8 export differ")
        source = z.read(ds+"/labels.json")
        check(study._sha(source) == provenance["datasets"][ds]["labels_sha256"], ds+" labels")
        labels = json.loads(source)
        original = ref.anonymize(labels, ref.Scorer(labels, 4))
        check(all(np.array_equal(data[k], v) for k, v in original.items()), ds+" label alignment")
        graph = arrays(z.read(ds+"/replay.npz"))
        check(np.array_equal(graph["edges"], edges), ds+" H8 graph differs")
        val = h5_run.batches(ds, rows_from_replay(labels, graph), "cpu", False)
        model = h5_model.Ranker(384, "learned1").eval()
        for s, seed in enumerate(ref.SEEDS):
            name = f"{ds}/weighted-{seed}"
            fit = fits[ds, "weighted", seed]
            weights, scores = z.read(name+".safetensors"), z.read(name+".npz")
            check(study._sha(weights) == fit["weights_sha256"] and
                  study._sha(scores) == fit["predictions_sha256"] and
                  np.array_equal(arrays(scores)["scores"], data["weighted"][s]), name+" export mismatch")
            model.load_state_dict(load(weights), strict=True)
            seen = np.zeros(len(n), int)
            for ids, args, *_ in val:
                pred = model(*args)
                mask = args[3]
                b, i = np.nonzero(mask.numpy())
                ix = starts[np.asarray(ids)[b]]+i
                check(np.array_equal(args[-2][mask].numpy(), edges[ix])
                      and np.array_equal(pred["live"][mask].numpy(), edges[ix] >= 0), name+" graph")
                base[s, ix] = pred["base"][mask].numpy()
                raw = pred["edge_logits"].masked_fill(~pred["live"], 0.)
                bounded[s, ix] = raw[mask].numpy()
                np.add.at(seen, ids, 1)
            check(np.all(seen == 1), name+" validation coverage")
            print("Recovered", ds, seed, flush=True)
    np.savez_compressed(path, base=base, bounded=bounded)


def precision(scorer, saved, replayed):
    """GPU report versus the corresponding native-inference float64 replay."""
    err = float(np.max(np.abs(replayed-saved)))
    check(err < 2e-3, f"Native replay exceeds tolerance: {err}")
    a, f = ref.ranks_and_finish(scorer, saved)
    b, g = ref.ranks_and_finish(scorer, replayed)
    starts = scorer.n.cumsum()-scorer.n
    return dict(max_score_error=err,
                rank_orders_changed=int(np.logical_or.reduceat(a != b, starts).sum()),
                top_four_changed=int(np.logical_or.reduceat((a <= 4) != (b <= 4), starts).sum()),
                completion_changed=int(np.count_nonzero((f <= 4) != (g <= 4))))


def evaluate(ds, data, edges, free, shared, prior):
    scorer, _ = ref.reconstruct(data, 4)
    shape = (len(ref.SEEDS), int(scorer.n.sum()))
    check(scorer.eligible.all() and edges.shape == (shape[1], 6)
          and data["learned1"].shape == shape == data["weighted"].shape, ds+" score alignment")
    cells, drift = {}, {}
    for training, logits, gpu in (("F", free, "learned1"), ("S", shared, "weighted")):
        base, bounded = logits["base"], logits["bounded"]
        check(base.shape == shape and bounded.shape == (*shape, 6)
              and base.dtype == bounded.dtype == np.float32 and np.isfinite(base).all()
              and np.max(np.abs(bounded)) <= 3., "invalid frozen inputs")
        values = []
        drift[training] = {}
        for s, seed in enumerate(ref.SEEDS):
            a, b, _ = intervene(scorer.n, edges, base[s].astype(float), bounded[s].astype(float),
                                "weighted_softmax")
            drift[training][str(seed)] = precision(scorer, data[gpu][s], a if training == "F" else b)
            left, right = scorer(a)[:, 0], scorer(b)[:, 0]
            if training == "F":
                r = prior["seeds"][str(seed)]
                check(left.mean() == r["intact"] and right.mean() == r["reassigned"],
                      ds+" original intervention changed")
            values.append([left, right])
        cells[training+"F"], cells[training+"S"] = np.stack(values, axis=1)

    ff, fs, sf, ss = (cells[k] for k in ("FF", "FS", "SF", "SS"))
    effects = {"FS_minus_SS": fs-ss, "SS_minus_SF": ss-sf,
               "interaction": (ff-fs)-(sf-ss), "FF_minus_FS": ff-fs,
               "FF_minus_SF": ff-sf, "FF_minus_SS": ff-ss}
    ci = ref.intervals(np.stack(list(effects.values()), axis=2), data["cluster"])
    contrasts = {}
    for j, (name, diff) in enumerate(effects.items()):
        contrasts[name] = dict(points=float(diff.mean()), ci95=ci[:, j].tolist(),
                               seed_points=diff.mean(1).tolist())
    native = {}
    for key, details in drift.items():
        counts = {k: sum(row[k] for row in details.values()) for k in
                  ("rank_orders_changed", "top_four_changed", "completion_changed")}
        native[key] = dict(**counts, max_score_error=max(row["max_score_error"] for row in details.values()),
                           by_seed=details)
    return dict(questions=len(scorer.n), clusters=len(np.unique(data["cluster"])),
                means={k: float(x.mean()) for k, x in cells.items()},
                by_seed={k: x.mean(1).tolist() for k, x in cells.items()},
                contrasts=contrasts, native_replay=native)


def matches(a, b):
    """Allow last-bit variation in floating-point diagnostics across CPU libraries."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=0., abs_tol=1.e-10)
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path)
    mode.add_argument("--replay", action="store_true", help="verify saved summary without writing")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--reference", type=Path, default=ROOT/"h7diag")
    parser.add_argument("--folder", type=Path, default=ROOT/"h8diag")
    args = parser.parse_args()
    folder = args.folder/"crossover"
    meta = json.loads((args.folder/"provenance.json").read_bytes())
    check(meta["h7_reference_sha256"] == study.H7, "incorrect H7 reference")
    if args.archive:
        check(sha(args.archive) == meta["archive_sha256"], "incorrect H8 archive")
        folder.mkdir(parents=True, exist_ok=True)
    stats = dict(analysis="Exploratory Complete@4 in percentage points. First letter is training, "
                 "second is inference. F = unrestricted TAN-1, S = relevance-weighted shared logits.",
                 interaction="(FF-FS)-(SF-SS). A positive value means a larger relative benefit "
                 "of unrestricted inference under unrestricted training than under shared training.",
                 caveat="No multiple comparison or model selection correction. These are reused "
                 "development pools. Native replay compares the CPU-derived double-precision "
                 "outcome to GPU scores for FF and SS. Counts sum over question-seed pairs.",
                 archive_sha256=meta["archive_sha256"], seeds=list(ref.SEEDS),
                 bootstrap=dict(draws=ref.REPEATS, seed=ref.RNG_SEED, confidence=.95,
                                method="Paired percentile. Independently resample clusters and fitted "
                                "seed pairs with identical draws across all four cells."),
                 datasets={})
    for ds in study.DATASETS:
        data, edges, free, prior = inputs(ds, args.reference, args.folder, meta)
        path = folder/(ds+".npz")
        if args.archive:
            recover(ds, args.archive, data, edges, path, meta, args.threads)
        with np.load(path, allow_pickle=False) as z:
            check(set(z.files) == {"base", "bounded"}, "invalid weighted logit file")
            result = evaluate(ds, data, edges, free, dict(z), prior)
        result.update(free_sha256=prior["frozen_sha256"], shared_sha256=sha(path))
        stats["datasets"][ds] = result
        print(ds, result["means"], flush=True)
        for key, item in result["contrasts"].items():
            print(key, item["points"], item["ci95"])
        for k, record in result["native_replay"].items():
            print(k, {n: v for n, v in record.items() if n != "by_seed"})
    out = folder/"summary.json"
    if args.archive:
        ref.write(out, stats)
    else:
        check(matches(json.loads(out.read_bytes()), stats), "crossover summary mismatch")
        print("Verified both crossover reports.")


if __name__ == "__main__":
    main()
