"""Score trained relevance-weighted sharing against matched H7 rankings.

From the extracted review supplement, replay without training or network access:
  python retrieval/analyze_h8.py --replay h8diag --reference h7diag --out check/weighted

To analyze a fresh, full H8 run with the same training data and graph:
  python retrieval/analyze_h8.py --archive runs/TAN-h8-10.zip --source retrieval \
      --reference h7diag --out h8diag

The archive path checks saved scores against a one-step transfer. Re-executing
the neural network with the checkpoints is a separate verification step.
"""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from analyze_h3 import FIELDS, REPEATS, RNG_SEED, SEEDS, Scorer
from analyze_h4 import _members, _require, _sha
from analyze_h5 import _digest
from analyze_h6 import anonymize, arrays, check_scores, ranks_and_finish, reconstruct, write
from analyze_h7 import ENCODER, REVISION


DATASETS = ("musique", "hotpot")
JOBS = {(d, "weighted", s) for d in DATASETS for s in SEEDS}
PAIRS = (("learned1", "weighted"), ("weighted", "pooled"),
         ("weighted", "lexical"), ("weighted", "tree"))
# Pin the prior label, graph, predictor and supervised baseline records.
H7 = {
    "provenance.json": "96667aed65136d7c35ca97268bb987d13386b81a48e39d81ad069b865b541b45",
    "audit.json": "d5803278b52b658d4056e28e4d4207673212a491d8b7b675bbb9041379260dcd",
    "tree/metadata.json": "c7d674d1b8d28127a92f76ff3f2e94cfc737d35f5dd4682e2a3152354e527782",
    "tree_musique/metadata.json": "c89b1500ac42ce147d938c35c018e165c01f18a0e0e7f9eb3d316de5cb44882b",
}


def pinned(root, key):
    blob = (root/key).read_bytes()
    _require(_sha(blob) == H7[key], "Changed reference file "+key)
    return json.loads(blob)


def reference(root, ds):
    info = pinned(root, "provenance.json")["datasets"][ds]
    tree = "tree_musique" if ds == "musique" else "tree"
    meta = pinned(root, tree+"/metadata.json")
    raw, scores = (root/(ds+".npz")).read_bytes(), (root/tree/"scores.npz").read_bytes()
    _require(_sha(raw) == meta["reference_sha256"] == info["anonymous_sha256"]
             and _sha(scores) == meta["scores_sha256"], "H7 score order or tree digest differs")
    base = arrays(raw)
    base["tree"] = arrays(scores)["scores"]
    return base, info["info"]


def validate(z, source):
    files = _members(z)
    meta = json.loads(z.read("manifest.json"))
    _require(meta["seeds"] == list(SEEDS) and meta["encoder"] == ENCODER
             and meta["encoder_revision"] == REVISION and meta["token_limit"] == 256
             and meta["lr"] == .002 and set(meta["datasets"]) == set(DATASETS), "H8 settings")
    fits = {(f["dataset"], f["mode"], f["seed"]): f for f in meta["fits"]}
    schedule = [tuple(t) for t in meta["schedule"]]
    _require(set(schedule) == set(fits) == JOBS and len(schedule) == len(meta["fits"]) == len(JOBS),
             "Incomplete or repeated H8 jobs")
    expected = {"manifest.json"} | {ds+"/"+name for ds in DATASETS
                                    for name in ("labels.json", "replay.npz")}
    for (ds, mode, seed), f in fits.items():
        info = meta["datasets"][ds]
        _require(info["budget"] == 4 and f["epochs"] == len(f["losses"]) == 6
                 and f["train_queries"] == info["info"]["train"]["questions"]
                 and np.isfinite(f["losses"]).all() and f["parameters"] == 29505
                 and 0 < f["sender_delta_l2"] < float("inf"), "H8 fit mismatch")
        expected.update(f"{ds}/{mode}-{seed}.{suffix}" for suffix in ("npz", "safetensors"))
    _require(expected == files, "Unexpected archive content")
    _require("h8_run.py" in meta["source"], "Missing H8 runner hash")
    for key, digest in meta["source"].items():
        _require(Path(key).name == key and key.endswith(".py")
                 and _sha((source/key).read_bytes().replace(b"\r\n", b"\n")) == digest,
                 "Training code differs for "+key)
    return meta, fits


def export(archive, root, out, source):
    old = pinned(root, "audit.json")["datasets"]
    with ZipFile(archive) as z:
        meta, fits = validate(z, source)
        prior = pinned(root, "provenance.json")["source"]
        _require({k: v for k, v in meta["source"].items() if k != "h8_run.py"} == prior,
                 "Shared training files differ from H7")
        audit = dict(archive_sha256=_digest(archive), manifest_sha256=_sha(z.read("manifest.json")),
                     h7_reference_sha256=H7, source=meta["source"], calls=meta["calls"], datasets={})
        for ds in DATASETS:
            base, info = reference(root, ds)
            labels = z.read(ds+"/labels.json")
            _require(info == meta["datasets"][ds]["info"] and
                     _sha(labels) == old[ds]["labels_sha256"] == info["validation"]["labels_sha256"],
                     ds+" training data, validation data or labels differ")
            labels = json.loads(labels)
            scorer = Scorer(labels, 4)
            aligned = anonymize(labels, scorer)
            graph = arrays(z.read(ds+"/replay.npz"))
            _require(all(np.array_equal(x, base[k]) for k, x in aligned.items())
                     and np.array_equal(graph["lengths"], scorer.n)
                     and np.array_equal(graph["y"], base["gold"])
                     and _sha(graph["edges"].astype("<i4").tobytes()) == old[ds]["graph_sha256"],
                     ds+" labels, references, clusters, seeds or graph changed")
            rows, errors = [], []
            for seed in SEEDS:
                fit = fits[ds, "weighted", seed]
                name = f"{ds}/weighted-{seed}"
                raw = z.read(name+".npz")
                _require(_sha(raw) == fit["predictions_sha256"] and
                         _sha(z.read(name+".safetensors")) == fit["weights_sha256"],
                         "Stored fit digest mismatch for "+name)
                pred = arrays(raw)
                errors.append(check_scores(pred, "weighted", scorer, graph))
                rows.append(pred["scores"])
            path = out/(ds+".npz")
            np.savez_compressed(path, weighted=np.stack(rows), seeds=np.array(SEEDS))
            audit["datasets"][ds] = dict(anonymous_sha256=_digest(path), max_transfer_error=max(errors),
                                         graph_sha256=old[ds]["graph_sha256"],
                                         labels_sha256=old[ds]["labels_sha256"])
            del graph
        write(out/"provenance.json", audit)


def limits(delta, clusters):
    """H3 paired bootstrap draws, retaining the two extra quantiles for sensitivity."""
    _, index = np.unique(clusters, return_inverse=True)
    sizes = np.bincount(index)
    n, m = len(sizes), len(SEEDS)
    totals = np.zeros((n, m, *delta.shape[2:]))
    np.add.at(totals, index, delta.swapaxes(0, 1))
    values = np.empty((REPEATS, *delta.shape[2:]))
    rng = np.random.default_rng(RNG_SEED)
    for start in range(0, REPEATS, 256):
        b = min(256, REPEATS-start)
        draw = rng.integers(n, size=(b, n))
        seeds = rng.integers(m, size=(b, m))
        j = np.arange(b)[:, None]
        weights = np.bincount((draw+j*n).ravel(), minlength=b*n).reshape(b, n)
        sums = (weights.astype(float) @ totals.reshape(n, -1)).reshape(b, m, -1)
        denom = (weights*sizes).sum(1, keepdims=True)
        values[start:start+b] = (sums[j, seeds].mean(1)/denom).reshape(b, *delta.shape[2:])
    return np.quantile(values, [.0125, .025, .975, .9875], axis=0)


def cohort(values, fields, clusters, use, primary=False):
    by_seed = {key: a[:, use].mean(1) for key, a in values.items()}
    result = dict(questions=int(use.sum()), clusters=len(np.unique(clusters[use])), means={},
                  by_seed={}, contrasts={})
    for mode, rows in by_seed.items():
        result["means"][mode] = dict(zip(fields, rows.mean(0).tolist()))
        if mode != "tree":
            result["by_seed"][mode] = {str(s): dict(zip(fields, row.tolist()))
                                       for s, row in zip(SEEDS, rows)}
    # Tree has one row, broadcast across all paired comparisons.
    delta = np.stack([values[a][:, use] - values[b][:, use] for a, b in PAIRS], axis=2)
    _require(use.any() and np.isfinite(delta).all(), "Invalid differences")
    ci = limits(delta, clusters[use])
    for i, (a, b) in enumerate(PAIRS):
        contrasts = result["contrasts"][a+"_minus_"+b] = {}
        for j, key in enumerate(fields):
            lower, lo, hi, upper = ci[:, i, j].tolist()
            diff = delta[:, :, i, j]
            paired = diff.mean(1)
            row = contrasts[key] = dict(points=float(paired.mean()), low=lo, high=hi,
                                        paired_seed_points=paired.tolist(), wins=int((paired > 1e-10).sum()))
            if key == "complete":
                row.update(better=int((diff > 0).sum()), worse=int((diff < 0).sum()))
                if primary and i == 0:
                    row["bonferroni_97_5"] = [lower, upper]
    return result


def summarize(ds, base, scores):
    scorer, support = reconstruct(base, 4)
    _require(np.array_equal(scores["seeds"], base["seeds"])
             and scorer.eligible.all() and np.array_equal(scorer.g, support)
             and scores["weighted"].shape == (len(SEEDS), int(scorer.n.sum()))
             and scores["weighted"].dtype == np.float32, "Invalid H8 shape or order")
    fields = FIELDS[:4]+(("complete2",) if ds == "hotpot" else ())
    data = dict(base, weighted=scores["weighted"], tree=base["tree"][None, :])
    values = {}
    for mode in ("learned1", "weighted", "pooled", "lexical", "tree"):
        metrics = np.stack([scorer(row)[:, :4] for row in data[mode]])
        if ds == "hotpot":
            finish = np.stack([ranks_and_finish(scorer, row)[1] for row in data[mode]])
            _require((support == 2).all() and np.array_equal(metrics[:, :, 0], 100.*(finish <= 4)),
                     "HotpotQA support rank mismatch")
            metrics = np.concatenate((metrics, 100.*(finish[:, :, None] <= 2)), axis=2)
        values[mode] = metrics
    result = cohort(values, fields, base["cluster"], np.ones(len(support), bool), primary=True)
    if ds == "musique":
        result["by_support"] = {str(k): cohort(values, fields, base["cluster"], support == k)
                                for k in (2, 3, 4)}
    else:
        result["by_type"] = {t: cohort(values, fields, base["cluster"], base["question_type"] == t)
                             for t in ("bridge", "comparison")}
    return result


def replay(folder, root):
    path = folder/"provenance.json"
    audit = json.loads(path.read_bytes())
    _require(audit["h7_reference_sha256"] == H7, "Wrong H7 reference")
    graphs = pinned(root, "audit.json")["datasets"]
    result = dict(fits=len(JOBS), seeds=list(SEEDS), archive_sha256=audit["archive_sha256"],
                  provenance_sha256=_digest(path), recorded_seconds=sum(c["seconds"] for c in audit["calls"]),
                  fields="Complete@4, F1@4, Recall@4, nDCG@10. HotpotQA also has Complete@2.",
                  primary="TAN-1 (learned1) minus the newly trained weighted model, Complete@4 points.",
                  secondary="Weighted minus Pooled, Lexical and Tree. Positive favors the first named model. "
                            "Better and worse count repeated question-seed pairs. Tree is a fixed fit.",
                  bootstrap=dict(draws=REPEATS, seed=RNG_SEED, confidence=.95,
                                 clusters=dict(musique="first component", hotpot="normalized question"),
                                 method="Paired percentile. Independent cluster and fitted seed resampling.",
                                 caveat="Marginal 97.5% intervals give a Bonferroni sensitivity check for "
                                        "the two primary comparisons only. Reused development data. "
                                        "No model selection correction. Other contrasts are exploratory."),
                  results={})
    for ds in DATASETS:
        data, _ = reference(root, ds)
        raw = (folder/(ds+".npz")).read_bytes()
        record = audit["datasets"][ds]
        _require(_sha(raw) == record["anonymous_sha256"] and
                 all(record[k] == graphs[ds][k] for k in ("graph_sha256", "labels_sha256")),
                 ds+" H8 scores or validation order differ")
        result["results"][ds] = summarize(ds, data, arrays(raw))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--archive", type=Path)
    choice.add_argument("--replay", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("h7diag"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.archive) != bool(args.source):
        parser.error("Provide --source with --archive only")
    if args.replay and args.out.resolve() == args.replay.resolve():
        parser.error("Use a separate output folder for replay")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.archive:
        export(args.archive, args.reference, args.out, args.source)
    stats = replay(args.replay or args.out, args.reference)
    write(args.out/"summary.json", stats)
    for name, res in stats["results"].items():
        print(name, {k: round(m["complete"], 4) for k, m in res["means"].items()})
        print(res["contrasts"]["learned1_minus_weighted"]["complete"])
