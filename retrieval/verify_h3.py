"""Offline validation of one QASPER or MuSiQue-Ans H3 run.

python verify_h3.py run.zip --source path/to/space --cache cache --out audit.json
The provided source directory is hashed only. No code is executed from the ZIP.
"""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
from itertools import product
import json
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from bridge_model import BridgeRanker
from h3_musique import FILES, features
from verify_bridge import SEEDS, compare, require
from verify_bridge_labels import SHA256, expected_labels
from verify_v2 import digest, expected_routes, load_checkpoint


MODES = ("self", "local", "knn", "mix", "tan", "uniform", "hybrid")
JOBS = tuple(product(MODES, SEEDS))
DEV = "musique_ans_v1.0_dev.jsonl"
SOURCE_FILES = {"app.py", "bridge_model.py", "bridge_run.py", "bridge_report.py",
                "bridge_encoder.py", "bridge_data.py", "v2_model.py", "v2_sets.py",
                "h3_model.py", "h3_run.py", "h3_musique.py", "h3_sets.py",
                "contextual.py", "data.py", "requirements.txt"}


def check_manifest(meta, source):
    dataset = meta["dataset"]
    require(dataset in ("qasper", "musique"), "dataset")
    require(meta["budget"] == (3 if dataset == "qasper" else 4), "ranking budget")
    settings = dict(gain=.65, batch_size=32 if dataset == "qasper" else 256, optimizer="AdamW",
                    auxiliary_weight=.25, set_weight=.15, diversity_weight=.15,
                    diversity_temperature=.5, learning_rate=.002, weight_decay=.01, clip=1.)
    for key, value in settings.items():
        require(meta[key] == value, "training setting "+key)
    compare(meta["seeds"], list(SEEDS), "fit seeds")
    compare(meta["modes"], list(MODES), "fit modes")
    files = meta["source"]
    require(SOURCE_FILES <= files.keys(), "incomplete source list")
    for name, expected in files.items():
        require(Path(name).name == name and "/" not in name and "\\" not in name
                and (source/name).resolve().parent == source.resolve(), "invalid source path")
        require(digest(source/name) == expected, "source mismatch "+name)
    fits = meta["fits"]
    require(len(fits) == len(JOBS) and {(r["mode"], r["seed"]) for r in fits} == set(JOBS),
            "expected seven modes trained on all five seeds")
    require(len({r["epochs"] for r in fits}) == 1, "unequal epoch counts")
    for r in fits:
        require(type(r["seed"]) is int and r["parameters"] == 27649, "fit metadata")
        require(type(r["epochs"]) is int and r["epochs"] == len(r["losses"]) == 6
                and all(map(math.isfinite, r["losses"])), "loss history")
        require(math.isfinite(r["seconds"]) and r["seconds"] >= 0, "fit duration")


def local_edges(n):
    pos = np.arange(n)
    return np.argsort(np.abs(pos[:, None]-pos), axis=1, kind="stable")[:, 1:4]


def musique_row(item, pid):
    """Independently rebuild permutation and supporting labels from raw evidence."""
    candidates = item["paragraphs"]
    question = item["question"]
    n = len(candidates)
    require(n >= 4 and item.get("answerable", True) and question.strip(), f"MuSiQue row {pid}")
    by_index = {p["idx"]: p for p in candidates}
    require(list(by_index) == list(range(n)) and all(type(i) is int for i in by_index),
            f"invalid original paragraph IDs at row {pid}")
    salt = hashlib.sha256(b"TAN-h3-1\0" + question.encode("utf8")).digest()

    def key(index):
        p = by_index[index]
        h = hashlib.sha256(salt)
        h.update(p["title"].encode("utf8"))
        h.update(b"\0")
        h.update(p["paragraph_text"].encode("utf8"))
        return h.digest()

    order = sorted(by_index, key=key)
    flags = [by_index[i]["is_supporting"] for i in order]
    require(all(type(flag) is bool for flag in flags), f"support flags at row {pid}")
    gold = [j for j, hit in enumerate(flags) if hit]
    steps = item["question_decomposition"]
    require(1 <= len(gold) <= 4 and 2 <= len(steps) <= 4, f"support or hop count at row {pid}")
    signature = hashlib.sha256(str(steps[0]["id"]).encode("utf8")).hexdigest()[:24]
    expected = dict(pid=pid, n=n, gold=gold, groups=[gold], singleton=len(gold) == 1,
                    cluster=signature, hops=len(steps), qid=str(item["id"]), order=order)
    _, topic = features([by_index[i]["paragraph_text"] for i in order],
                        [by_index[i]["title"] for i in order], question)
    return expected, topic


def check_labels(dataset, labels, cache):
    if dataset == "musique":
        path = cache/DEV
        require(digest(path) == FILES[DEV], "MuSiQue-Ans development digest")
        require(len(labels) == 2417, "MuSiQue development population")
        local, mix = [], []
        with path.open("rb") as dev:
            for pid, (line, row) in enumerate(zip(dev, labels, strict=True)):
                expected, topic = musique_row(json.loads(line), pid)
                compare(row, expected, f"MuSiQue question {pid}")
                local.append(local_edges(row["n"]))
                mix.append(topic)
        return np.concatenate(local), np.concatenate(mix), {DEV: FILES[DEV]}

    expected = expected_labels(cache)
    for q, (row, ref) in enumerate(zip(labels, expected, strict=True)):
        full = dict(ref, qid=str(q), cluster=str(ref["pid"]), hops=0,
                    order=list(range(ref["n"])))
        compare(row, full, f"QASPER question {q}")
    local, mix = expected_routes(cache, expected)
    return local, mix, {"qasper-validation.parquet": SHA256}


def check_graph(mode, edges, lengths, local, mix):
    """All edges index into their own query's candidate list."""
    total = int(lengths.sum())
    require(edges.shape == (total, 3) and edges.dtype.kind == "i", "edge array shape or type")
    sizes = np.repeat(lengths, lengths)
    source = np.arange(total) - np.repeat(np.cumsum(lengths)-lengths, lengths)
    if mode == "self":
        require(np.array_equal(edges[:, 0], source) and (edges[:, 1:] == -1).all(),
                "Self must store only the source and two masked slots")
        return
    require((edges >= 0).all() and (edges < sizes[:, None]).all(), "out-of-range edge")
    require((edges != source[:, None]).all(), "unexpected self loop")
    require((np.diff(np.sort(edges, axis=1), axis=1) > 0).all(), "duplicate links")
    if mode == "local":
        require(np.array_equal(edges, local), "local route mismatch")
    elif mode in ("mix", "hybrid", "uniform"):
        require(np.array_equal(edges, mix), f"{mode} fixed route mismatch")
    elif mode == "tan":
        require(np.array_equal(edges[:, :2], mix[:, :2]), "TAN fixed prefix mismatch")
    else:
        require(mode == "knn", "unknown mode")


def check_transfer(base, uniform, learned, edges, lengths):
    """Independent float64 check of the fixed-weight transfer and mass conservation."""
    starts = np.cumsum(lengths)-lengths
    offsets = np.repeat(starts, lengths)
    sizes = np.repeat(lengths, lengths)
    base = base.astype(np.float64)
    probs = np.exp(base-np.repeat(np.maximum.reduceat(base, starts), lengths))
    probs /= np.repeat(np.add.reduceat(probs, starts), lengths)
    dest = (edges+offsets[:, None]).ravel()
    votes = np.bincount(dest, weights=np.repeat(probs/3, 3), minlength=len(base))
    require(np.allclose(uniform, base+.65*np.log1p(sizes*votes), atol=2e-5, rtol=1e-5),
            "uniform transfer mismatch")
    require((learned >= base).all(), "negative transferred evidence")
    with np.errstate(over="ignore"):
        inferred = np.expm1((learned-base)/.65)/sizes
    require((inferred[votes == 0] == 0).all() and
            np.allclose(np.add.reduceat(inferred, starts), 1., rtol=0., atol=2e-5),
            "learned transfer mass mismatch")


def check_predictions(blob, mode, lengths, local, mix):
    with np.load(BytesIO(blob), allow_pickle=False) as a:
        names = ["edges", "lengths", "scores"]
        extras = ["scores_base", "scores_uniform"] if mode == "hybrid" else []
        require(sorted(a.files) == names+extras, "NPZ member names")
        require(a["lengths"].dtype.kind in "iu" and np.array_equal(a["lengths"], lengths),
                "question lengths mismatch")
        scores, edges = a["scores"], a["edges"]
        for name in extras:
            values = a[name]
            require(values.dtype == np.float32 and values.shape == scores.shape
                    and np.isfinite(values).all(), "invalid "+name)
        require(scores.dtype == np.float32 and scores.shape == (int(lengths.sum()),)
                and np.isfinite(scores).all(), "nonfinite or misaligned scores")
        check_graph(mode, edges, lengths, local, mix)
        if mode == "hybrid":
            check_transfer(a["scores_base"], a["scores_uniform"], scores, edges, lengths)
    return hashlib.sha256(edges.astype("<i4", copy=False).tobytes()).hexdigest()


def audit(path, cache, source):
    path, cache, source = map(Path, (path, cache, source))
    with ZipFile(path) as z:
        names = z.namelist()
        require(len(set(names)) == len(names), "duplicate ZIP member")
        expected = {"manifest.json", "labels.json"}
        expected.update(f"artifacts/{mode}-{seed}.{ext}" for mode, seed in JOBS
                        for ext in ("npz", "safetensors"))
        require({p for p in names if not p.endswith("/")} == expected, "ZIP member set")
        require(z.testzip() is None, "ZIP CRC error")
        meta = json.loads(z.read("manifest.json"))
        check_manifest(meta, source)
        labels_blob = z.read("labels.json")
        labels = json.loads(labels_blob)
        dataset = meta["dataset"]
        local, mix, hashes = check_labels(dataset, labels, cache)
        lengths = np.asarray([r["n"] for r in labels], dtype=np.int64)
        model = BridgeRanker(384, "tan")
        require(sum(p.numel() for p in model.parameters()) == 27649, "checkpoint schema")
        checkpoints, predictions, graphs = {}, {}, {}
        for mode, seed in JOBS:
            job = f"{mode}-{seed}"
            checkpoints[job] = load_checkpoint(z, mode, seed, model)
            blob = z.read("artifacts/"+job+".npz")
            predictions[job] = hashlib.sha256(blob).hexdigest()
            try:
                graphs[job] = check_predictions(blob, mode, lengths, local, mix)
            except ValueError as e:
                raise ValueError(f"{job}: {e}") from e
        require(len(set(checkpoints.values())) == len(JOBS), "duplicate fitted weights")
        require(len({graphs[f"{m}-{s}"] for m in ("mix", "uniform", "hybrid")
                     for s in SEEDS}) == 1, "fixed route varies across modes or seeds")
    eligible = [r for r in labels if r["groups"]]
    counts = dict(fits=len(JOBS), questions=len(labels), unique_ids=len({r["qid"] for r in labels}),
                  clusters=len({r["cluster"] for r in labels}), candidates=int(lengths.sum()),
                  eligible=len(eligible), eligible_clusters=len({r["cluster"] for r in eligible}),
                  eligible_with_singleton=sum(r["singleton"] for r in eligible),
                  gold_counts=dict(Counter(len(r["gold"]) for r in labels)),
                  hops=dict(Counter(r["hops"] for r in labels)))
    return dict(dataset=dataset, seeds=list(SEEDS), modes=list(MODES), budget=meta["budget"],
                validation=counts, verified_files=len(meta["source"]),
                verified_checkpoints=len(checkpoints), run_sha256=digest(path),
                cache_sha256=hashes, labels_sha256=hashlib.sha256(labels_blob).hexdigest(),
                source_sha256=meta["source"], checkpoint_sha256=checkpoints,
                prediction_sha256=predictions, graph_sha256=graphs,
                note="Checks source, labels, weight structure, score alignment and graph constraints. "
                     "Learned links and scores require a separate forward replay for exact replication.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    for option in ("cache", "source", "out"):
        cli.add_argument("--"+option, type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.resolve() == args.run.resolve():
        cli.error("Select a separate JSON file.")
    try:
        report = audit(args.run, args.cache, args.source)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, BadZipFile) as e:
        raise SystemExit(f"FAIL: {e}") from e
    print("PASS", report["dataset"], report["validation"], "checkpoints",
          report["verified_checkpoints"], "sources", report["verified_files"])
