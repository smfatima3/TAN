"""Offline verification and paired diagnostics for the 50-fit TAN V2 QASPER ZIP.

python verify_v2.py run.zip --cache cache --source path/to/space --out audit.json
The source directory is checked by hash only. Its code is never imported.
"""
import argparse
import hashlib
from io import BytesIO
from itertools import product
import json
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load

import contextual
import data
from bridge_data import topic_indices
from bridge_model import BridgeRanker
from bridge_report import summarize
from verify_bridge import SEEDS, check_artifacts, compare, require, rescore
from verify_bridge_labels import expected_labels


ARMS = ("self", "local", "knn", "mix", "tan", "v1", "no_source",
        "no_diversity", "no_set", "query_only")
HUB_ARMS = ("tan", "v1", "mix", "no_source", "no_diversity", "no_set", "query_only")
HUB_KEYS = ("modal_share", "distinct_targets", "modal_share_when_legal",
            "modal_is_self_first", "modal_in_self_top3", "majority_target", "share_to_self_first")
SOURCES = {"bridge_run.py", "bridge_model.py", "bridge_data.py", "bridge_report.py",
           "data.py", "contextual.py", "app.py", "bridge_encoder.py", "requirements.txt",
           "bridge_replay.py", "v2_model.py", "v2_run.py", "v2_sets.py"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_manifest(meta, source, cache):
    """Validate source bundles, local inputs and the paired fit grid."""
    require(meta["encoder"] == contextual.ENCODER and
            meta["encoder_revision"] == contextual.REVISION and
            meta["token_limit"] == contextual.WIDTH, "encoder identity")
    require(meta["qasper_revision"] == data.REVISION and meta["training_questions"] == 2098,
            "training dataset")
    require(tuple(meta["fit_seeds"]) == SEEDS, "seed order")
    require(SOURCES <= meta["source"].keys(), "incomplete source manifest")
    for name, expected in meta["source"].items():
        require(name == Path(name).name and "/" not in name and "\\" not in name
                and (source/name).resolve().parent == source.resolve(), "invalid source path")
        require(digest(source/name) == expected, "source digest for "+name)
    files = {"qasper-"+s+".parquet": data.MANIFEST[s][1] for s in ("train", "validation")}
    files.update({k: contextual.WEIGHTS[k] for k in ("model.safetensors", "tokenizer.json")})
    for name, expected in files.items():
        require(digest(cache/name) == expected, "cache digest for "+name)
    fits = meta["fits"]
    jobs = set(product(ARMS, SEEDS))
    require(len(fits) == len(jobs) == 50 and {(f["mode"], f["seed"]) for f in fits} == jobs,
            "expected 10 arms with 5 paired seeds")
    require(meta["optimizer"] == "AdamW" and meta["batch_size"] == 32 and
            meta["learning_rate"] == .002 and meta["auxiliary_weight"] == .25 and
            meta["weight_decay"] == .01 and meta["clip"] == 1., "training settings")
    for f in fits:
        require(type(f["seed"]) is int and f["parameters"] == 27649, "fit metadata")
        require(type(f["epochs"]) is int and f["epochs"] == 6 and
                f["epochs"] == len(f["losses"]) and all(map(math.isfinite, f["losses"])),
                "fit loss history")
        require(f["diversity_weight"] == (0. if f["mode"] in ("v1", "no_diversity") else .15)
                and f["set_weight"] == (0. if f["mode"] in ("v1", "no_set") else .15),
                "ablation weights for "+f["mode"])
        require(math.isfinite(f["seconds"]) and f["seconds"] >= 0, "fit time")
    return files


def load_records(z, labels):
    """Match every row against independently rebuilt labels and re-score it."""
    runs = {job: [] for job in product(ARMS, SEEDS)}
    with z.open("records.jsonl") as lines:
        for line, raw in enumerate(lines, 1):
            row = json.loads(raw)
            job = row["mode"], row["seed"]
            require(job in runs and type(row["seed"]) is int, f"unlisted job on line {line}")
            i = len(runs[job])
            require(i < len(labels), f"extra questions in {job}")
            for key, value in labels[i].items():
                compare(row[key], value, f"line {line} {key}")
            try:
                _, scores, _ = rescore(row)
            except ValueError as e:
                raise ValueError(f"line {line}: {e}") from e
            # Reuse shared labels and keep no unnecessary copies of longer fields.
            runs[job].append(dict(mode=job[0], seed=job[1], **labels[i], **scores,
                                  order=row["order"], neighbors=row["neighbors"]))
    require(all(len(rows) == len(labels) for rows in runs.values()), "incomplete paired questions")
    return runs


def expected_routes(cache, labels):
    """Recreate the local ordering and the fixed topical third links from text."""
    papers = pq.read_table(cache/"qasper-validation.parquet", columns=["full_text"]).to_pylist()
    by_paper = {}
    for row in labels:
        pid, n = row["pid"], row["n"]
        if pid in by_paper:
            continue
        texts = [" ".join(t.split()) for group in papers[pid]["full_text"]["paragraphs"]
                 for t in group if t and t.strip()]
        require(len(texts) == n and n >= 4, "QASPER candidate count")
        pos = np.arange(n)
        local = np.argsort(abs(pos[:, None]-pos), axis=1, kind="stable")[:, 1:4]
        mix = np.column_stack((local[:, :2], topic_indices(texts)))
        by_paper[pid] = local, mix
    return tuple(np.concatenate([by_paper[r["pid"]][i] for r in labels]) for i in (0, 1))


def load_checkpoint(z, mode, seed, model):
    name = f"artifacts/{mode}-{seed}.safetensors"
    blob = z.read(name)
    state = load(blob)
    model.load_state_dict(state, strict=True)
    require(all(x.dtype == torch.float32 and torch.isfinite(x).all().item()
                for x in state.values()), "nonfinite or non-float32 checkpoint "+name)
    return hashlib.sha256(blob).hexdigest()


def concentration(edges, self_top):
    """Third-link concentration for one query. Modal ties favor the first index."""
    third = edges[:, 2]
    n = len(third)
    counts = np.bincount(third, minlength=n)
    target = int(counts.argmax())
    legal = (np.arange(n) != target) & (edges[:, :2] != target).all(axis=1)
    require(legal.any() and (third[~legal] != target).all(), "illegal modal target")
    return (counts.max()/n, np.count_nonzero(counts), counts.max()/legal.sum(),
            target == self_top[0], target in self_top, counts.max() > n/2,
            np.mean(third == self_top[0]))


def check_predictions(z, runs, routes):
    """Check saved scores, rankings, graph slots and model states independently."""
    model = BridgeRanker(384, "tan")
    require(sum(p.numel() for p in model.parameters()) == 27649, "checkpoint parameter schema")
    check_artifacts(z, sorted(runs), runs)
    weights, arrays = {}, {}
    local, mix = routes
    hubs = {mode: {} for mode in HUB_ARMS}
    for (mode, seed), rows in runs.items():
        key = f"{mode}-{seed}"
        weights[key] = load_checkpoint(z, mode, seed, model)
        blob = z.read(f"artifacts/{key}.npz")
        arrays[key] = hashlib.sha256(blob).hexdigest()
        if mode not in HUB_ARMS and mode != "local":
            continue
        with np.load(BytesIO(blob), allow_pickle=False) as archive:
            edges = archive["edges"]
            lengths = archive["lengths"]
        require(np.array_equal(edges[:, :2], local[:, :2]), "local positions in "+key)
        if mode in ("mix", "local"):
            require(np.array_equal(edges, mix if mode == "mix" else local), "fixed edges in "+key)
        if mode in HUB_ARMS:
            values = [concentration(g, baseline["order"][:3]) for g, baseline in zip(
                np.split(edges, np.cumsum(lengths)[:-1]), runs["self", seed], strict=True)]
            hubs[mode][str(seed)] = dict(zip(HUB_KEYS, np.mean(values, axis=0).tolist()))
    require(len(set(weights.values())) == len(runs), "duplicate checkpoints")
    result = {}
    for mode, per_seed in hubs.items():
        means = {k: float(np.mean([v[k] for v in per_seed.values()])) for k in HUB_KEYS}
        result[mode] = dict(mean=means, by_seed=per_seed)
    return result, weights, arrays


def counts(diff):
    gained, lost = int((diff > 1e-10).sum()), int((diff < -1e-10).sum())
    return dict(gained=gained, lost=lost, tied=int(diff.size)-gained-lost,
                total=int(diff.size), points=float(diff.mean()))


def paired_changes(runs, summary):
    """Count question-level improvements and regressions within each fitted seed."""
    changes = {}
    for mode in ("v1", "self", "mix"):
        changes[mode] = {}
        for field in ("complete", "f1", "edge", "recall", "ndcg"):
            diff = np.array([[100*(a[field]-b[field]) for a, b in
                              zip(runs["tan", s], runs[mode, s], strict=True) if a[field] is not None]
                             for s in SEEDS])
            pooled = counts(diff)
            contrast = summary["contrasts"][mode][field]
            compare(pooled["points"], contrast["points"], "pooled paired difference")
            changes[mode][field] = dict(pooled=pooled,
                by_seed={str(s): counts(d) for s, d in zip(SEEDS, diff)},
                first_three_seeds=counts(diff[:3]), low=contrast["low"], high=contrast["high"])
    return changes


def audit(path, cache, source):
    path, cache, source = map(Path, (path, cache, source))
    with ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "duplicate ZIP member")
        require(z.testzip() is None, "invalid ZIP checksum")
        meta = json.loads(z.read("manifest.json"))
        files = check_manifest(meta, source, cache)
        labels = expected_labels(cache)
        runs = load_records(z, labels)
        hubs, weights, arrays = check_predictions(z, runs, expected_routes(cache, labels))
        summary = summarize(r for rows in runs.values() for r in rows)
        compare(json.loads(z.read("summary.json")), summary, "summary")
    validation = dict(summary["counts"], records=sum(map(len, runs.values())))
    return dict(run_sha256=digest(path), validation=validation, verified_files=len(meta["source"]),
                source_sha256=meta["source"], cache_sha256=files,
                verified_checkpoints=len(weights), checkpoint_sha256=weights, prediction_sha256=arrays,
                seeds=list(SEEDS), summary=summary, concentration=hubs,
                gains_losses=paired_changes(runs, summary),
                interpretation=[
                    "QASPER validation only. All V2 results are exploratory, including the first three seeds.",
                    "The embedded historical pilot screen uses seeds 42, 73 and 101 only.",
                    "Each query has one vote within each seed. Concentration shares are fractions.",
                    "The modal destination has the most third links. Ties favor the earliest paragraph.",
                    "Legal shares exclude sources unable to point to the mode after two required local links.",
                    "Changes compare TAN V2 against each control on the same questions and fitted seeds.",
                    "Pooled counts use question-seed pairs. Differences and intervals use 0–100 points.",
                    "Edge and complete use eligible references only. Gains in edge coverage are diagnostic.",
                    "Checkpoint schema, finite weights and archive consistency are checked without retraining."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    for arg in ("cache", "source", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.resolve() == args.zip.resolve():
        parser.error("Choose a separate JSON output")
    try:
        output = audit(args.zip, args.cache, args.source)
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf8")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, BadZipFile) as e:
        raise SystemExit(f"FAIL: {e}") from e
    print("PASS", output["validation"], "sources", output["verified_files"],
          "checkpoints", output["verified_checkpoints"])
    for name, fields in output["gains_losses"].items():
        print("TAN minus", name, fields["complete"]["pooled"], fields["f1"]["pooled"])
