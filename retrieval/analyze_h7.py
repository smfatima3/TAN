"""H7 five-seed comparisons on the fixed H6 validation pools.

python retrieval/analyze_h7.py --archive runs/TAN-h7-25.zip --reference supp \
    --source retrieval --hotpot runs/h7/raw/validation-00000-of-00001.parquet --out h7diag
python retrieval/analyze_h7.py --replay h7diag --out check

--reference points to the original, extracted H6 review supplement with
h6diag/ and diag/. --hotpot adds exploratory question types from the pinned
validation shard. Replay needs only NumPy and the local scoring modules.
Model checkpoint verification is a separate step.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from analyze_h3 import FIELDS, SEEDS, REPEATS, RNG_SEED, Scorer, intervals
from analyze_h4 import _members, _require, _sha
from analyze_h5 import _digest
import analyze_h6 as h6


ARMS = {"musique": ("pooled", "joint4", "tanjoint"), "hotpot": ("lexical", "pooled")}
JOBS = {(ds, mode, seed) for ds, modes in ARMS.items() for mode in modes for seed in SEEDS}
JOINT = {"joint4", "tanjoint"}
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# The residual scorer must load the TAN-1 checkpoint for the same fitted seed.
TAN1 = {
    42: "95ef7e81f815a37622340792687638c3893a03f29476535a8e2cc90021176b86",
    73: "3beda842c150c522a685c3671a5ed73b17f8d8f16f33b6d40e362436c8ad9af4",
    101: "a321e73c41d411d720b55dce0a40f1345510178c48e49fece12638c3a64a50a5",
    151: "4d7b532680836131de64fe02de42ad94dfadb3ca0e53f98fbbb1650e7df53c89",
    211: "2a88e0fc04e24eedb7be4135b06872645d4532d358574b7a7c23170bb483851e",
}
# Pin the reference release, including the checksums of the anonymous scores,
# both submission pools, ordered labels, and the H6 validation graph hashes.
REFERENCE_FILES = {
    "h6diag/provenance.json": "b0754bfad47db5d643af244a50946f2ef1646340a541dfa9e66ac7a0e804471f",
    "h6diag/audit.json": "e1a83c6ea5f1a24103adf9cb3828a694c30236253187bed3f082ba170bde4103",
    "diag/musique.npz": "b9fd5aaf82a5929fc4b33870215fc7fff7e176422f338ee8d753e81fbdacd900",
}


def validate(z, source=None):
    files = _members(z)
    meta = json.loads(z.read("manifest.json"))
    _require(meta["seeds"] == list(SEEDS) and meta["encoder"] == ENCODER and
             meta["encoder_revision"] == REVISION and meta["token_limit"] == 256 and
             meta["lr"] == .002 and set(meta["datasets"]) == set(ARMS), "H7 settings")
    schedule = [tuple(t) for t in meta["schedule"]]
    fits = {(r["dataset"], r["mode"], r["seed"]): r for r in meta["fits"]}
    _require(len(schedule) == len(meta["fits"]) == len(JOBS) and
             set(schedule) == set(fits) == JOBS, "Incomplete or repeated H7 job grid")
    expected = {"manifest.json"} | {f"{ds}/{name}" for ds in ARMS
                                    for name in ("labels.json", "replay.npz")}
    for (ds, mode, seed), r in fits.items():
        info = meta["datasets"][ds]
        _require(info["budget"] == 4 and r["epochs"] == len(r["losses"]) == 6 and
                 r["train_queries"] == info["info"]["train"]["questions"] and
                 np.isfinite(r["losses"]).all() and r["parameters"] > 0, "Fit settings")
        expected.update(f"{ds}/{mode}-{seed}.{ext}" for ext in ("npz", "safetensors"))
        if mode == "tanjoint":
            _require(r["tan1_sha256"] == TAN1[seed], f"Wrong frozen TAN checkpoint for {seed}")
    _require(files == expected, "Unexpected H7 archive contents")
    if source:
        _require({"h7_run.py", "h7_joint.py"} <= set(meta["source"]), "Missing H7 runner hashes")
        for name, digest in meta["source"].items():
            _require(Path(name).name == name and name.endswith(".py") and
                     _sha((source/name).read_bytes().replace(b"\r\n", b"\n")) == digest,
                     f"Training code differs for {name}")
    return meta, fits


def question_types(path, info, data):
    """Join the pinned raw types after reconstructing the exact validation order."""
    import pyarrow.parquet as pq
    name = "validation-00000-of-00001.parquet"
    _require(info["revision"] == h6.HOT_REVISION and _digest(path) == info["files"][name],
             "HotpotQA shard digest mismatch")
    digest = hashlib.sha256()
    types = []
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        for row in batch.to_pylist():
            q = row["question"]
            titles = row["context"]["title"]
            bodies = [" ".join(x.strip() for x in seq).strip() for seq in row["context"]["sentences"]]
            salt = hashlib.sha256(("TAN-h3-1\0"+q).encode()).digest()
            order = sorted(range(len(titles)), key=lambda i:
                           hashlib.sha256(salt+(titles[i]+"\0"+bodies[i]).encode()).digest())
            texts = [(titles[i]+"\n"+bodies[i]).strip() for i in order]
            flags = [titles[i] in set(row["supporting_facts"]["title"]) for i in order]
            end = offset+len(flags)
            _require(data["lengths"][len(types)] == len(flags) and
                     np.array_equal(data["gold"][offset:end], flags), "HotpotQA label order mismatch")
            offset = end
            payload = json.dumps([q, texts], ensure_ascii=False, separators=(",", ":"))
            digest.update(payload.encode()+b"\n")
            types.append(row["type"])
    _require(digest.hexdigest() == info["validation"]["input_sha256"] and
             len(types) == len(data["lengths"]) and set(types) == {"bridge", "comparison"},
             "HotpotQA type join failed")
    return np.array(types)


def aligned_reference(reference, ds, info, graph, labels, scorer):
    earlier = json.loads((reference/"h6diag/provenance.json").read_bytes())["datasets"][ds]
    audit = json.loads((reference/"h6diag/audit.json").read_bytes())["datasets"][ds]
    _require(info == earlier["audit"]["info"], f"{ds} train or validation population changed")
    _require(_sha(graph["edges"].astype("<i4").tobytes()) == audit["graph_sha256"],
             f"{ds} transfer graph changed")
    raw = (reference/"h6diag"/f"{ds}.npz").read_bytes()
    _require(_sha(raw) == earlier["anonymous_sha256"], "H6 reference digest mismatch")
    old = h6.arrays(raw)
    data = h6.anonymize(labels, scorer)
    _require(all(np.array_equal(old[k], v) for k, v in data.items()) and
             np.array_equal(scorer.n, graph["lengths"]) and np.array_equal(data["gold"], graph["y"]),
             f"{ds} H6 label order, seeds or cluster alignment changed")
    data.update({name: old[name] for name in h6.methods(ds)})
    if ds == "musique":
        initial = h6.arrays((reference/"diag/musique.npz").read_bytes())
        _require(all(np.array_equal(initial[k], data[k]) for k in
                     ("lengths", "cluster", "singleton", "seeds")) and
                 np.array_equal(initial["min_support"], scorer.g) and
                 tuple(initial["fields"]) == FIELDS, "SetCE order or metric mismatch")
        # The historical release contains per-question metrics, not SetCE scores.
        # Recompute both shared models to confirm the two releases are aligned.
        for mode in ("learned1", "equal1"):
            outcomes = np.stack([scorer(row) for row in data[mode]])
            _require(np.allclose(initial[mode+"_metrics"], outcomes, rtol=0., atol=1e-6),
                     "Historical outcome alignment mismatch")
        data["setce_metrics"] = initial["setce_metrics"]
    return data


def export(archive, reference, folder, source=None, hotpot=None):
    for name, sha in REFERENCE_FILES.items():
        _require(_digest(reference/name) == sha, f"Reference release digest mismatch for {name}")
    with ZipFile(archive) as z:
        meta, fits = validate(z, source)
        audit = dict(archive_sha256=_digest(archive), manifest_sha256=_sha(z.read("manifest.json")),
                     reference_sha256=REFERENCE_FILES, source=meta["source"], calls=meta["calls"],
                     datasets={}, tan1_sha256={})
        for ds, modes in ARMS.items():
            info = meta["datasets"][ds]["info"]
            raw = z.read(ds+"/labels.json")
            _require(_sha(raw) == info["validation"]["labels_sha256"], f"{ds} labels digest mismatch")
            labels = json.loads(raw)
            scorer = Scorer(labels, 4)
            graph = h6.arrays(z.read(ds+"/replay.npz"))
            data = aligned_reference(reference, ds, info, graph, labels, scorer)
            if ds == "hotpot" and hotpot:
                data["question_type"] = question_types(hotpot, info, data)
            max_error = 0.
            for mode in modes:
                rows = []
                for seed in SEEDS:
                    cfg = fits[ds, mode, seed]
                    name = f"{ds}/{mode}-{seed}"
                    blob = z.read(name+".npz")
                    _require(_sha(blob) == cfg["predictions_sha256"] and
                             _sha(z.read(name+".safetensors")) == cfg["weights_sha256"],
                             f"Artifact digest mismatch for {name}")
                    pred = h6.arrays(blob)
                    if mode in JOINT:
                        _require(np.array_equal(pred["lengths"], scorer.n) and
                                 pred["scores"].shape == (scorer.n.sum(),) and
                                 pred["scores"].dtype == np.float32 and
                                 cfg["valid_sets"] == sum(math.comb(int(n), 4) for n in scorer.n),
                                 "Invalid joint inputs or search size")
                        for _, _, ids in scorer.buckets:
                            _require((np.sort(-pred["scores"][ids], axis=1) == np.arange(ids.shape[1])).all(),
                                     "Invalid joint ranking")
                        if mode == "tanjoint":
                            audit["tan1_sha256"][str(seed)] = cfg["tan1_sha256"]
                    else:
                        max_error = max(max_error, h6.check_scores(pred, mode, scorer, graph))
                    rows.append(pred["scores"])
                data[mode] = np.stack(rows)
            path = folder/f"{ds}.npz"
            np.savez_compressed(path, **data)
            audit["datasets"][ds] = dict(anonymous_sha256=_digest(path), info=info,
                                         max_transfer_error=max_error)
            del graph
        h6.write(folder/"provenance.json", audit)


def cohort(values, clusters, mask, fields):
    vals = {m: x[:, mask] for m, x in values.items()}
    means = {m: dict(zip(fields, v.mean(1).mean(0).tolist())) for m, v in vals.items()}
    by_seed = {m: {str(seed): dict(zip(fields, row.tolist()))
                   for seed, row in zip(SEEDS, v.mean(1))} for m, v in vals.items()}
    pairs = [("learned1", m) for m in vals if m != "learned1"]
    if "tanjoint" in vals:
        pairs.extend(("tanjoint", m) for m in ("learned1", "joint4", "setce", "joint"))
    delta = np.stack([vals[a]-vals[b] for a, b in pairs], axis=2)
    _require(mask.any() and np.isfinite(delta).all(), "Empty or invalid cohort")
    limits = intervals(delta, clusters[mask])
    result = dict(counts=dict(questions=int(mask.sum()), clusters=len(np.unique(clusters[mask]))),
                  means=means, by_seed=by_seed, contrasts={})
    for j, (a, b) in enumerate(pairs):
        output = "contrasts" if a == "learned1" else "tanjoint_contrasts"
        rows = result.setdefault(output, {})[b] = {}
        for i, key in enumerate(fields):
            diff = delta[:, :, j, i]
            fitted = diff.mean(1)
            better, worse = int((diff > 1e-10).sum()), int((diff < -1e-10).sum())
            rows[key] = dict(points=float(fitted.mean()), low=float(limits[0, j, i]),
                             high=float(limits[1, j, i]), paired_seed_points=fitted.tolist(),
                             wins=int((fitted > 1e-10).sum()), better=better, worse=worse,
                             tied=int(diff.size)-better-worse)
    return result


def summarize(ds, data):
    scorer, support = h6.reconstruct(data, 4)
    _require(scorer.eligible.all() and np.array_equal(scorer.g, support), "Unexpected eligibility")
    fields = (*FIELDS[:4], "complete2") if ds == "hotpot" else FIELDS[:4]
    values = {}
    for mode in (*h6.methods(ds), *ARMS[ds]):
        scores = data[mode]
        _require(scores.shape == (len(SEEDS), scorer.n.sum()), "Inconsistent score shape")
        metrics = np.stack([scorer(row) for row in scores])[:, :, :4]
        if ds == "hotpot":
            finish = np.stack([h6.ranks_and_finish(scorer, row)[1] for row in scores])
            _require((support == 2).all() and np.array_equal(100.*(finish <= 4), metrics[:, :, 0]),
                     "HotpotQA support rank disagreement")
            metrics = np.concatenate([metrics, 100.*(finish[:, :, None] <= 2)], 2)
        values[mode] = metrics
    if ds == "musique":
        values["setce"] = data["setce_metrics"][:, :, :4]

    def subset(mask):
        return cohort(values, data["cluster"], mask, fields)

    result = subset(np.ones(len(support), bool))
    if ds == "musique":
        result["by_support"] = {str(k): subset(support == k) for k in (2, 3, 4)}
    else:
        result["nontrivial"] = subset(scorer.n > 4)
        if "question_type" in data:
            result["by_type"] = {t: subset(data["question_type"] == t) for t in ("bridge", "comparison")}
    return result


def replay(folder):
    path = folder/"provenance.json"
    audit = json.loads(path.read_bytes())
    result = dict(fits=len(JOBS), seeds=list(SEEDS), archive_sha256=audit["archive_sha256"],
                  provenance_sha256=_digest(path), recorded_seconds=sum(c["seconds"] for c in audit["calls"]),
                  fields="Complete@4, F1@4, Recall@4, nDCG@10. HotpotQA also has Complete@2.",
                  contrast="contrasts = TAN-1 minus each other model. tanjoint_contrasts = "
                           "TAN with joint selection minus the named model, in percentage points.",
                  labels=dict(learned1="TAN-1", equal1="Equal-1", destination="Destination-only",
                              lexical="Fixed lexical", pooled="Pooled incoming evidence",
                              setce="Historical token-level SetCE adaptation",
                              joint="Earlier passage-level joint scorer",
                              joint4="Fixed-cardinality joint scorer", tanjoint="TAN with joint selection"),
                  bootstrap=dict(draws=REPEATS, seed=RNG_SEED, confidence=.95,
                                 clusters=dict(hotpot="normalized question", musique="first component"),
                                 method="Paired percentile. Independently resample clusters and seeds.",
                                 caveat="Development results. Exploratory subgroups and cutoffs. "
                                        "No multiplicity or model-selection correction."),
                  results={})
    for ds in ARMS:
        raw = (folder/f"{ds}.npz").read_bytes()
        _require(_sha(raw) == audit["datasets"][ds]["anonymous_sha256"], "Outcome digest mismatch")
        result["results"][ds] = summarize(ds, h6.arrays(raw))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--archive", type=Path)
    choice.add_argument("--replay", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--hotpot", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.archive:
        if not args.reference:
            parser.error("--archive requires --reference")
        export(args.archive, args.reference, args.out, args.source, args.hotpot)
    elif args.reference or args.source or args.hotpot:
        parser.error("--reference, --source and --hotpot require --archive")
    stats = replay(args.replay or args.out)
    h6.write(args.out/"summary.json", stats)
    for dataset, results in stats["results"].items():
        print(dataset, {key: round(val["complete"], 3) for key, val in results["means"].items()})
