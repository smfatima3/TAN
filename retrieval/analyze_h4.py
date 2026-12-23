"""Verify an H4 export and compare its fixed-pool rankings with H3.

python analyze_h4.py NEW.zip --runs H3_DIR --source H4_SOURCE_DIR --out results.json

Only NumPy and the local analyze_h3 scorer are required. The source directory
is hashed, never imported. The two H3 ZIPs provide the labels and predictions.
"""
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from analyze_h3 import FIELDS, MODES, REPEATS, RNG_SEED, SEEDS, Scorer, intervals


ANCHORS = ("hybrid", "uniform", "mix")
FROZEN = ("minilm", "bge", "ettin", "bear", "contriever")
SINGLE = ("cage", "setce", "combined")
ARMS = (*FROZEN, *SINGLE, "paraset")
BUDGET = {"qasper": 3, "musique": 4}
TRAIN = {"qasper": 2098, "musique": 19938}
SOURCES = (
    "h4_run.py", "h4_paraset.py", "h4_setce.py", "h4_bge.py", "h4_cage.py", "h4_bear.py",
    "h3_run.py", "h3_candidates.py", "h3_musique.py", "h3_recent.py", "models.json",
    "bridge_encoder.py", "bridge_model.py", "bridge_data.py", "bridge_report.py",
    "bridge_run.py", "contextual.py", "data.py", "h3_model.py", "v2_model.py",
    "v2_sets.py", "h3_sets.py",
)
# H3 external manifest pins both the raw question/paragraph order and labels.
POOLS = {
    "qasper": dict(questions=888, candidates=40973,
                   input_sha256="d836661a754c70201adc8b3123a8f37c41738be1b2f588578a5b8fe6a39b73f8",
                   labels_sha256="fbeef612f2cb849fbff61657e986ef57905425f60aeae19a74bc5a91ebb2b550"),
    "musique": dict(questions=2417, candidates=48315,
                    input_sha256="4a6b9d597a782273c66a743c0b5f5c8cd6d7b82e8be9d8a8e9ad931c69381976",
                    labels_sha256="ab00d3584c19899406e80f292f63f56c37a8d32c152ada7aa8fc75c354c96045"),
}
# SHA-256 of canonical JSON for h4_run.REGISTRY, including all file hashes.
MODELS_SHA256 = "a820c45c90392fea45a6d50590caf047216d7453587b5cb1932e74113ceb2330"
SPACY = ["spacy/en_core_web_lg", "557bf758b8b070251eef3a62dd5442e72e72e2ce",
         {"en_core_web_lg-any-py3-none-any.whl":
          "ab70aeb6172cde82508f7739f35ebc9918a3d07debeed637403c8f794ba3d3dc"}]


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _members(z):
    names = z.namelist()
    _require(len(names) == len(set(names)), "Duplicate ZIP member")
    return {n for n in names if not n.endswith("/")}


def _keys(ds, arm):
    if arm == "paraset":
        return [f"{ds}-paraset-{seed}" for seed in SEEDS]
    return [f"{ds}-{arm}"]


def _manifest(z, source, allow_partial):
    members = _members(z)
    meta = json.loads(z.read("manifest.json"))
    _require(meta["source"] == {n: _sha((source/n).read_bytes()) for n in SOURCES},
             "H4 source digest mismatch")
    _require(meta["datasets"] == POOLS, "H4 validation input, label or count mismatch")
    _require(meta["seeds"] == list(SEEDS) and meta["budget"] == BUDGET and
             meta["training_counts"] == TRAIN, "H4 seed, budget or training population mismatch")
    registry = json.dumps(meta["models"], sort_keys=True, separators=(",", ":")).encode()
    _require(_sha(registry) == MODELS_SHA256 and meta["spacy"] == SPACY, "Model pin mismatch")
    counts = meta["input_counts"]
    _require(set(counts) == set(meta["models"]) and counts["minilm"] == 37137
             and counts["ettin"] == 89015 and all(type(v) is int and v >= counts["minilm"]
                                                  for v in counts.values()), "Input counts")
    grid = {k for ds in BUDGET for arm in ARMS for k in _keys(ds, arm)}
    records = set(meta["records"])
    _require(records <= grid, "Unknown score record")
    missing = sorted(grid - records)
    complete = meta["status"] == "complete" and not missing
    _require(complete or allow_partial, f"Incomplete H4 export ({meta['status']}), missing {missing}")
    expected = {"manifest.json"} | {f"scores/{k}.npy" for k in records}
    for ds in BUDGET:
        if f"{ds}-paraset-42" in records:
            expected.add(f"scores/{ds}-paraset-42-sets.npy")
        if f"{ds}-combined" in records:
            _require({f"{ds}-setce", f"{ds}-paraset-42"} <= records, "Combined dependencies")
    _require(members == expected, f"H4 ZIP member mismatch {sorted(members ^ expected)}")
    return meta, complete, missing


def _fit(record, epochs, key):
    losses = record["losses"]
    _require(record["epochs"] == epochs == len(losses) and record["parameters"] > 0
             and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in losses),
             "Invalid fit or loss history " + key)


def _reference(path, ds, meta):
    with ZipFile(path) as z:
        _members(z)
        ref = json.loads(z.read("manifest.json"))
        _require(ref["dataset"] == ds and ref["budget"] == BUDGET[ds]
                 and ref["training_questions"] == TRAIN[ds] and ref["seeds"] == list(SEEDS)
                 and ref["modes"] == list(MODES) and ref["data_revision"] == meta[ds+"_revision"],
                 "H3 manifest mismatch " + ds)
        for name in SOURCES:
            if name in ref["source"]:
                _require(ref["source"][name] == meta["source"][name], "Shared source mismatch " + name)
        fits = ref["fits"]
        _require(len(fits) == len(MODES)*len(SEEDS) and
                 {(r["mode"], r["seed"]) for r in fits} == {(m, s) for m in MODES for s in SEEDS},
                 "Incomplete H3 fits")
        for r in fits:
            _fit(r, 6, r["mode"])
        raw = z.read("labels.json")
        _require(_sha(raw) == POOLS[ds]["labels_sha256"], "H3 label digest mismatch " + ds)
        labels = json.loads(raw)
        scorer = Scorer(labels, BUDGET[ds])
        _require(len(labels) == POOLS[ds]["questions"] and scorer.n.sum() == POOLS[ds]["candidates"],
                 "H3 label counts")
        results = {}
        for arm in ANCHORS:
            rows = []
            for seed in SEEDS:
                key = f"artifacts/{arm}-{seed}.npz"
                with np.load(BytesIO(z.read(key)), allow_pickle=False) as a:
                    _require(np.array_equal(a["lengths"], scorer.n), "H3 lengths " + key)
                    rows.append(scorer(a["scores"]))
            results[arm] = np.stack(rows)
    return labels, scorer, results


def _predictions(z, key, r, scorer):
    raw = z.read(f"scores/{key}.npy")
    _require(_sha(raw) == r["digest"], "Score digest mismatch " + key)
    v = np.load(BytesIO(raw), allow_pickle=False)
    _require(isinstance(v, np.ndarray) and v.dtype == np.float32 and v.shape == (scorer.n.sum(),)
             and len(v) == r["count"] and np.isfinite(v).all(), "Invalid score array " + key)
    ds, arm, *seed = key.split("-")
    if arm in ("minilm", "bge"):
        _require(np.abs(v).max() <= 1.001, "Invalid cosine " + key)
    if arm in SINGLE:
        _require(r["seed"] == 42, "Unexpected fit seed " + key)
    if arm == "cage":
        _require(r["epochs"] == 50 and r["parse"] == "spaCy en_core_web_lg", "CAGE fit")
    if arm in ("setce", "combined", "paraset", "bear"):
        _require(r["budget"] == scorer.k, "Budget mismatch " + key)
        for _, _, ids in scorer.buckets:
            expected = np.arange(ids.shape[1])
            expected = expected + 1 if arm == "bear" else -expected[::-1]
            _require(np.all(np.sort(v[ids], axis=1) == expected), "Invalid rank permutation " + key)
    if arm == "paraset":
        _fit(r, 6, key)
        _require(r["dim"] == 768 and r["seed"] == int(seed[0]), "ParaSet fit " + key)
    if arm in ("setce", "combined"):
        _fit(r, 1, key)
        _require(r["dataset"] == ds and r["train_population"] == r["train_queries"] == TRAIN[ds]
                 and r["eval_queries"] == len(scorer.n) and r["candidates"] == len(v)
                 and r["train_sets"] >= TRAIN[ds] and r["eval_sets"] >= len(scorer.n),
                 "SetCE population " + key)
    return v


def _proposals(raw, scorer, para, combined=None):
    proposals = np.load(BytesIO(raw), allow_pickle=False)
    _require(proposals.shape == (len(scorer.n), 10, scorer.k) and proposals.dtype.kind == "i",
             "Invalid ParaSet proposal shape")
    start = total = 0
    for n, block in zip(scorer.n, proposals, strict=True):
        k = min(n, scorer.k)
        count = int((block[:, 0] >= 0).sum())
        live = block[:count, :k]
        _require(count and np.all(block[count:] == -1) and np.all(block[:, k:] == -1)
                 and np.all((live >= 0) & (live < n)) and np.all(np.diff(live, axis=1) > 0)
                 and len(np.unique(live, axis=0)) == count, "Invalid ParaSet proposals")
        _require(np.array_equal(live[0], np.flatnonzero(para[start:start+n] > -k)),
                 "ParaSet winner differs from first proposal")
        if combined is not None:
            winner = np.flatnonzero(combined[start:start+n] > -k)
            _require(np.any(np.all(live == winner, axis=1)), "Combined winner outside proposal set")
        total += count
        start += n
    return total


def _means(values, clusters, lengths):
    eligible = np.isfinite(values["hybrid"][0, :, 0])
    counts = dict(questions=len(clusters), clusters=len(set(clusters)), candidates=int(lengths.sum()),
                  eligible=int(eligible.sum()), eligible_clusters=len(set(clusters[eligible])))
    means, by_seed = {}, {}
    for arm, rows in values.items():
        seeds = SEEDS if arm in (*ANCHORS, "paraset") else (42,) if arm in SINGLE else ("fixed",)
        by_seed[arm] = {str(seed): {} for seed in seeds}
        means[arm] = {}
        for j, field in enumerate(FIELDS):
            data = rows[:, eligible, j] if j in (0, 4) else rows[:, :, j]
            per_seed = data.mean(1).tolist() if data.size else [None] * len(rows)
            means[arm][field] = float(np.mean(per_seed)) if data.size else None
            for seed, value in zip(seeds, per_seed, strict=True):
                by_seed[arm][str(seed)][field] = value
    return dict(counts=counts, means=means, by_seed=by_seed)


def _contrasts(values, clusters, musique):
    """Use a common bootstrap draw for every H3/H4 contrast in each population."""
    arms = [a for a in ARMS if a in values]
    contrasts = {a: {m: {} for m in arms} for a in ANCHORS}
    if not arms:
        return contrasts
    shape = values["hybrid"].shape
    lhs = np.stack([values[a] for a in ANCHORS], axis=2)
    rhs = np.stack([np.broadcast_to(values[m], shape) for m in arms], axis=2)
    delta = lhs[:, :, :, None] - rhs[:, :, None, :]
    eligible = np.isfinite(values["hybrid"][0, :, 0])
    masks = [(eligible, [0, 4]), (np.ones(len(clusters), bool), [1, 2, 3])]
    if eligible.all():
        masks = [(eligible, list(range(len(FIELDS))))]
    for use, cols in masks:
        if not use.any():
            continue
        pairs = delta[:, use][..., cols]
        limits = intervals(pairs, clusters[use])
        if musique and 0 in cols:
            sensitivity = intervals(pairs[..., cols.index(0)], np.arange(use.sum()))
        for i, anchor in enumerate(ANCHORS):
            for j, arm in enumerate(arms):
                for c, field in enumerate(cols):
                    diff = pairs[:, :, i, j, c]
                    per_seed = diff.mean(1)
                    low, high = limits[:, i, j, c]
                    better, worse = int((diff > 1e-10).sum()), int((diff < -1e-10).sum())
                    entry = dict(points=float(per_seed.mean()), low=float(low), high=float(high),
                                 paired_seed_points=per_seed.tolist(), wins=int((per_seed > 1e-10).sum()),
                                 questions=int(use.sum()), better=better, worse=worse,
                                 tied=int(diff.size)-better-worse)
                    if musique and field == 0:
                        entry.update(query_low=float(sensitivity[0, i, j]),
                                     query_high=float(sensitivity[1, i, j]))
                    contrasts[anchor][arm][FIELDS[field]] = entry
    return contrasts


def _dataset(z, runs, ds, meta):
    path = runs/f"TAN-h3-{ds}.zip"
    labels, scorer, values = _reference(path, ds, meta)
    records = meta["records"]
    scores = {k: _predictions(z, k, r, scorer) for k, r in records.items() if k.startswith(ds+"-")}
    proposals = None
    if f"{ds}-paraset-42" in scores:
        raw = z.read(f"scores/{ds}-paraset-42-sets.npy")
        total = _proposals(raw, scorer, scores[f"{ds}-paraset-42"], scores.get(ds+"-combined"))
        proposals = dict(count=total, sha256=_sha(raw))
        if ds+"-combined" in scores:
            combined, separate = records[ds+"-combined"], records[ds+"-setce"]
            _require(combined["eval_sets"] == total and combined["proposals_per_query"] == 10 and
                     all(combined[k] == separate[k] for k in ("parameters", "losses", "train_sets")),
                     "Combined proposal count or shared SetCE fit mismatch")
    for arm in ARMS:
        keys = _keys(ds, arm)
        # Ignore incomplete seed grids even when --allow-partial is set.
        if all(key in scores for key in keys):
            values[arm] = np.stack([scorer(scores[key]) for key in keys])

    clusters = np.array([str(r["cluster"]) for r in labels])
    result = _means(values, clusters, scorer.n)
    result.update(run_sha256=_sha(path.read_bytes()), labels_sha256=POOLS[ds]["labels_sha256"],
                  budget=scorer.k, proposals=proposals, by_hop={},
                  contrasts=_contrasts(values, clusters, ds == "musique"))
    if ds == "musique":
        hops = np.array([r["hops"] for r in labels])
        for hop in np.unique(hops):
            use = hops == hop
            subset = _means({m: v[:, use] for m, v in values.items()}, clusters[use], scorer.n[use])
            result["by_hop"][str(hop)] = dict(counts=subset["counts"], means=subset["means"])
    return result


def analyze(archive, runs, source, allow_partial=False):
    archive, runs, source = map(Path, (archive, runs, source))
    with ZipFile(archive) as z:
        meta, complete, missing = _manifest(z, source, allow_partial)
        results = {ds: _dataset(z, runs, ds, meta) for ds in BUDGET}
    bootstrap = dict(draws=REPEATS, seed=RNG_SEED, confidence=.95, exploratory=True,
                     direction="H3 anchor minus H4 comparator in percentage points",
                     method="Paired percentile, resample clusters and fitted seeds independently",
                     clusters=dict(qasper="paper", musique="first decomposition component"),
                     fitted_seeds=list(SEEDS), paired_h4=["paraset"], fixed_h4=list(FROZEN),
                     single_seed_h4={name: 42 for name in SINGLE},
                     caveat="Fixed and single-seed H4 results repeat unchanged across H3 seeds. "
                            "Intervals omit their training variability.",
                     sensitivity="MuSiQue complete query_low/high resample questions and seeds",
                     units="better/tied/worse count question-seed pairs. wins counts seeds.")
    return dict(archive_sha256=_sha(archive.read_bytes()), manifest=meta, complete=complete,
                missing=missing, bootstrap=bootstrap, results=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    for option in ("runs", "source", "out"):
        cli.add_argument("--"+option, type=Path, required=True)
    cli.add_argument("--allow-partial", action="store_true",
                     help="Report available arms and explicitly flag incomplete exports")
    args = cli.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.resolve() == (args.source/"models.json").resolve():
        cli.error("Choose a separate JSON output")
    try:
        result = analyze(args.archive, args.runs, args.source, args.allow_partial)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print("COMPLETE" if result["complete"] else "PARTIAL", "missing", result["missing"])
        for ds, report in result["results"].items():
            print(ds, "complete", {k: round(v["complete"], 2) for k, v in report["means"].items()})
    except (ValueError, TypeError, KeyError, OSError, BadZipFile) as error:
        raise SystemExit(f"FAIL: {error}") from error
