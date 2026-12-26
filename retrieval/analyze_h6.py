"""Verify the H6 export and score the predeclared paired one-step comparisons.

python retrieval/analyze_h6.py --runs runs --out h6diag
python retrieval/analyze_h6.py --replay h6diag --out h6check

The first command needs TAN-h6-40.zip and the two TAN-h5-*.zip archives.
Only the anonymous NPZs and provenance.json are needed for the second one.
No model imports, executable pickles, text or external requests are needed.
"""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from analyze_h3 import FIELDS, REPEATS, RNG_SEED, SEEDS, Scorer, intervals
from analyze_h4 import POOLS, _members, _require, _sha
import analyze_h5 as h5
from h6_diagnostics import Walk, ranks_and_finish


ARMS = {"musique": ("destination", "lexical", "setce"),
        "qasper": ("destination", "lexical"),
        "hotpot": ("learned1", "equal1", "destination")}
BUDGET = {"musique": 4, "qasper": 3, "hotpot": 4}
REFERENCE = ("learned1", "equal1")
JOBS = {(d, m, s) for d in ARMS for m in ARMS[d] for s in SEEDS}
HOT_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"


def methods(ds):
    return (*REFERENCE, *("joint" if m == "setce" else m for m in ARMS[ds] if m not in REFERENCE))


def write(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def arrays(raw):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        _require(len(z.files) == len(set(z.files)), "Duplicate NPZ member")
        return dict(z)


def validate(z, source=None):
    files = _members(z)
    meta = json.loads(z.read("manifest.json"))
    _require(meta["seeds"] == list(SEEDS) and meta["token_limit"] == 256 and
             meta["lr"] == .002 and set(meta["datasets"]) == set(ARMS), "H6 settings")
    schedule = [tuple(t) for t in meta["schedule"]]
    fits = {(r["dataset"], r["mode"], r["seed"]):r for r in meta["fits"]}
    _require(len(schedule) == len(meta["fits"]) == len(JOBS) and
             set(schedule) == set(fits) == JOBS, "Incomplete or repeated H6 job grid")
    expected = {"manifest.json"} | {f"{ds}/{name}" for ds in ARMS
                                     for name in ("labels.json", "replay.npz")}
    for ds, mode, seed in JOBS:
        info = meta["datasets"][ds]
        r = fits[ds, mode, seed]
        _require(info["budget"] == BUDGET[ds] and r["epochs"] == len(r["losses"]) == 6 and
                 r["train_queries"] == info["info"]["train"]["questions"] and
                 np.isfinite(r["losses"]).all() and r["parameters"] > 0, "Fit settings")
        if mode != "setce":
            _require(0 < r["sender_delta_l2"] < math.inf, "Sender did not update")
        expected.update(f"{ds}/{mode}-{seed}.{suffix}" for suffix in ("npz", "safetensors"))
    _require(files == expected, "Unexpected H6 archive contents")
    if source:
        _require({"h6_run.py", "h6_hotpot.py", "h6_setce.py"} <= set(meta["source"]),
                 "No H6 runner fingerprints")
        for name, digest in meta["source"].items():
            _require(Path(name).name == name and name.endswith(".py") and
                     h5._digest(source/name) == digest, f"Training code differs for {name}")
    return meta, fits


def anonymize(labels, scorer):
    starts = scorer.n.cumsum() - scorer.n
    gold = scorer.gold[np.repeat(np.arange(len(labels)), scorer.n),
                       np.arange(scorer.n.sum()) - np.repeat(starts, scorer.n)]
    return dict(lengths=scorer.n, gold=gold, owners=scorer.owners, refs=scorer.refs,
                cluster=np.unique([str(r["cluster"]) for r in labels], return_inverse=True)[1],
                singleton=np.array([r["singleton"] for r in labels], bool), seeds=np.array(SEEDS))


def reconstruct(data, k):
    """Undo only the duplicate-first padding used by the reference scorer."""
    n = data["lengths"]
    _require(tuple(data["seeds"]) == SEEDS and len(n) and n.min() >= 1 and
             n.shape == data["cluster"].shape == data["singleton"].shape and
             data["gold"].shape == (n.sum(),), "Invalid anonymous grid")
    _require(data["refs"].shape == (len(data["owners"]), k)
             and np.all((data["owners"] >= 0) & (data["owners"] < len(n))), "Invalid reference index")
    flags = np.split(data["gold"], np.cumsum(n)[:-1])
    labels = [dict(n=len(f), gold=np.flatnonzero(f).tolist(), groups=[]) for f in flags]
    for owner, group in zip(data["owners"], data["refs"]):
        labels[owner]["groups"].append(list(dict.fromkeys(group.tolist())))
    s = Scorer(labels, k)
    _require(np.array_equal(s.refs, data["refs"]) and np.array_equal(s.owners, data["owners"]),
             "Invalid reference padding")
    return s, np.array([min(map(len, r["groups"]), default=0) for r in labels])


def references(old, ds, meta, labels, replay, scorer, audit):
    """Verify original H5 alignment and recover the already fitted comparison arms."""
    h5._grid(old, ds, POOLS[ds]["labels_sha256"])
    prior = json.loads(old.read("manifest.json"))
    _require(all(prior[key] == meta[key] for key in ("encoder", "encoder_revision", "token_limit", "lr")),
             "H5 encoder or optimizer differs")
    _require(prior["data"] == meta["datasets"][ds]["info"] and
             prior["data"]["validation"] == POOLS[ds], "H5 and H6 populations differ")
    _require(json.loads(old.read("labels.json")) == labels, "H5 label ordering differs")
    raw = old.read("embeddings.npz")
    _require(_sha(raw) == prior["embeddings_sha256"], "H5 embedding digest differs")
    emb = arrays(raw)
    _require(np.array_equal(emb["ids"], replay["ids"]), "Different embedding IDs")
    err = float(np.abs(emb["vectors"]-replay["vectors"]).max())
    _require(err < 1e-4, "Different frozen validation embeddings")
    audit["max_embedding_difference"] = err
    recorded = {(r["mode"], r["seed"]):r for r in prior["fits"]}
    predictions = {}
    for mode in REFERENCE:
        rows = []
        for seed in SEEDS:
            pred = arrays(old.read(f"artifacts/{mode}-{seed}.npz"))
            _require(np.array_equal(pred["lengths"], scorer.n) and
                     np.array_equal(pred["scores"], pred[mode]) and
                     np.array_equal(pred["edges"], replay["edges"]), "Different H5 graph or scores")
            rows.append(pred["scores"])
        predictions[mode] = np.stack(rows)
    return predictions, recorded


def check_scores(record, mode, scorer, replay):
    _require(np.array_equal(record["lengths"], scorer.n), "Different candidate counts")
    scores = record["scores"]
    _require(scores.shape == (scorer.n.sum(),) and scores.dtype == np.float32 and
             np.isfinite(scores).all(), "Invalid scores")
    if mode == "setce":
        _require(record["singletons"].shape == scores.shape and np.isfinite(record["singletons"]).all(),
                 "Invalid singleton scores")
        for _, _, ids in scorer.buckets:
            _require((np.sort(-scores[ids], axis=1) == np.arange(ids.shape[1])).all(),
                     "Joint selection is not a permutation")
        return 0.
    _require(np.array_equal(record["edges"], replay["edges"]), "Different transfer graph")
    w = Walk(record["base"], record["edges"], record["weights"], scorer.n)
    error = float(np.max(np.abs(w.forward(w.mass, 1)-scores)))
    _require(error < 5e-5, "One-step score replay failed")
    if mode in ("equal1", "lexical"):
        live = replay["edges"] >= 0
        f = replay["attributes"]
        raw = 2*(f[..., 0]+f[..., 1])+f[..., 2]+f[..., 3]+f[..., 4]+f[..., 5]+.25*f[..., 6]
        weights = np.exp(np.where(live, raw, -np.inf)) if mode == "lexical" else live
        expected = weights / np.maximum(1., weights.sum(1, keepdims=True))
        _require(np.allclose(record["weights"], expected, atol=1e-6, rtol=0.), "Routing mismatch")
    return error


def extract(z, ds, meta, fits, runs, folder):
    info = meta["datasets"][ds]["info"]
    val = info["validation"]
    raw = z.read(ds+"/labels.json")
    _require(_sha(raw) == val["labels_sha256"], "Labels digest mismatch")
    labels = json.loads(raw)
    s = Scorer(labels, BUDGET[ds])
    anon = anonymize(labels, s)
    replay = arrays(z.read(ds+"/replay.npz"))
    _require(len(labels) == val["questions"] and int(s.n.sum()) == val["candidates"] and
             np.array_equal(s.n, replay["lengths"]) and np.array_equal(replay["y"], anon["gold"]) and
             np.array_equal(np.unique(np.r_[replay["qi"], replay["pi"]]), replay["ids"]) and
             replay["vectors"].shape == (len(replay["ids"]), 384) and
             np.allclose(np.linalg.norm(replay["vectors"], axis=1), 1., atol=1e-3), "Invalid replay inputs")
    audit = dict(info=info, max_score_error=0.)
    if ds == "hotpot":
        excluded = sum(val["excluded"].values())
        _require(info["revision"] == HOT_REVISION and info["train"]["questions"] == 20000 and
                 val["source_rows"] == 7405 == len(labels)+excluded and val["sampled_out"] == 0 and
                 val["trivial_at_four"] == int((s.n <= 4).sum()) and s.eligible.all() and
                 val["clusters"] == len(np.unique(anon["cluster"])) and (s.g == 2).all()
                 and all(len(r["groups"]) == 1 and len(r["groups"][0]) == 2 for r in labels),
                 "Invalid HotpotQA population")
    else:
        old_path = runs/f"TAN-h5-{ds}.zip"
        with ZipFile(old_path) as old:
            earlier, prior = references(old, ds, meta, labels, replay, s, audit)
        audit["h5_sha256"] = h5._digest(old_path)
        anon.update(earlier)
    speed = {}
    for mode in ARMS[ds]:
        name = "joint" if mode == "setce" else mode
        rows = []
        for seed in SEEDS:
            cfg = fits[ds, mode, seed]
            path = f"{ds}/{mode}-{seed}"
            raw = z.read(path+".npz")
            _require(_sha(raw) == cfg["predictions_sha256"] and
                     _sha(z.read(path+".safetensors")) == cfg["weights_sha256"], "Fit digest mismatch "+path)
            record = arrays(raw)
            replay_error = check_scores(record, mode, s, replay)
            audit["max_score_error"] = max(audit["max_score_error"], replay_error)
            rows.append(record["scores"])
            if mode == "setce":
                _require(cfg["valid_sets"] == sum(math.comb(int(n), 4) for n in s.n)
                         and cfg["budget"] == 4 and cfg["listwise_warmup_epochs"] == 1 and
                         cfg["token_limit"] == 256 and cfg["encoder_trainable"] is False,
                         "Joint search settings")
                audit["exhaustive_sets"] = cfg["valid_sets"]
            speed.setdefault(name, []).append({k:cfg[k] for k in
                  ("seed", "benchmark", "parameters", "fit_seconds", "eval_seconds")})
            if "tan1_benchmark" in cfg:
                _require(ds == "musique" and mode == "destination" and
                         cfg["tan1_sha256"] == prior["learned1", seed]["weights_sha256"],
                         "Invalid reference checkpoint benchmark")
                speed.setdefault("learned1", []).append(dict(seed=seed,
                    benchmark=cfg["tan1_benchmark"], parameters=prior["learned1", seed]["parameters"]))
        anon[name] = np.stack(rows)
    path = folder/f"{ds}.npz"
    np.savez_compressed(path, **anon)
    return dict(anonymous_sha256=h5._digest(path), audit=audit, speed=speed)


def efficiency(records):
    """Median of per-model medians. All resident input batches must match."""
    result, conditions = {}, set()
    for name, items in records.items():
        _require([r["seed"] for r in items] == list(SEEDS) and
                 len({r["parameters"] for r in items}) == 1, "Benchmark seed or parameter mismatch")
        latency, extra = [], []
        for row in items:
            m = row["benchmark"]
            t = np.asarray(m["samples_ms"])
            _require(m["warmup"] == 3 and m["repeats"] == len(t) == 10 and
                     np.isfinite(t).all() and (t > 0).all() and
                     np.isclose(np.median(t), m["median_ms"]), "Benchmark sample mismatch")
            conditions.add((m["queries"], m["candidates"], m["padded_width"], m["device"]))
            latency.append(m["median_ms"])
            if m["peak_extra_bytes"] is not None:
                extra.append(m["peak_extra_bytes"]/2**20)
        _require(len(conditions) == 1 and len(extra) in (0, len(SEEDS)), "Benchmark batch mismatch")
        n, count, width, device = next(iter(conditions))
        ms = float(np.median(latency))
        result[name] = entry = dict(parameters=items[0]["parameters"], device=device,
            queries=n, candidates=count, padded_width=width, median_batch_ms=ms,
            seed_medians_ms=latency, queries_per_second=n*1000/ms,
            median_peak_extra_mib=float(np.median(extra)) if extra else None)
        if "fit_seconds" in items[0]:
            entry.update(median_training_seconds=float(np.median([r["fit_seconds"] for r in items])),
                         median_validation_seconds=float(np.median([r["eval_seconds"] for r in items])))
    return result


def compare(values, clusters, fields):
    """Paired differences in percentage points, learned1 minus each control."""
    others = [name for name in values if name != "learned1"]
    delta = np.stack([values["learned1"] - values[k] for k in others], axis=2)
    _require(np.isfinite(delta).all() and len(clusters) == delta.shape[1] > 0, "Invalid metric cohort")
    limits = intervals(delta, clusters)
    means = {name:dict(zip(fields, v.mean(1).mean(0).tolist())) for name, v in values.items()}
    contrasts = {}
    for j, name in enumerate(others):
        contrasts[name] = {}
        for k, field in enumerate(fields):
            diff = delta[:, :, j, k]
            per_seed = diff.mean(1)
            better, worse = int((diff > 1e-10).sum()), int((diff < -1e-10).sum())
            contrasts[name][field] = dict(points=float(per_seed.mean()), low=float(limits[0,j,k]),
                high=float(limits[1,j,k]), questions=len(clusters), paired_seed_points=per_seed.tolist(),
                wins=int((per_seed > 1e-10).sum()), better=better, worse=worse,
                tied=int(diff.size)-better-worse)
    return means, contrasts


def summarize(ds, data):
    s, support = reconstruct(data, BUDGET[ds])
    clusters = data["cluster"]
    values, finish = {}, {}
    for key in methods(ds):
        scores = data[key]
        _require(scores.shape == (len(SEEDS), s.n.sum()), "Inconsistent prediction grid")
        values[key] = np.stack([s(row) for row in scores])
        finish[key] = np.stack([ranks_and_finish(s, row)[1] for row in scores])
        for k, i in ((s.k, 0), (5, 4)):
            hit = np.where(s.eligible, (finish[key] <= k)*100., np.nan)
            _require(np.array_equal(hit, values[key][:,:,i], equal_nan=True), "Mismatched ranks")

    def cohort(use):
        eligible = use & s.eligible
        counts = dict(questions=int(use.sum()), eligible=int(eligible.sum()), candidates=int(s.n[use].sum()),
                      clusters=len(np.unique(clusters[use])), eligible_clusters=len(np.unique(clusters[eligible])))
        masks = [(use, [1, 2, 3]), (eligible, [0, 4])]
        if np.array_equal(use, eligible):
            masks = [(use, list(range(len(FIELDS))))]
        means = {name:{} for name in values}
        contrasts = {name:{} for name in values if name != "learned1"}
        for mask, cols in masks:
            subset = {name:v[:,mask][:,:,cols] for name,v in values.items()}
            a, b = compare(subset, clusters[mask], [FIELDS[i] for i in cols])
            for name in means:
                means[name].update(a[name])
            for name in contrasts:
                contrasts[name].update(b[name])
        by_seed = {name:{str(seed):dict(zip(FIELDS, v.tolist())) for seed, v in
                         zip(SEEDS, np.nanmean(arr[:,use], axis=1))} for name, arr in values.items()}
        budgets = {}
        # Use a shared draw for all cutoffs with exactly the same eligible cohort.
        groups = {}
        for k in range(2, 7):
            mask = eligible & (support <= k)
            if mask.any():
                groups.setdefault(mask.tobytes(), (mask, []))[1].append(k)
        for mask, ks in groups.values():
            # The joint scorer optimizes a single 4-set. Its within-set ordering
            # and singleton fallback are not reoptimized at alternate budgets.
            subset = {name:100.*(f[:,mask,None] <= np.array(ks)) for name, f in finish.items()
                      if name != "joint"}
            a, b = compare(subset, clusters[mask], ks)
            for k in ks:
                budgets[str(k)] = dict(questions=int(mask.sum()),
                    means={name:r[k] for name,r in a.items()},
                    contrasts={name:r[k] for name,r in b.items()})
        return dict(counts=counts, means=means, by_seed=by_seed, contrasts=contrasts, budgets=budgets)

    result = cohort(np.ones(len(s.n), bool))
    result["budget"] = s.k
    result["by_support"] = {}
    for h in np.unique(support[s.eligible]):
        if (support == h).all():
            # Avoid duplicating the large HotpotQA result in memory while serializing.
            result["by_support"][str(h)] = {k:v for k,v in result.items() if k != "by_support"}
        else:
            result["by_support"][str(h)] = cohort(support == h)
    if ds == "hotpot":
        result["nontrivial"] = cohort(s.n > 4)
    if ds == "qasper":
        use = s.eligible & ~data["singleton"]
        if use.any():
            result["without_singleton"] = cohort(use)
    return result


GUIDE = """# H6 paired outcomes

Run `python retrieval/analyze_h6.py --replay h6diag --out check` with Python
3.11+ and NumPy. Use the local scripts analyze_h3, analyze_h4, analyze_h5,
analyze_repeats and h6_diagnostics. The report in check/summary.json should
match h6diag/summary.json up to floating-point differences.

Each NPZ contains five score vectors per method. A vector concatenates pools
in validation order. Split it at the cumulative lengths, excluding the last
offset. Gold is the flattened binary union of annotated paragraphs. Owners
are zero-based question indices for the rows of refs. Each reference lists
local paragraph indices and repeats its first member for padding. Cluster
IDs are relabeled integer ordinals. No model weights, original identifiers,
embeddings or text are needed for metric replay. The timing statistics use
the recorded measurements in provenance.json.

Learned1 denotes TAN-1, equal1 the retrained equal-weight control and joint
the new matched-input SetCE-style passage scorer. The latter optimizes four
passages. Its other metrics use singleton order inside the selected set and
then in its complement. The cutoff sweep excludes joint. MuSiQue and
QASPER reuse the five original learned1 and equal1 fits. HotpotQA uses new
fits for all three methods. The reported contrasts are TAN-1 minus each
control in percentage points.
"""


def export(runs, archive, folder, source=None):
    with ZipFile(archive) as z:
        meta, fits = validate(z, source)
        audit = dict(archive_sha256=h5._digest(archive), manifest_sha256=_sha(z.read("manifest.json")),
                     source=meta["source"], calls=meta["calls"], datasets={})
        for ds in ARMS:
            print("Verifying", ds, flush=True)
            audit["datasets"][ds] = extract(z, ds, meta, fits, runs, folder)
    write(folder/"provenance.json", audit)
    (folder/"README.md").write_text(GUIDE, encoding="utf8")


def replay(folder):
    audit = json.loads((folder/"provenance.json").read_bytes())
    result = dict(fits=len(JOBS), seeds=list(SEEDS), anchor="learned1",
        labels=dict(learned1="TAN-1", equal1="Equal-1", destination="Destination-only",
                    lexical="Fixed lexical weighting", joint="SetCE-style joint passage scorer"),
        primary="HotpotQA Complete@4 on all eligible validation pools, sensitivity n > 4.",
        contrast="TAN-1 minus each control in percentage points",
        bootstrap=dict(draws=REPEATS, seed=RNG_SEED, confidence=.95,
            clusters=dict(qasper="paper", musique="first decomposition component",
                          hotpot="normalized question"),
            method="Paired percentile. Independently resample question clusters and model seeds.",
            caveat="Unadjusted exploratory intervals. Reuse of development data is not corrected."),
        support="Smallest eligible reference. Each budget excludes references too large to fit.",
        joint="Optimized for K=4. Other cutoffs use the within-set and fallback singleton order.",
        timing="Synchronized batch ranking with cached inputs. Median of five seed medians. "
               "Peak memory is incremental tensor allocation above the resident model and inputs.",
        provenance_sha256=h5._digest(folder/"provenance.json"), archive_sha256=audit["archive_sha256"],
        recorded_seconds=sum(c["seconds"] for c in audit["calls"]), results={})
    for ds in ARMS:
        path = folder/f"{ds}.npz"
        info = audit["datasets"][ds]
        _require(h5._digest(path) == info["anonymous_sha256"], "Anonymous outcome digest mismatch")
        print("Scoring", ds, flush=True)
        stats = summarize(ds, arrays(path.read_bytes()))
        stats["efficiency"] = efficiency(info["speed"])
        stats["audit"] = info["audit"]
        result["results"][ds] = stats
        print(ds, {name:round(row["complete"], 3) for name,row in stats["means"].items()}, flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument("--runs", type=Path)
    options.add_argument("--replay", type=Path)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--source", type=Path, help="Optionally verify all training-source byte hashes")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.runs:
        export(args.runs, args.archive or args.runs/"TAN-h6-40.zip", args.out, args.source)
    elif args.archive or args.source:
        cli.error("--archive and --source require --runs")
    write(args.out/"summary.json", replay(args.replay or args.out))
