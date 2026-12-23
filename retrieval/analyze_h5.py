"""Score the four H5 fits and frozen interventions against matched H3 and H4 runs.

Run from the repository root with
python retrieval/analyze_h5.py --runs runs/archives --out runs/h5.json

The archive directory must contain TAN-h3-{qasper,musique}.zip,
TAN-h4-{complete,repeats}.zip and TAN-h5-{qasper,musique}.zip. For fresh
reference runs pass --reference with the output of analyze_repeats.py.
Use --h5-only to score the two new archives without the older runs.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from analyze_h3 import FIELDS, REPEATS, RNG_SEED, SEEDS, intervals
import analyze_h4 as h4
from analyze_h4 import _require, _sha
from analyze_repeats import _repeat_scores


REFERENCE = Path(__file__).resolve().parents[1]/"results/retrieval/comparisons/analysis.json"
MODES = ("learned3", "equal3", "learned1", "equal1")
ANCHOR = MODES[0]
FROZEN = {f"frozen_{key}": key for key in ("base", "equal1", "equal3", "learned1")}
REFERENCE_ARMS = {"h3_hybrid": "hybrid", "h3_uniform": "uniform", "setce": "setce"}
ARMS = (*MODES, *FROZEN, *REFERENCE_ARMS)
FACTORS = {
    "weighting": "Mean of learned minus equal for one and three steps",
    "depth": "Mean of three minus one step for learned and equal transfer",
    "interaction": "(learned3 minus equal3) minus (learned1 minus equal1)",
}


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_inputs(runs, reference):
    _require(reference["complete"] and not reference["missing"] and
             reference["supplement"]["status"] == "complete", "Incomplete reference analysis")
    expected = {"TAN-h4-complete.zip": reference["archive_sha256"],
                "TAN-h4-repeats.zip": reference["supplement_sha256"]}
    for ds in h4.BUDGET:
        old = reference["results"][ds]
        _require(old["labels_sha256"] == h4.POOLS[ds]["labels_sha256"],
                 f"Reference label digest mismatch for {ds}")
        expected[f"TAN-h3-{ds}.zip"] = old["run_sha256"]
    for name, digest in expected.items():
        _require(_digest(runs/name) == digest, "Reference archive digest mismatch for " + name)
    return expected


def _references(runs, reference, ds, main, extra):
    primary = reference["manifest"]
    labels, scorer, prior = h4._reference(runs/f"TAN-h3-{ds}.zip", ds, primary)
    first = f"{ds}-setce"
    scores = [h4._predictions(main, first, primary["records"][first], scorer)]
    scores.extend(_repeat_scores(extra, ds, "setce", seed, primary,
                                 reference["supplement"], scorer) for seed in SEEDS[1:])
    prior["setce"] = np.stack([scorer(s) for s in scores])
    values = {new: prior[old] for new, old in REFERENCE_ARMS.items()}
    # Replay the archived scores instead of treating published means as paired data.
    for name, old in REFERENCE_ARMS.items():
        table = reference["results"][ds]["by_seed"][old]
        expected = [[table[str(seed)][field] for field in FIELDS] for seed in SEEDS]
        _require(np.allclose(np.nanmean(values[name], axis=1), expected, rtol=0, atol=1e-8),
                 f"Reference scores differ for {ds} {name}")
    return labels, scorer, values


def _grid(archive, dataset, label_digest):
    members = h4._members(archive)
    raw = archive.read("manifest.json")
    meta = json.loads(raw)
    _require(meta["dataset"] == dataset and meta["budget"] == h4.BUDGET[dataset],
             "H5 dataset or budget mismatch")
    _require(meta["seeds"] == list(SEEDS) and meta["modes"] == list(MODES),
             "H5 seed or mode order mismatch")
    jobs = {(m, s) for m in MODES for s in SEEDS}
    fits = meta["fits"]
    _require(len(fits) == len(jobs) and {(r["mode"], r["seed"]) for r in fits} == jobs,
             "Incomplete or duplicated H5 fits")
    files = {"embeddings.npz"} | {f"artifacts/{m}-{s}.npz" for m, s in jobs}
    _require({n for n in members if n.endswith(".npz")} == files,
             "Incomplete or unexpected H5 prediction files")
    _require(_sha(archive.read("labels.json")) == label_digest, "H5 labels or order differ from H3")
    for fit in fits:
        path = f"artifacts/{fit['mode']}-{fit['seed']}.npz"
        _require(_sha(archive.read(path)) == fit["predictions_sha256"], "H5 prediction digest mismatch")
    return _sha(raw)


def _predictions(archive, mode, seed, scorer):
    key = f"artifacts/{mode}-{seed}.npz"
    with np.load(BytesIO(archive.read(key)), allow_pickle=False) as record:
        required = {"scores", "base", *MODES, "edges", "weights", "lengths"}
        _require(required <= set(record.files) and len(record.files) == len(set(record.files)),
                 "Missing or duplicate predictions in " + key)
        _require(np.array_equal(record["lengths"], scorer.n), "Candidate lengths differ in " + key)
        size = int(scorer.n.sum())
        arrays = {}
        for field in ("scores", "base", *MODES):
            data = record[field]
            _require(data.dtype.kind == "f" and data.shape == (size,) and np.isfinite(data).all(),
                     f"Invalid {field} array in {key}")
            arrays[field] = data
    _require(np.array_equal(arrays["scores"], arrays[mode]), "Wrong active mode in " + key)
    result = {mode: scorer(arrays["scores"])}
    if mode == ANCHOR:
        result.update({name: scorer(arrays[field]) for name, field in FROZEN.items()})
    return result


def _effects(values):
    """Paired contrasts and the two-by-two interaction for every seed and question."""
    contrasts = {arm: values[ANCHOR] - values[arm] for arm in values if arm != ANCHOR}
    w1 = values["learned1"] - values["equal1"]
    w3 = contrasts["equal3"]
    factors = dict(weighting=(w3 + w1)/2,
                   depth=(contrasts["learned1"] + values["equal3"] - values["equal1"])/2,
                   interaction=w3 - w1)
    return {**contrasts, **factors}


def _summary(values, clusters, lengths, musique=False):
    """Use identical cluster and seed draws across methods within a population."""
    eligible = np.isfinite(values[ANCHOR][0, :, 0])
    counts = dict(questions=len(clusters), clusters=len(set(clusters)), candidates=int(lengths.sum()),
                  eligible=int(eligible.sum()), eligible_clusters=len(set(clusters[eligible])))
    _require(counts["eligible"] > 0, "No eligible support sets")
    masks = [(eligible, [0, 4]), (np.ones(len(clusters), bool), [1, 2, 3])]
    if eligible.all():
        masks = [(eligible, list(range(len(FIELDS))))]
    means, by_seed = {}, {}
    for name in values:
        rows = np.nanmean(values[name], axis=1)
        means[name] = dict(zip(FIELDS, rows.mean(axis=0).tolist()))
        by_seed[name] = {str(s): dict(zip(FIELDS, row.tolist()))
                         for s, row in zip(SEEDS, rows, strict=True)}

    effects = _effects(values)
    delta = np.stack(list(effects.values()), axis=2)
    summaries = {name: {} for name in effects}
    for use, columns in masks:
        batch = delta[:, use][..., columns]
        _require(np.isfinite(batch).all(), "Inconsistent metric eligibility")
        bounds = intervals(batch, clusters[use])
        if musique and 0 in columns:
            sensitivity = intervals(batch[..., columns.index(0)], np.arange(use.sum()))
        for j, name in enumerate(effects):
            for i, col in enumerate(columns):
                diff = batch[:, :, j, i]
                per_seed = diff.mean(axis=1)
                better = int((diff > 1e-10).sum())
                worse = int((diff < -1e-10).sum())
                low, high = bounds[:, j, i]
                entry = dict(points=float(per_seed.mean()), low=float(low), high=float(high),
                             paired_seed_points=per_seed.tolist(), wins=int((per_seed > 1e-10).sum()),
                             questions=int(use.sum()), better=better, worse=worse,
                             tied=diff.size - better - worse)
                if musique and col == 0:
                    entry.update(query_low=float(sensitivity[0, j]), query_high=float(sensitivity[1, j]))
                summaries[name][FIELDS[col]] = entry
    factorial = {name: summaries.pop(name) for name in FACTORS}
    return dict(counts=counts, means=means, by_seed=by_seed, contrasts=summaries, factorial=factorial)


def _dataset(runs, ds, reference, main, extra):
    path = runs/f"TAN-h5-{ds}.zip"
    if reference is None:
        old = h4.POOLS[ds]
        with ZipFile(path) as archive:
            labels = json.loads(archive.read("labels.json"))
        scorer = h4.Scorer(labels, h4.BUDGET[ds])
        values = {}
    else:
        labels, scorer, values = _references(runs, reference, ds, main, extra)
        old = reference["results"][ds]
    with ZipFile(path) as archive:
        manifest = _grid(archive, ds, old["labels_sha256"])
        for mode in MODES:
            rows = [_predictions(archive, mode, seed, scorer) for seed in SEEDS]
            for name in rows[0]:
                values[name] = np.stack([r[name] for r in rows])
    clusters = np.array([str(r["cluster"]) for r in labels])
    result = _summary(values, clusters, scorer.n, ds == "musique")
    if reference is not None:
        _require(result["counts"] == old["counts"], "Different reference counts for " + ds)
    result.update(budget=scorer.k, run_sha256=_digest(path), manifest_sha256=manifest,
                  archived_run_sha256=old.get("run_sha256"), labels_sha256=old["labels_sha256"],
                  by_hop={})

    def subset(mask):
        return _summary({name: x[:, mask] for name, x in values.items()},
                        clusters[mask], scorer.n[mask], ds == "musique")

    if ds == "musique":
        hops = np.array([r["hops"] for r in labels])
        for h in np.unique(hops):
            result["by_hop"][str(h)] = subset(hops == h)
    else:
        use = scorer.eligible & ~np.array([r["singleton"] for r in labels], dtype=bool)
        if use.any():
            result["without_singleton"] = subset(use)
    return result


def analyze(runs, reference=REFERENCE):
    runs = Path(runs)
    if reference is None:
        digests = {}
        results = {ds: _dataset(runs, ds, None, None, None) for ds in h4.BUDGET}
    else:
        raw = Path(reference).read_bytes()
        previous = json.loads(raw)
        digests = _check_inputs(runs, previous)
        with ZipFile(runs/"TAN-h4-complete.zip") as main, ZipFile(runs/"TAN-h4-repeats.zip") as extra:
            results = {ds: _dataset(runs, ds, previous, main, extra) for ds in h4.BUDGET}
    for ds, result in results.items():
        digests[f"TAN-h5-{ds}.zip"] = result["run_sha256"]
    bootstrap = dict(draws=REPEATS, seed=RNG_SEED, confidence=.95, exploratory=True,
                     direction="learned3 minus comparator in percentage points",
                     method="Paired percentile, resample clusters and fitted seeds independently",
                     clusters=dict(qasper="paper", musique="first decomposition component"),
                     sensitivity="MuSiQue complete query_low/high resample questions and seeds",
                     units="better/tied/worse count question-seed pairs. wins counts seeds.",
                     caveat="Subgroup intervals use within-group draws. No multiplicity correction.")
    return dict(complete=True, anchor=ANCHOR, modes=list(MODES), seeds=list(SEEDS),
                frozen=FROZEN, reference_arms=REFERENCE_ARMS if reference else {},
                factorial_definitions=FACTORS, archive_sha256=digests,
                reference_sha256=_sha(raw) if reference else None, bootstrap=bootstrap,
                results=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--reference", type=Path, default=REFERENCE)
    group.add_argument("--h5-only", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.resolve() == args.reference.resolve():
        cli.error("Choose a separate JSON output")
    try:
        report = analyze(args.runs, None if args.h5_only else args.reference)
        args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
        for ds, result in report["results"].items():
            print(ds, "Complete", {k: round(v["complete"], 2) for k, v in result["means"].items()})
    except (ValueError, TypeError, KeyError, OSError, BadZipFile) as error:
        raise SystemExit(f"FAIL: {error}") from error
