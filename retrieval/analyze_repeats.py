"""Verify a supplemental H4 archive and recompute five-seed paired comparisons.

python analyze_repeats.py REPEATS.zip --original H4-complete.zip --runs H3_DIR \
    --source H4_SOURCE_DIR --out results.json

Standalone ParaSet always uses the five original rankings. Replayed ParaSet
rankings check the proposals used by the four additional combined fits.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

import analyze_h4 as h4
from analyze_h4 import _require, _sha


EXTRA = h4.SEEDS[1:]
FITTED = ("paraset", *h4.SINGLE)


def _manifest(z, source, primary):
    members = h4._members(z)
    meta = json.loads(z.read("manifest.json"))
    _require(meta["status"] == "complete" and meta["seeds"] == list(EXTRA),
             "Incomplete repeat export or unexpected seed order")
    expected = dict(primary["source"], **{"h4_repeats.py": _sha((source/"h4_repeats.py").read_bytes())})
    _require(meta["source"] == expected, "Repeat source digest mismatch")
    for field in ("datasets", "models", "spacy", "budget", "training_counts",
                  "qasper_revision", "musique_revision"):
        _require(meta[field] == primary[field], "Repeat manifest mismatch " + field)
    jobs = {f"{ds}-{arm}-{seed}" for ds in h4.BUDGET for seed in EXTRA for arm in FITTED}
    _require(set(meta["records"]) == jobs, "Incomplete or unknown repeat records")
    files = {"manifest.json"} | {f"scores/{k}.npy" for k in jobs}
    files.update(f"scores/{ds}-paraset-{s}-sets.npy" for ds in h4.BUDGET for s in EXTRA)
    _require(members == files, f"Repeat ZIP member mismatch {sorted(members ^ files)}")
    return meta


def _repeat_scores(z, ds, arm, seed, primary, supplement, scorer):
    key = f"{ds}-{arm}-{seed}"
    r = supplement["records"][key]
    _require(r["seed"] == seed, "Repeat seed mismatch " + key)
    if arm == "paraset":
        _require(r["parameters"] == primary["records"][key]["parameters"],
                 "Replayed ParaSet architecture mismatch " + key)
        return h4._predictions(z, key, r, scorer)

    # The original validator requires seed 42 for these three arms. Validate
    # the actual seed above and compare invariant settings with the original.
    ref = primary["records"][f"{ds}-{arm}"]
    fields = ("count", "epochs")
    if arm == "cage":
        fields += ("parse", "coreference")
    else:
        h4._fit(r, 1, key)
        fields += ("dataset", "parameters", "budget", "train_queries", "train_population",
                   "eval_queries", "candidates", "beam", "max_len", "question_cap", "passage_cap",
                   "optimizer", "lr", "weight_decay", "batch_size", "margin", "adjacent",
                   "listce_pretraining", "train_encoder")
        _require(r["train_sets"] >= h4.TRAIN[ds] and r["eval_sets"] >= len(scorer.n),
                 "Incomplete repeat fit " + key)
    _require(all(r[k] == ref[k] for k in fields), "Repeat configuration mismatch " + key)
    raw = z.read(f"scores/{key}.npy")
    _require(_sha(raw) == r["digest"], "Repeat score digest mismatch " + key)
    v = np.load(BytesIO(raw), allow_pickle=False)
    _require(isinstance(v, np.ndarray) and v.shape == (scorer.n.sum(),) and v.dtype == np.float32
             and np.isfinite(v).all(), "Invalid repeat scores " + key)
    if arm != "cage":
        for _, _, ids in scorer.buckets:
            _require(np.all(np.sort(v[ids], axis=1) == -np.arange(ids.shape[1])[::-1]),
                     "Invalid rank permutation " + key)
    return v


def _proposal_check(z, ds, seed, meta, scorer, para, combined):
    suffix = "" if seed == h4.SEEDS[0] else f"-{seed}"
    records = meta["records"]
    joint = records[f"{ds}-combined{suffix}"]
    separate = records[f"{ds}-setce{suffix}"]
    raw = z.read(f"scores/{ds}-paraset-{seed}-sets.npy")
    total = h4._proposals(raw, scorer, para, combined)
    _require(joint["eval_sets"] == total and joint["proposals_per_query"] == 10 and
             all(joint[k] == separate[k] for k in ("parameters", "losses", "train_sets")),
             f"Proposal count or shared SetCE fit mismatch {ds} seed {seed}")
    return dict(count=total, sha256=_sha(raw))


def _agreement(original, replay, scorer):
    starts = scorer.n.cumsum() - scorer.n
    changed = original != replay
    swapped = (original > -scorer.k) != (replay > -scorer.k)
    delta = scorer(replay) - scorer(original)
    return dict(exact=bool(not changed.any()), questions=len(starts), candidates=len(original),
                changed_slots=int(changed.sum()),
                changed_rankings=int(np.logical_or.reduceat(changed, starts).sum()),
                changed_topk_sets=int(np.logical_or.reduceat(swapped, starts).sum()),
                replay_minus_original=dict(zip(h4.FIELDS, np.nanmean(delta, axis=0).tolist())))


def _means(values, clusters, lengths):
    # The base helper labels CAGE and both SetCE variants seed 42. Use it for
    # all other arms and keep the five real seeds for each newly repeated arm.
    base = {k: v for k, v in values.items() if k not in h4.SINGLE}
    result = h4._means(base, clusters, lengths)
    for arm in h4.SINGLE:
        means = np.nanmean(values[arm], axis=1)
        result["means"][arm] = dict(zip(h4.FIELDS, means.mean(0).tolist()))
        result["by_seed"][arm] = {str(s): dict(zip(h4.FIELDS, row.tolist()))
                                  for s, row in zip(h4.SEEDS, means, strict=True)}
    return result


def _dataset(main, repeats, runs, ds, primary, supplement):
    path = runs/f"TAN-h3-{ds}.zip"
    labels, scorer, values = h4._reference(path, ds, primary)
    base = {k: h4._predictions(main, k, r, scorer) for k, r in primary["records"].items()
            if k.startswith(ds+"-")}
    for arm in (*h4.FROZEN, "paraset"):
        values[arm] = np.stack([scorer(base[k]) for k in h4._keys(ds, arm)])

    first = h4.SEEDS[0]
    fitted = {arm: [scorer(base[f"{ds}-{arm}"])] for arm in h4.SINGLE}
    proposals = {str(first): _proposal_check(main, ds, first, primary, scorer,
                                            base[f"{ds}-paraset-{first}"], base[f"{ds}-combined"])}
    comparisons = {}
    for seed in EXTRA:
        v = {arm: _repeat_scores(repeats, ds, arm, seed, primary, supplement, scorer)
             for arm in FITTED}
        proposals[str(seed)] = _proposal_check(repeats, ds, seed, supplement, scorer,
                                               v["paraset"], v["combined"])
        comparisons[str(seed)] = _agreement(base[f"{ds}-paraset-{seed}"], v["paraset"], scorer)
        for arm in h4.SINGLE:
            fitted[arm].append(scorer(v[arm]))
    values.update({arm: np.stack(rows) for arm, rows in fitted.items()})
    agreement = {k: sum(x[k] for x in comparisons.values()) for k in
                 ("questions", "candidates", "changed_slots", "changed_rankings", "changed_topk_sets")}
    agreement.update(exact=all(x["exact"] for x in comparisons.values()), by_seed=comparisons,
                     units="Questions and candidate slots summed over the four replayed seeds",
                     standalone="Original ParaSet", combined="Seed 42 original, other seeds replayed")
    clusters = np.array([str(r["cluster"]) for r in labels])
    result = _means(values, clusters, scorer.n)
    result.update(run_sha256=_sha(path.read_bytes()), labels_sha256=h4.POOLS[ds]["labels_sha256"],
                  budget=scorer.k, proposals=proposals[str(first)], proposals_by_seed=proposals,
                  paraset_agreement=agreement, by_hop={},
                  contrasts=h4._contrasts(values, clusters, ds == "musique"))
    if ds == "musique":
        hops = np.array([r["hops"] for r in labels])
        for hop in np.unique(hops):
            use = hops == hop
            sub = _means({k: v[:, use] for k, v in values.items()}, clusters[use], scorer.n[use])
            result["by_hop"][str(hop)] = dict(counts=sub["counts"], means=sub["means"])
    return result


def analyze(archive, original, runs, source):
    archive, original, runs, source = map(Path, (archive, original, runs, source))
    with ZipFile(original) as main, ZipFile(archive) as repeats:
        primary, _, _ = h4._manifest(main, source, allow_partial=False)
        supplement = _manifest(repeats, source, primary)
        results = {ds: _dataset(main, repeats, runs, ds, primary, supplement) for ds in h4.BUDGET}
    bootstrap = dict(draws=h4.REPEATS, seed=h4.RNG_SEED, confidence=.95, exploratory=True,
                     direction="H3 anchor minus H4 comparator in percentage points",
                     method="Paired percentile, resample clusters and fitted seeds independently",
                     clusters=dict(qasper="paper", musique="first decomposition component"),
                     fitted_seeds=list(h4.SEEDS), paired_h4=list(FITTED), fixed_h4=list(h4.FROZEN),
                     single_seed_h4={}, caveat="Frozen scores repeat unchanged across fitted seeds.",
                     sensitivity="MuSiQue complete query_low/high resample questions and seeds",
                     units="better/tied/worse count question-seed pairs. wins counts seeds.")
    return dict(archive_sha256=_sha(original.read_bytes()), manifest=primary, supplement=supplement,
                supplement_sha256=_sha(archive.read_bytes()), complete=True, missing=[],
                bootstrap=bootstrap, results=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    for option in ("original", "runs", "source", "out"):
        cli.add_argument("--"+option, type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.resolve() == (args.source/"models.json").resolve():
        cli.error("Choose a separate JSON output")
    try:
        report = analyze(args.archive, args.original, args.runs, args.source)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
        for ds, result in report["results"].items():
            print(ds, "complete", {k: round(v["complete"], 2) for k, v in result["means"].items()})
            check = result["paraset_agreement"]
            print(ds, "ParaSet replay", check["changed_rankings"], "rankings changed,",
                  check["changed_topk_sets"], "top-k sets changed out of", check["questions"])
    except (ValueError, TypeError, KeyError, OSError, BadZipFile) as error:
        raise SystemExit(f"FAIL: {error}") from error
