"""Offline H10 source-temperature versus H11 shared-scale control comparisons.

python retrieval/analyze_h11.py --old H10_FOLDER --new H11_FOLDER --out summary.json

Both folders must contain scores.npz. Run once per dataset. The only external
dependency is NumPy. Check split and input digests separately when exporting
the archives. This numerical replay contains no question text or example IDs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

import analyze_h10 as previous
from analyze_h9 import ENCODERS, FIELDS, REPEATS, RNG_SEED, SEEDS, metrics, require


CONTROLS = ("global", "question")
ALIGNED = ("lengths", "y", "cluster", "clean", "seeds", "yesno", "trees")
PRIMARY_FIELDS = ("complete2", "f1")
PRIMARY = tuple((e + "_temperature", e + "_" + c) for e in ENCODERS for c in CONTROLS)
SECONDARY = tuple((e + "_" + c, e + "_" + b)
                  for e in ENCODERS for c in CONTROLS for b in ("tan", "weighted"))
PAIRS = PRIMARY + SECONDARY + tuple((e + "_question", e + "_global") for e in ENCODERS)
QUANTILES = (.0015625, .00625, .025, .975, .99375, .9984375)


def limits(delta, clusters, repeats):
    """H9 crossed paired bootstrap with two extra tails for the 16-test family."""
    index = np.unique(clusters, return_inverse=True)[1].reshape(-1)
    sizes = np.bincount(index)
    n, m = len(sizes), delta.shape[0]
    totals = np.zeros((n, m, *delta.shape[2:]), dtype=np.float64)
    np.add.at(totals, index, delta.swapaxes(0, 1))
    draws = np.empty((repeats, *delta.shape[2:]))
    rng = np.random.default_rng(RNG_SEED)
    for start in range(0, repeats, 64):
        b = min(64, repeats - start)
        row = np.arange(b)[:, None]
        q = rng.integers(n, size=(b, n))
        seeds = rng.integers(m, size=(b, m))
        weights = np.bincount((q + row*n).ravel(), minlength=b*n).reshape(b, n)
        summ = (weights.astype(float) @ totals.reshape(n, -1)).reshape(b, m, -1)
        denom = (weights * sizes).sum(1, keepdims=True)
        draws[start:start+b] = (summ[row, seeds].mean(1) / denom).reshape(b, *delta.shape[2:])
    return np.quantile(draws, QUANTILES, axis=0)


def request_keys(data, arms, mask):
    """A key identifies a question and ordered top pair, including hash-order ties."""
    grids = [data[e+"_"+a][i] for e in ENCODERS for i in range(len(SEEDS)) for a in arms]
    table = np.stack([*grids, data["trees"], data["y"].astype(float)])
    rank = np.argsort(-np.where(mask, table, -np.inf), axis=-1, kind="stable")
    return (np.arange(len(mask)) * 100 + rank[..., 0] * 10 + rank[..., 1]).ravel()


def unique_requests(data, arms, mask):
    key = request_keys(data, arms, mask)
    unique, index, inv = np.unique(key, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    raw = data["qa"].reshape(-1, 2)
    require(np.array_equal(raw[index][inv], raw), "Inconsistent reader results within archive")
    return unique, raw[index], inv


def drift(a, b):
    a = a.astype(float)
    b = b.astype(float)
    d = b-a
    return dict(inputs=len(a), changed=int(np.any(d != 0., axis=1).sum()),
                **{field: dict(changed=int((v != 0.).sum()), mean_change=float(v.mean()),
                               max_abs_change=float(np.abs(v).max()))
                   for field, v in zip(previous.QA_FIELDS, d.T)})


def check_reader(old, new, mask):
    left, qa, _ = unique_requests(old, previous.ARMS, mask)
    right, qb, inv = unique_requests(new, CONTROLS, mask)
    shared, i, j = np.intersect1d(left, right, assume_unique=True, return_indices=True)
    require(len(shared) >= len(mask), "Missing shared reader cases")
    report = dict(old_unique=len(left), new_unique=len(right),
                  common_unique=drift(qa[i], qb[j]),
                  trees=drift(old["qa"][-2], new["qa"][-2]),
                  gold=drift(old["qa"][-1], new["qa"][-1]),
                  direction="New minus old. Common inputs match question row and ordered "
                            "candidate indices. Only changes to EM and F1 can be detected.")
    # Fix one score per request. Prefer the H10 score for every previously
    # observed request, without looking at the direction of the difference.
    canonical = qb.copy()
    canonical[j] = qa[i]
    canonical = canonical[inv].reshape(new["qa"].shape)
    matched = np.isin(inv, j).reshape(new["qa"].shape[:2])
    report["overlap_h11_neural_rows"] = int(matched[:-2].sum())
    report["h11_neural_rows"] = drift(canonical[:-2].reshape(-1, 2),
                                      new["qa"][:-2].reshape(-1, 2))
    report["h11_all_rows"] = drift(canonical.reshape(-1, 2), new["qa"].reshape(-1, 2))
    return report, canonical


def add_controls(values, data, mask, qa):
    n = len(mask)
    answers = qa[:-2].reshape(len(ENCODERS), len(SEEDS), len(CONTROLS), n, 2)
    for i, enc in enumerate(ENCODERS):
        for j, arm in enumerate(CONTROLS):
            key = enc + "_" + arm
            scores = data[key]
            require(scores.shape == (len(SEEDS), n, 10), "Invalid shape for " + key)
            ranking = metrics(scores, data["y"], mask)
            values[key] = np.concatenate((ranking, answers[i, :, j]), axis=-1)


def read_scores(old, new):
    for key in ALIGNED:
        require(key in old and key in new and np.array_equal(old[key], new[key]),
                "Mismatched H10/H11 " + key)
    require("qa" in old and "qa" in new, "Both fixed-reader exports are required")
    values, cluster, lengths, clean, yesno = previous.read_scores(old)
    for e in ENCODERS:
        for c in CONTROLS:
            require(e+"_"+c in new, "Missing control predictions")
    mask = np.arange(10) < lengths[:, None]
    qa = new["qa"]
    require(qa.shape == (len(ENCODERS)*len(SEEDS)*len(CONTROLS)+2, len(mask), 2)
            and qa.dtype.kind in "fiu" and np.isfinite(qa).all() and
            np.all((0 <= qa) & (qa <= 100)) and np.isin(qa[..., 0], [0, 100]).all(),
            "Expected complete H11 QA scores in percent with binary EM")
    for e in ENCODERS:
        for c in CONTROLS:
            scores = new[e+"_"+c]
            require(scores.shape == (len(SEEDS), len(mask), 10) and scores.dtype.kind in "fiu"
                    and np.isfinite(scores[:, mask]).all(), "Invalid retrieval predictions")
    reader, canonical = check_reader(old, new, mask)
    add_controls(values, new, mask, canonical)
    return values, cluster, lengths, clean, yesno, reader


def cohort(values, cluster, lengths, clean, yesno, use, repeats, primary=False, qa_only=False):
    n = int(use.sum())
    if not n:
        return None
    fields = previous.QA_FIELDS if qa_only else FIELDS + previous.QA_FIELDS
    report = dict(questions=n, clusters=len(np.unique(cluster[use])),
                  clean_questions=int(clean[use].sum()), yesno_questions=int(yesno[use].sum()),
                  candidates=int(lengths[use].sum()), trivial_at_four=int((lengths[use] == 4).sum()),
                  means={}, by_seed={}, contrasts={})
    for name, grid in values.items():
        names = previous.QA_FIELDS if name.startswith("gold") else fields
        rows = grid[:, use, -len(names):].mean(1)
        report["means"][name] = dict(zip(names, rows.mean(0).tolist()))
        if len(rows) == len(SEEDS):
            report["by_seed"][name] = {str(s): dict(zip(names, r.tolist()))
                                       for s, r in zip(SEEDS, rows)}
    delta = np.empty((len(SEEDS), n, len(PAIRS), len(fields)), dtype=float)
    for i, (a, b) in enumerate(PAIRS):
        np.subtract(values[a][:, use, -len(fields):], values[b][:, use, -len(fields):],
                    out=delta[:, :, i])
    ci = limits(delta, cluster[use], repeats)
    for i, (a, b) in enumerate(PAIRS):
        contrast = report["contrasts"][a + "_minus_" + b] = {}
        for j, field in enumerate(fields):
            d = delta[:, :, i, j]
            paired = d.mean(1)
            lower16, lower4, low, high, upper4, upper16 = ci[:, i, j].tolist()
            effect = dict(points=float(paired.mean()), low=low, high=high,
                          paired_seed_points=paired.tolist(), wins=int((paired > 1e-10).sum()),
                          better=int((d > 0).sum()), worse=int((d < 0).sum()))
            if primary and (a, b) in PRIMARY and field in PRIMARY_FIELDS:
                effect.update(bonferroni_98_75=[lower4, upper4],
                              bonferroni_99_6875=[lower16, upper16])
            contrast[field] = effect
    return report


def summarize(old, new, repeats=REPEATS):
    require(isinstance(repeats, int) and repeats > 0, "Expected a positive draw count")
    values, cluster, lengths, clean, yesno, reader = read_scores(old, new)
    args = (values, cluster, lengths, clean, yesno)
    allq = np.ones_like(clean)
    results = dict(all=cohort(*args, allq, repeats, primary=True),
                   clean=cohort(*args, clean, repeats) if clean.any() and not clean.all() else None,
                   non_yesno=cohort(*args, ~yesno, repeats, qa_only=True))
    sensitivity = None
    if reader["common_unique"]["changed"]:
        raw = values.copy()
        add_controls(raw, new, np.arange(10) < lengths[:, None], new["qa"])
        raw["trees_h11"] = new["qa"][-2:-1].astype(float)
        raw["gold_h11"] = new["qa"][-1:].astype(float)
        sensitivity = cohort(raw, cluster, lengths, clean, yesno, allq, repeats,
                             primary=True, qa_only=True)
    return dict(seeds=list(SEEDS), encoders=list(ENCODERS),
                arms=list(previous.ARMS + CONTROLS),
                units="All metrics in percent, differences in percentage points.",
                primary_fields=list(PRIMARY_FIELDS),
                primary_pairs=[a + "_minus_" + b for a, b in PRIMARY],
                source="H10 temperature is the learned per-source rule. Global and question are H11. "
                       "The primary reader comparisons reuse H10 outcomes on all shared ordered "
                       "inputs, and the H11 outcome on every new input.",
                reader=reader, reader_sensitivity=sensitivity,
                reader_sensitivity_scope="The additional QA-only report uses each archive's "
                                         "original outcomes, including separate H11 trees and gold. "
                                         "If no scores changed, the primary QA results reproduce "
                                         "the unharmonized analysis and this report is omitted.",
                alignment=list(ALIGNED),
                secondary="Other pairs, metrics and subgroups have marginal intervals. The clean "
                          "subset is shown if nonempty and smaller than all. Gold uses reference "
                          "evidence. Trees and gold without suffixes come from H10.",
                counts="Wins count positive paired seed means. Better and worse count individual "
                       "question-seed outcomes. Equal scores count for neither direction.",
                bootstrap=dict(draws=repeats, seed=RNG_SEED, confidence=.95,
                               method="H9 paired percentile bootstrap. Independently resample "
                                      "normalized-question clusters and matched seeds, sharing "
                                      "draws across methods and endpoints in each cohort.",
                               multiplicity="98.75% Bonferroni intervals across four contrasts per "
                                            "primary endpoint and dataset. Conservative 99.6875% "
                                            "intervals over all 16 primary contrasts across two "
                                            "datasets and two endpoints. Limited tail precision "
                                            "with 10,000 draws. Intervals crossing zero do not "
                                            "establish equivalence."),
                results=results)


def load(folder):
    digest = hashlib.sha256()
    with (folder / "scores.npz").open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            return dict(data), digest.hexdigest()


def analyze(old, new, target, repeats=REPEATS):
    require(target.suffix == ".json", "Output must be a JSON report")
    left, a = load(old)
    right, b = load(new)
    report = summarize(left, right, repeats)
    report["input_sha256"] = dict(h10=a, h11=b)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.old, args.new, args.out)
    print("Reader audit", report["reader"])
    for key in report["primary_pairs"]:
        for field in PRIMARY_FIELDS:
            row = report["results"]["all"]["contrasts"][key][field]
            print(key, field, row["points"], row["bonferroni_98_75"], row["bonferroni_99_6875"])
