"""Exploratory H11 sensitivity to questions sharing evidence within holdout.

python retrieval/passage_clusters_h11.py --old H10 --new H11 --out dependence.json

Each folder must contain scores.npz and the corresponding holdout.npz.
In h6_hotpot.row_for the flattened pi values are interned exact title and
body strings, after whitespace preparation. The labels' pid is a row
number and is not a passage ID. Components never cross dataset boundaries.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
import numpy as np

import analyze_h11 as main
from analyze_h9 import require


def components(cluster, pi, lengths, select):
    """Transitive closure of same-question or selected passage-id links."""
    parent = list(range(len(cluster)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    seen_questions, seen_passages = {}, {}
    for i, c in enumerate(cluster):
        link(i, seen_questions.setdefault(c, i))
    rows = np.repeat(np.arange(len(cluster)), lengths)[select]
    for i, p in zip(rows.tolist(), pi[select].tolist()):
        link(i, seen_passages.setdefault(p, i))
    keys = np.asarray([find(i) for i in range(len(cluster))], np.int64)
    sizes = np.sort(np.unique(keys, return_counts=True)[1])[::-1]
    s = sizes.astype(float) / sizes.sum()
    stats = dict(components=len(sizes), questions=len(keys), singletons=int((sizes == 1).sum()),
                 largest_sizes=sizes[:10].tolist(), largest_share=float(s[0]),
                 top_ten_share=float(s[:10].sum()), inverse_size_concentration=float(1/(s@s)),
                 distinct_passages=len(seen_passages), passage_slots=len(rows))
    return keys, stats


def memberships(folder, scores):
    path = folder / "holdout.npz"
    lengths = scores["lengths"]
    mask = np.arange(10) < lengths[:, None]
    with np.load(path, allow_pickle=False) as graph:
        pi = graph["pi"]
        require(np.array_equal(lengths, graph["lengths"])
                and np.array_equal(scores["y"][mask], graph["y"])
                and pi.shape == (int(lengths.sum()),)
                and pi.dtype.kind in "iu" and (pi >= 0).all(), "Misaligned passage keys")
    return pi, sha256(path.read_bytes()).hexdigest()


def summarize(values, cluster, lengths, pi, y):
    mask = np.arange(10) < lengths[:, None]
    gold = y[mask].astype(bool)
    require(gold.sum() == 2*len(lengths) and np.all(y.sum(axis=1) == 2),
            "Expected two supports per pool")
    linked, gold_stats = components(cluster, pi, lengths, gold)
    broad, broad_stats = components(cluster, pi, lengths, np.ones_like(gold))
    ids, sizes = np.unique(broad, return_counts=True)
    largest = broad == ids[sizes.argmax()]
    fields = main.FIELDS + main.previous.QA_FIELDS
    cols = [fields.index(k) for k in main.PRIMARY_FIELDS]
    delta = np.stack([(values[a]-values[b])[:, :, cols] for a, b in main.PRIMARY], axis=2)
    require(delta.shape == (len(main.SEEDS), len(lengths), 4, 2) and np.isfinite(delta).all(),
            "Unexpected difference grid")

    # These cutoffs guard accidental use on a giant component. They are
    # descriptive safeguards for this post hoc analysis, not significance tests.
    do_resample = gold_stats["largest_share"] < .10 and gold_stats["inverse_size_concentration"] >= 30.
    if do_resample:
        limits = main.limits(delta, linked, main.REPEATS)
    contrasts = {}
    for i, (a, b) in enumerate(main.PRIMARY):
        row = contrasts[a+"_minus_"+b] = {}
        for j, field in enumerate(main.PRIMARY_FIELDS):
            d = delta[:, :, i, j]
            result = row[field] = dict(points=float(d.mean()),
                                      in_largest_any_candidate_component=float(d[:, largest].mean()),
                                      outside_largest_any_candidate_component=(
                                          float(d[:, ~largest].mean()) if not largest.all() else None))
            if do_resample:
                left, lo, low, high, hi, right = limits[:, i, j].tolist()
                result.update(low=low, high=high, bonferroni_98_75=[lo, hi],
                              bonferroni_99_6875=[left, right])
    return dict(questions=len(lengths), normalized_question_clusters=len(np.unique(cluster)),
                gold_linked=gold_stats, any_candidate_linked=broad_stats,
                units="Differences in percentage points. Shares range from 0 to 1.",
                scope="Post hoc sensitivity designed after observing 2Wiki. Within each dataset "
                      "join pools on matching normalized question or shared exact title-plus-body "
                      "key (holdout.npz pi), then take connected components. Gold-linked requires "
                      "a shared support in both questions. Any-candidate includes distractors. "
                      "Keys do not merge paraphrases, changes to title or differently normalized text. "
                      "Other residual dependence, including pretraining, remains possible.",
                concentration="Inverse of the sum of squared component shares. A descriptive "
                              "measure of component size concentration, not independent sample size.",
                bootstrap=dict(draws=main.REPEATS if do_resample else 0, seed=main.RNG_SEED,
                               seeds=list(main.SEEDS), resampled_unit="gold_linked components",
                               procedure="Resample complete gold-linked components with replacement, "
                                         "independently resample matched training seeds, divide by "
                                         "the realized question count in each draw. H10 answer "
                                         "metrics used for all recurring ordered requests. Report "
                                         "marginal 95% intervals and the H11 4- and 16-test "
                                         "Bonferroni thresholds as exploratory sensitivity checks. "
                                         "Extreme quantiles have limited precision.",
                               guard="Do not resample if largest gold component share is at least "
                                     "10% or inverse concentration is below 30. Conservative "
                                     "diagnostic cutoffs adopted post hoc."),
                broad_sensitivity="Any-candidate links connect a majority of questions in each "
                                  "benchmark. No intervals from this partition. Means inside and "
                                  "outside the largest component describe different subgroups and "
                                  "do not imply independence or causal effects.",
                contrasts=contrasts)


def analyze(old, new, out):
    require(out.suffix == ".json", "Expected a JSON output file")
    a, ha = main.load(old)
    b, hb = main.load(new)
    values, cluster, lengths, _, _, _ = main.read_scores(a, b)
    pi, ga = memberships(old, a)
    other, gb = memberships(new, b)
    require(np.array_equal(pi, other), "Different H10 and H11 passage IDs")
    report = summarize(values, cluster, lengths, pi, a["y"])
    report["input_sha256"] = dict(h10=ha, h11=hb, h10_holdout=ga, h11_holdout=gb)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", required=True, type=Path)
    p.add_argument("--new", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    report = analyze(args.old, args.new, args.out)
    for key in ("gold_linked", "any_candidate_linked"):
        print(key, report[key])
    for key, metrics in report["contrasts"].items():
        for field, x in metrics.items():
            print(key, field, x["points"], x.get("bonferroni_98_75"), x.get("bonferroni_99_6875"))
