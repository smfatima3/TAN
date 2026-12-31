"""NumPy-only offline verification and paired Phase 3 evaluation.

Run python retrieval/p3_eval.py --results runs/fresh --out runs/reports.
Use --dataset wiki or --dataset hotpot to evaluate one dataset.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"

import numpy as np

SEEDS = (42, 73, 101, 151, 211)
READER = ("control_joint", "revised_joint", "phase1", "source", "trees", "tree_hybrid")
FIXED = {"trees", "tree_hybrid"}
A = "revised_joint"
REFS = ("control_joint", "phase1", "source", "trees", "tree_hybrid",
        "revised_independent", "revised_set", "revised_warm")
RNG_SEED, DRAWS = 7411, 100_000
SIZES = {"wiki": (8000, 2000), "hotpot": (12000, 3000)}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def limits(delta, draws=DRAWS):
    """Paired rows in percentage points. Each column is one normalized question.

    The multinomial resamples counts of unique five-seed outcome vectors.
    This is distributionally identical to sampling individual questions with
    replacement. Then resample the same seed indices for all sampled questions.
    """
    m, n = delta.shape
    require(m == len(SEEDS) and n > 0 and np.isfinite(delta).all(), "Invalid contrast")
    patterns, counts = np.unique(delta.astype(np.float64).T, axis=0, return_counts=True)
    rng = np.random.default_rng(RNG_SEED)
    sims = np.empty(draws)
    for i in range(0, draws, 1024):
        b = min(1024, draws-i)
        totals = rng.multinomial(n, counts/n, size=b) @ patterns
        ids = rng.integers(0, m, size=(b, m))
        sims[i:i+b] = np.take_along_axis(totals, ids, axis=1).mean(1)/n
    return np.quantile(sims, [.0125, .025, .975, .9875]).tolist()


def validate(z):
    """Recompute decisions without accessing annotations, then verify targets."""
    require(np.array_equal(z["seeds"], SEEDS), "Seed ordering changed")
    lengths = z["lengths"]
    n = len(lengths)
    require(lengths.dtype.kind in "iu" and lengths.shape == (n,) and n > 0
            and ((4 <= lengths) & (lengths <= 10)).all(), "Invalid lengths")
    live = np.arange(10) < lengths[:, None]
    edge = live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    pairs = {}

    def check(key, expected=None):
        ix = z[key]
        count = 1 if key in FIXED else len(SEEDS)
        require(ix.shape == (count, n, 2) and ix.dtype.kind in "iu" and (ix >= 0).all()
                and (ix < lengths[None, :, None]).all() and (ix[..., 0] != ix[..., 1]).all(),
                "Invalid pair in " + key)
        if expected is not None:
            require(np.array_equal(ix, expected), "Score/prediction mismatch in " + key)
        pairs[key] = ix

    def logits(key, shape, use=None):
        x = z[key]
        require(x.shape == shape and x.dtype.kind == "f" and np.isfinite(x).all(),
                "Non-finite or malformed " + key)
        if use is not None:
            use = np.broadcast_to(use, shape)
            require((x[~use] == -1e8).all() and (x[use] > -5e7).all(),
                    "Invalid padding or masked live score in " + key)
        return x

    def top(x):
        return np.argsort(-np.where(live, x, -np.inf), axis=-1, kind="stable")[..., :2]

    teacher = logits("teacher", edge.shape, edge)
    shape = (len(SEEDS), n, 10)
    for key, dest, score in (("source", "phase1", logits("source_scores", shape)),
                             ("trees", "tree_hybrid", logits("tree", live.shape, live)[None])):
        base = top(score)
        check(key, base)
        first = base[..., 0]
        allowed = live & (np.arange(10) != first[..., None])
        combined = .75*teacher[np.arange(n), first] + .25*score
        other = np.where(allowed, combined, -np.inf).argmax(-1)
        check(dest, np.stack((first, other), -1))
    for e in ("control", "revised"):
        primary = logits(e+"_first", shape, live)
        top2 = top(primary)
        pairs[e+"_independent"] = top2
        first = top2[..., 0]
        allowed = live & (np.arange(10) != first[..., None])
        second = logits(e+"_second", shape, allowed).argmax(-1)
        check(e+"_joint", np.stack((first, second), -1))
        check(e+"_warm")
        check(e+"_set")
    y = z["y"]
    require(y.shape == live.shape and np.isin(y, [0, 1]).all()
            and (y.sum(1) == 2).all() and not y[~live].any(), "Invalid supports")
    require(z["types"].shape == (n,) and z["types"].dtype.kind == "U", "Invalid types")
    return pairs


def check_files(root, ds, z, pairs):
    n = len(z["y"])
    require((len(z["train_types"]), n) == SIZES[ds], "Unexpected partition sizes")
    types = {"comparison", "bridge"} if ds == "hotpot" else {"comparison", "inference", "compositional"}
    require(set(z["types"]).union(z["train_types"]) <= types, "Unrecognized types")
    audit = dict(train_types=dict(Counter(z["train_types"].tolist())),
                 evaluation_types=dict(Counter(z["types"].tolist())))
    names = ["scores.npz", "holdout.json", "split.json"]
    if "qa" in z:
        names.extend(("packed.json", "reader.npz", "reader.json"))
    audit["missing"] = [name for name in names if not (root/name).is_file()]
    audit["sha256"] = {name: digest(root/name) for name in names if name not in audit["missing"]}
    if "split.json" not in audit["missing"]:
        split = read(root/"split.json")
        require(split["dataset"] == ds and not any(split["overlap"].values())
                and split["test"]["types"] == audit["evaluation_types"]
                and split["train"]["types"] == audit["train_types"]
                and split["test"]["questions"] == n
                and split["test"]["candidates"] == z["lengths"].sum(), "Split audit mismatch")
        audit["split_overlap"] = split["overlap"]
    if "holdout.json" not in audit["missing"]:
        rows = read(root/"holdout.json")
        require(len(rows) == len({r["cluster"] for r in rows}) == len({r["qid"] for r in rows}) == n,
                "Repeated normalized question or identifier")
        if "split.json" not in audit["missing"]:
            raw = "\n".join(r["qid"] for r in rows)
            require(hashlib.sha256(raw.encode()).hexdigest() == split["test"]["ids_sha256"],
                    "Ordered ID mismatch")
        order = np.full((n, 10), -1, int)
        for i, row in enumerate(rows):
            require(row["pid"] == i and row["n"] == z["lengths"][i]
                    and row["gold"] == np.flatnonzero(z["y"][i]).tolist()
                    and row["groups"] == [row["gold"]]
                    and sorted(row["order"]) == list(range(row["n"])), "Holdout row mismatch")
            order[i, :row["n"]] = row["order"]
        audit["unique_question_clusters"] = n
    if "qa" not in z:
        return audit, {}
    ix = np.concatenate([pairs[k] for k in READER])
    q = z["qa"]
    y = z["yesno"]
    require(q.shape == ix.shape and np.isfinite(q).all() and (q >= 0).all()
            and (q <= 100).all() and np.isin(q[..., 0], [0., 100.]).all()
            and y.shape == (n,) and y.dtype == bool and np.array_equal(q[:, y, 0], q[:, y, 1]),
            "Malformed reader outcomes")
    if "packed.json" not in audit["missing"]:
        pack = read(root/"packed.json")
        require(pack["order"] == list(READER) and pack["shape"] == list(ix.shape), "Reader axes")
    if "reader.json" not in audit["missing"]:
        info = read(root/"reader.json")
        require(info["metrics"] == ["exact_match", "token_f1"] and info["units"] == "percent"
                and info["questions"] == n and info["methods"] == len(q) and info["yesno"] == y.sum(),
                "Reader metadata mismatch")
        audit["reader"] = info
    if "reader.npz" not in audit["missing"]:
        with np.load(root/"reader.npz", allow_pickle=False) as r:
            idx, vals = r["index"], r["unique_metrics"]
            require(idx.shape == q.shape[:2] and idx.dtype.kind in "iu"
                    and np.array_equal(np.unique(idx), np.arange(len(vals)))
                    and (idx[:, :-1].max(0) < idx[:, 1:].min(0)).all()
                    and np.array_equal(q, vals[idx]) and np.array_equal(q, r["metrics"])
                    and np.array_equal(y, r["yesno"]), "Reader scores or combination mismatch")
            if "reader" in audit:
                require(audit["reader"]["unique"] == len(vals), "Reader count")
            if "holdout.json" not in audit["missing"]:
                raw_pairs = np.take_along_axis(order[None], ix, axis=-1)
                require(np.array_equal(raw_pairs, r["top2"]), "Reader evidence differs from predictions")
            for i in range(1, len(ix)):
                same = (ix[i] == ix[:i]).all(-1)
                require((idx[i] == idx[:i])[same].all(), "Repeated request was not shared")
    cuts = np.cumsum([len(pairs[k]) for k in READER])[:-1]
    return audit, dict(zip(READER, np.split(q.astype(np.float64), cuts)))


def change(d, draws=0, primary=False):
    """Differences are already in percentage points."""
    seed_d = d.mean(1)
    c = dict(points=float(d.mean()), paired_seed_points=seed_d.tolist(),
             wins=int((seed_d > 1e-10).sum()), losses=int((seed_d < -1e-10).sum()),
             tied_seeds=int((np.abs(seed_d) <= 1e-10).sum()),
             better=int((d > 0).sum()), worse=int((d < 0).sum()), tied_rows=int((d == 0).sum()))
    if draws:
        l, lo, hi, h = limits(d, draws)
        c["ci95"] = [lo, hi]
        if primary:
            c["bonferroni_97_5"] = [l, h]
    return c


def describe(h, ordered):
    complete = h.all(-1)
    n = int(h[..., 0].sum())
    result = dict(complete2=float(100*complete.mean()), recall2=float(100*h.mean()),
                  complete_rows=int(complete.sum()), rows=int(complete.size))
    if ordered:
        result.update(first_hit=float(100*h[..., 0].mean()), correct_anchors=n,
                      second_given_first=100.*int(complete.sum())/n if n else None,
                      first_errors=int((~h[..., 0]).sum()), second_errors_after_hit=n-int(complete.sum()))
    return result


def cohort(z, pairs, use, draws=0):
    selected = {k: p[:, use] for k, p in pairs.items()}
    gold = z["y"][use].astype(bool)
    hits, means, by_seed, contrasts = {}, {}, {}, {}
    for k, p in selected.items():
        h = hits[k] = np.take_along_axis(gold[None], p, -1)
        ordered = not k.endswith("_set")
        means[k] = describe(h, ordered)
        if len(p) == len(SEEDS):
            by_seed[k] = {str(seed): describe(row, ordered) for seed, row in zip(SEEDS, h)}
            means[k]["sd_complete2"] = float(np.std(100.*h.all(-1).mean(1), ddof=1))
    for b in REFS:
        left, right = selected[A], selected[b]
        d = 100.*(hits[A].all(-1).astype(np.int8) - hits[b].all(-1).astype(np.int8))
        c = change(d, draws, b == "control_joint")
        same = (np.sort(left, axis=-1) == np.sort(right, axis=-1)).all(-1)
        require((d[same] == 0).all() and abs(c["points"]-means[A]["complete2"]+means[b]["complete2"]) < 1e-9,
                "Inconsistent paired evidence metric")
        c["changed_sets"] = int((~same).sum())
        if not b.endswith("_set"):
            agreed = left[..., 0] == right[..., 0]
            common = agreed & hits[A][..., 0]
            c.update(changed_anchor=int((~agreed).sum()), same_correct_anchor_rows=int(common.sum()),
                     gains_same_correct_anchor=int((d[common] > 0).sum()),
                     losses_same_correct_anchor=int((d[common] < 0).sum()),
                     gains_changed_anchor=int((d[~agreed] > 0).sum()),
                     losses_changed_anchor=int((d[~agreed] < 0).sum()))
            require(c["better"] == c["gains_same_correct_anchor"]+c["gains_changed_anchor"]
                    and c["worse"] == c["losses_same_correct_anchor"]+c["losses_changed_anchor"],
                    "Anchor accounting error")
        contrasts[A+"_minus_"+b] = c
    return dict(questions=int(use.sum()), candidates=int(z["lengths"][use].sum()),
                means=means, by_seed=by_seed, contrasts=contrasts)


def qa_cohort(outcomes, use, draws):
    fields = ("em", "f1")
    means, by_seed, contrasts = {}, {}, {}
    for k, v in outcomes.items():
        rows = v[:, use].mean(1)
        means[k] = dict(zip(fields, rows.mean(0).tolist()))
        if len(rows) == len(SEEDS):
            by_seed[k] = {str(s): dict(zip(fields, row.tolist())) for s, row in zip(SEEDS, rows)}
            means[k].update({"sd_"+f: float(x) for f, x in zip(fields, rows.std(0, ddof=1))})
    for b in ("control_joint", "phase1"):
        delta = outcomes[A][:, use] - outcomes[b][:, use]
        contrasts[A+"_minus_"+b] = {f: change(delta[..., j], draws) for j, f in enumerate(fields)}
    return dict(questions=int(use.sum()), means=means, by_seed=by_seed, contrasts=contrasts)


def evaluate(ds, results=Path("results"), draws=DRAWS):
    root = Path(results)/ds
    with np.load(root/"scores.npz", allow_pickle=False) as f:
        z = dict(f)
    pairs = validate(z)
    audit, outcomes = check_files(root, ds, z, pairs)
    all_q = np.ones(len(z["y"]), bool)
    parts = {"all": cohort(z, pairs, all_q, draws)}
    for label in sorted(set(z["types"])):
        parts["type_"+label] = cohort(z, pairs, z["types"] == label)
    qa = {}
    if outcomes:
        for name, use in (("all", all_q), ("non_yesno", ~z["yesno"])):
            if use.any():
                qa[name] = qa_cohort(outcomes, use, draws)
    return dict(dataset=ds, seeds=SEEDS, audit=audit, results=parts, qa=qa,
                bootstrap=dict(draws=draws, seed=RNG_SEED, family=2,
                    method="Paired percentile bootstrap. Independently resample normalized questions "
                           "and the five matched seeds. Condition on the fixed tree and teacher fits. "
                           "Questions may share passages. Primary Complete@2 comparisons use 97.5% "
                           "Bonferroni intervals for 95% family coverage across two datasets. "
                           "Other intervals are marginal 95%. Types and reader scores are exploratory."))


def render(r):
    name = {"wiki": "2WikiMultiHopQA", "hotpot": "HotpotQA"}[r["dataset"]]
    lines = ["# "+name+" · paired Phase 3 evaluation", "",
             "Complete@2 requires both annotated passages in a supplied pool. Recall@2 is the "
             "mean fraction recovered. Values are percentages, differences in percentage points. "
             "Seed SD is the sample standard deviation. A dash indicates an inapplicable measurement.", "",
             "Conditional decoding fixes the learned first pick and takes its highest-scoring "
             "partner. Independent decoding takes the two highest first-passage logits. Set "
             "decoding maximizes the unordered pair score. Warm-up precedes full fine-tuning. "
             "Phase 1 combines Source with the fixed partner teacher. The tree hybrid replaces "
             "Source with tree logits. Neither fixed tree comparator varies across seeds.", "",
             r["bootstrap"]["method"], ""]
    if r["audit"]["missing"]:
        lines += ["Missing verification inputs include "+", ".join(r["audit"]["missing"])+".", ""]
    fmt = lambda v: "—" if v is None else f"{v:.3f}"
    ci = lambda v: "—" if v is None else f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    for group, v in r["results"].items():
        lines += [f"## {group} ({v['questions']:,} questions)", "",
                  "| Method | Complete@2 | Seed SD | Recall@2 | First correct | Second given correct first |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for k, m in v["means"].items():
            fields = ("complete2", "sd_complete2", "recall2", "first_hit", "second_given_first")
            lines.append("| "+k+" | "+" | ".join(fmt(m.get(f)) for f in fields)+" |")
        lines += ["", "| Complete@2 by seed | "+" | ".join(map(str, SEEDS))+" |", "| --- |"+" ---: |"*5]
        for k, rows in v["by_seed"].items():
            lines.append("| "+k+" | "+" | ".join(fmt(row["complete2"]) for row in rows.values())+" |")
        if group == "all":
            lines += ["", "Counts pool question–seed rows. Same-first counts require identical correct first picks.",
                      "", "| Revised conditional minus | Change | 95% CI | Adjusted CI | Positive seeds | Gains | Losses | Same-first rows | Same-first gains | Same-first losses |",
                      "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for b in REFS:
                c = v["contrasts"][A+"_minus_"+b]
                lines.append(f"| {b} | {c['points']:+.3f} | {ci(c['ci95'])} | {ci(c.get('bonferroni_97_5'))} | "
                             f"{c['wins']}/5 | {c['better']} | {c['worse']} | {c.get('same_correct_anchor_rows','—')} | "
                             f"{c.get('gains_same_correct_anchor','—')} | {c.get('losses_same_correct_anchor','—')} |")
        lines.append("")
    if not r["qa"]:
        lines += ["Reader scores were unavailable.", ""]
    for group, v in r["qa"].items():
        lines += [f"## Frozen extractive reader · {group} ({v['questions']:,} questions)", "",
                  "The reader sees retrieval order and has no dedicated yes/no classifier.", "",
                  "| Method | EM | Token F1 |", "| --- | ---: | ---: |"]
        for k, m in v["means"].items():
            lines.append(f"| {k} | {m['em']:.3f} | {m['f1']:.3f} |")
        lines += ["", "| Revised conditional minus | EM change [95% CI] | F1 change [95% CI] |",
                  "| --- | --- | --- |"]
        for b in ("control_joint", "phase1"):
            c = v["contrasts"][A+"_minus_"+b]
            lines.append("| "+b+" | "+" | ".join(f"{m['points']:+.3f} {ci(m['ci95'])}" for m in c.values())+" |")
        lines.append("")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("wiki", "hotpot", "both"), default="both")
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("analysis"))
    args = p.parse_args()
    for ds in (SIZES if args.dataset == "both" else (args.dataset,)):
        report = evaluate(ds, args.results)
        folder = args.out/ds
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"eval.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        (folder/"tables.md").write_text(render(report), encoding="utf-8")
        print(ds, "Complete@2", {k:round(v["complete2"],3)
              for k, v in report["results"]["all"]["means"].items()}, flush=True)
        print("Primary", report["results"]["all"]["contrasts"][A+"_minus_control_joint"], flush=True)
        if report["qa"]:
            print(ds, "QA", report["qa"]["all"]["means"], flush=True)
