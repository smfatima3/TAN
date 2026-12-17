"""Audit the published retrieval studies offline using Python's standard library.

Run python tools/verify_results.py from the repository root. An optional positional
argument overrides results/retrieval. This script only reads aggregate data.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from pathlib import Path


SEEDS = [42, 73, 101, 151, 211]
SPLITS = {"validation": (888, 276, "f1_3"), "squad_dev": (10570, 48, "mrr")}
METRICS = "f1_3 recall_3 all_3 hit_3 mrr hit_1 ndcg_10 recall_5 mrr_10 hit_5 hit_10".split()
HEADS = {"ultra_dense", "ultra_self", "ultra_local", "ultra_knn", "ultra_adaptive"}
TRACKS = {"body": ("dense", "self", "local", "knn"),
          "hybrid": ("dense", "self", "local", "knn"),
          "paper": ("dense", "self", "local", "knn", "section", "point")}
DIGESTS = {
    "lexical": "d7a3a16d9b5bb986c26ed4350298a26110fbc87ab6367854fc0476d85a36194a",
    "development": "d26baf4e10762c1f5f985adc7891a1b358b645d9b18d834bd3049e4e49035e8d",
    "extension": "6a9b796ebc7fd8dd9c1d07b6bb223fff41638123f0952b101fc4275a0e4b5fbd",
}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def close(observed, expected, context):
    require(math.isclose(float(observed), expected, abs_tol=1e-9, rel_tol=1e-9),
            f"{context} reported {observed}, calculated {expected}")


def rows(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_digest(folder):
    # Hash sorted file names and contents, tolerating Git's line-ending conversion.
    digest = hashlib.sha256()
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        if path.suffix in {".csv", ".json"}:
            text = path.read_text(encoding="utf-8-sig").rstrip("\n")
            digest.update(path.name.encode() + b"\0" + text.encode() + b"\0")
    require(digest.hexdigest() == DIGESTS[folder.name],
            f"{folder} CSV/JSON files differ from the published run")


def check_lexical(folder):
    check_digest(folder)
    for split, counts in (("validation", (888, 276)), ("test", (1309, 408))):
        data = json.loads((folder / (split + "-summary.json")).read_text(encoding="utf-8-sig"))
        overall = data["groups"]["overall"]
        require(data["seed_order"] == SEEDS and data["metrics"][0] == "f1", split + " lexical plan")
        require((overall["n"], overall["papers"]) == counts, split + " lexical coverage")
        scores = overall["scores"]
        for name, row in scores.items():
            key = f"lexical/{split} {name}"
            close(row["mean"][0], stats.mean(row["f1_seeds"]), key + " mean F1")
            if "f1_sd" in row:
                close(row["f1_sd"], stats.stdev(row["f1_seeds"]), key + " F1 SD")
            if "knn_minus_row_f1_ci" in row:
                diff = scores["knn"]["mean"][0] - row["mean"][0]
                close(row["knn_minus_row_f1_ci"][0], diff, key + " difference")
        print(f"lexical/{split}: {len(scores)} overall F1 scores, {counts[0]} questions")


def check_plans(dev, ext):
    a, b = [json.loads((p / "plan.json").read_text(encoding="utf-8-sig")) for p in (dev, ext)]
    require(a["profile"] == b["profile"] == "full" and b["status"] == "complete", "run status")
    require(a["seeds"] == b["seeds"] == SEEDS, "seed list")
    require(a["evaluations"] == b["splits"] == list(SPLITS), "evaluation splits")
    for field in ("qasper_revision", "squad_sha256"):
        require(a[field] == b[field], field)
    for key in ("ultrabert", "ettin"):
        require(a["revisions_2026"][key] == b["model_pins"][key], key + " revision")
    for split, dims in {"train": (2098, 823), **SPLITS}.items():
        for plan in (a, b):
            counts = plan["coverage"][split]
            require((counts["scored"], counts["scored_papers"]) == dims[:2], split + " coverage")
            excluded = counts.get("unmatched", 0) + counts.get("no_evidence", 0)
            require(counts["scored"] + excluded == counts["questions"], split + " exclusions")

    jobs = {(t, m, s) for t in TRACKS for m in TRACKS[t] for s in SEEDS}
    jobs.update({("tree", "full", 42), ("tree", "body", 42)})
    require(set(map(tuple, a["fit_jobs"])) == jobs and len(a["fit_jobs"]) == a["completed_fits"] == 72,
            "development fit list")
    jobs = {(m, s) for m in HEADS | {"hqdr_reimpl"} for s in SEEDS}
    fits = rows(ext, "training")
    require(set(map(tuple, b["fit_jobs"])) == jobs == {(r["method"], int(r["seed"])) for r in fits},
            "extension fit list")
    require(len(fits) == len(b["fit_jobs"]) == b["completed_runs"] == 30 and b["optimization_stages"] == 35,
            "extension run and training stage counts")
    history = rows(ext, "hqdr-losses")
    epochs = {(s, stage, e) for s in SEEDS for stage, n in [("quantize", 20), ("retrieval", 5)]
              for e in range(1, n + 1)}
    require(len(history) == len(epochs) and all(math.isfinite(float(r["loss"])) for r in history)
            and {(int(r["seed"]), r["stage"], int(r["epoch"])) for r in history} == epochs,
            "HQDR loss history")
    degrees = rows(ext, "adaptive-degrees")
    require(len(degrees) == 10 and {(r["split"], int(r["seed"])) for r in degrees}
            == {(split, s) for split in SPLITS for s in SEEDS}, "adaptive degree rows")
    for r in degrees:
        counts = [int(r["k" + str(k)]) for k in range(4)]
        require(sum(counts) == int(r["nodes"]) == b["coverage"][r["split"]]["pairs"], "node counts")
        edges = sum(k * count for k, count in enumerate(counts))
        require(edges == int(r["edges"]), "edge counts")
        close(r["mean_degree"], edges / sum(counts), "mean degree")


def check_effects(folder, split, diagnostics, vectors):
    """Recompute TAN minus Self and the change in that gap with MiniLM."""
    for r in rows(folder, split + "-graph-effects"):
        field, group, effect = r["metric"], r["group"], r["effect"]

        def gap(track):
            left, right = track + "_knn", track + "_self"
            if group == "all":
                return [a - b for a, b in zip(vectors[left][field], vectors[right][field])]
            col = {"feasible_multi": "feasible_multi_all_3", "cross_feasible_multi": "cross_feasible_all_3"}[group]
            return [float(diagnostics[left][col]) - float(diagnostics[right][col])]

        if effect == "hybrid_minus_body":
            values = [h - b for h, b in zip(gap("hybrid"), gap("body"))]
        else:
            values = gap(effect)
        close(r["difference"], stats.mean(values), f"{split} {field} {effect}")
        if group == "all":
            close(r["seed_sd"], stats.stdev(values), f"{split} {field} {effect} SD")


def check_sensitivity(root, split, expected):
    data = [r for r in rows(root, "seed-sensitivity") if r["split"] == split]
    require(len(data) == len(expected), split + " sensitivity row count")
    for r in data:
        key = (r["left"], r["right"], r["metric"], int(r["seed"]))
        difference, omitted = expected.pop(key)
        close(r["difference_points"], difference, f"{split} {key} seed difference")
        close(r["mean_omitting_this_seed_points"], omitted, f"{split} {key} leave-one-out")
    print(f"{split}: {len(data)} paired seed and leave-one-out comparisons")


def check_scores(folder, split):
    questions, docs, main = SPLITS[split]
    dev = folder.name == "development"
    if dev:
        trained = {t + "_" + m for t in TRACKS if split == "validation" or t != "paper" for m in TRACKS[t]}
        fixed = {"tfidf", "bm25", "minilm", "granite_r2", "bekko", "ultrabert", "ettin"}
        if split == "validation":
            fixed.update({"tree8", "tree10"})
    else:
        trained = HEADS | ({"hqdr_reimpl"} if split == "validation" else set())
        fixed = {"ultrabert", "bm25"} | ({"mpnet"} if split == "validation" else set())

    tag = f"{folder.name}/{split}"
    means = rows(folder, split + "-retrieval")
    tab = {r["condition"]: r for r in means}
    require(set(tab) == trained | fixed and len(tab) == len(means), tag + " methods")
    diag = {r["condition"]: r for r in rows(folder, split + "-diagnostics")} if dev else tab
    by_seed = rows(folder, split + "-by-seed")
    require(len(by_seed) == 5 * len(trained) + len(fixed), tag + " per-seed count")
    vectors = {}
    for name, row in tab.items():
        group = [r for r in by_seed if r["condition"] == name]
        expected = list(map(str, SEEDS)) if name in trained else ["fixed"]
        require([r["seed"] for r in group] == expected, tag + " seeds for " + name)
        d = diag[name]
        require((int(d["questions"]), int(d["documents"])) == (questions, docs), tag + " counts")
        vectors[name] = {}
        for field in METRICS:
            values = [float(r[field]) for r in group]
            key = f"{tag} {name} {field}"
            require(all(0 <= v <= 1 for v in values), key + " out of range")
            close(row[field], stats.mean(values), key)
            vectors[name][field] = values * 5 if name in fixed else values
        if name in trained:
            close(d["primary_seed_sd"], stats.stdev(vectors[name][main]), tag + " SD for " + name)
        if split == "squad_dev":
            for r in group:
                close(r["hit_3"], 2 * float(r["f1_3"]), tag + " single-target identity")
    if dev:
        check_effects(folder, split, diag, vectors)
    contrasts = rows(folder, split + "-contrasts")
    sensitivity = {}
    for r in contrasts:
        left, right = r["left"], r["right"]
        field = r["primary"] if dev else r["metric"]
        group = r.get("group", "all")
        col = {"feasible": "all_feasible", "cross": "all_cross", "all": field}[group]
        delta = float(tab[left][col]) - float(tab[right][col])
        key = f"{tag} {left} minus {right} {col}"
        close(r["difference"], delta, key)
        require(float(r["low"]) - 1e-9 <= delta <= float(r["high"]) + 1e-9, key + " interval")
        if not dev and group == "all" and (left in trained or right in trained):
            paired = [a - b for a, b in zip(vectors[left][field], vectors[right][field])]
            close(r["paired_seed_sd"], stats.stdev(paired), key + " paired SD")
            require(int(r["seeds_positive"]) == sum(v > 0 for v in paired), key + " seed wins")
            if field == main:
                for i, seed in enumerate(SEEDS):
                    others = paired[:i] + paired[i + 1:]
                    sensitivity[left, right, field, seed] = 100 * paired[i], 100 * stats.mean(others)
    if not dev:
        check_sensitivity(folder.parent, split, sensitivity)
    print(f"{tag}: {len(tab)} method means, {len(by_seed)} seed/fixed rows, {len(contrasts)} contrasts")
    return tab


def check_timings(folder):
    trials = rows(folder, "efficiency-trials")
    summary = rows(folder, "efficiency")
    times, sizes = {}, {}
    for r in trials:
        key = (r["split"], r["method"], r["stage"])
        sample, repeat = int(r["sample"]), int(r["trial"])
        index = key + (sample, repeat)
        require(index not in times and 0 <= sample < 8 and 0 <= repeat < 3, f"timing key {index}")
        times[index] = float(r["milliseconds"])
        require(math.isfinite(times[index]) and times[index] > 0, f"timing duration {index}")
        size = int(r["candidates"])
        require(size == sizes.setdefault((r["split"], sample), size), f"timing candidates {index}")
    require(len(times) == 816 and len(summary) == 34, "timing counts")
    for r in summary:
        key = (r["split"], r["method"], r["stage"])
        values = [times[key + (i, j)] for i in range(8) for j in range(3)]
        require(int(r["trials"]) == len(values) and int(r["documents"]) == 8, f"timing sample {key}")
        close(r["median_ms"], stats.median(values), f"median {key}")
        close(r["p95_ms"], stats.quantiles(values, n=100, method="inclusive")[94], f"p95 {key}")
        close(r["queries_per_second"], 1000 / stats.mean(values), f"throughput {key}")
    pairs = rows(folder.parent, "paired-timings")
    expected = {(s, t, i) for s in SPLITS for t in ("end_to_end", "head_only", "graph_only")
                for i in range(8)}
    for r in pairs:
        split, stage, sample = r["split"], r["stage"], int(r["sample"])
        key = (split, stage, sample)
        expected.remove(key)
        require(int(r["candidates"]) == sizes[split, sample], f"paired candidates {key}")
        fixed, adaptive = [stats.median(times[split, m, stage, sample, j] for j in range(3))
                           for m in ("ultra_knn", "ultra_adaptive")]
        close(r["fixed_ms"], fixed, f"fixed median {key}")
        close(r["adaptive_ms"], adaptive, f"adaptive median {key}")
        close(r["adaptive_minus_fixed_ms"], adaptive - fixed, f"timing difference {key}")
    require(not expected, "missing timing pairs")
    print(f"Timings: {len(times)} observations, {len(summary)} summaries, {len(pairs)} pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/retrieval"))
    root = parser.parse_args().root
    check_lexical(root / "lexical")
    dev, ext = root / "development", root / "extension"
    check_plans(dev, ext)
    for split in SPLITS:
        first, second = check_scores(dev, split), check_scores(ext, split)
        for method in ("bm25", "ultrabert"):
            for metric in METRICS:
                close(first[method][metric], float(second[method][metric]), f"{split} {method} {metric}")
    check_timings(ext)
    check_digest(dev)
    check_digest(ext)
    print("PASS: lexical study, 72 development fits and 30 extension runs match published records.")
    print("Per-question rankings and bootstrap limits cannot be regenerated from aggregates alone.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, csv.Error, ZeroDivisionError) as error:
        raise SystemExit(f"FAIL: {error}") from error
