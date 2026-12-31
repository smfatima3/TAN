"""Check aggregate reports without network access, weights or third-party packages.

Recomputes retrieval statistics and answer differences from published counts
and seed means. Raw outcomes are needed to regenerate bootstrap limits.
"""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "results" / "retrieval" / "conditional"
SIZES = {"wiki": (8000, 2000), "hotpot": (12000, 3000)}
SEEDS = [42, 73, 101, 151, 211]
ARMS = ("control_joint", "revised_joint")
STUDY = "revised_joint_minus_control_joint"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, tolerance=1e-6):
    check(math.isclose(float(a), float(b), abs_tol=tolerance, rel_tol=0), f"{a} != {b}")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def interval(v, key):
    low, high = v[key]
    check(math.isfinite(low) and math.isfinite(high) and low <= v["points"] <= high,
          "Unexpected interval " + key)


def verify_selection(root, dataset):
    folder = root / dataset
    r = json.loads((folder / "eval.json").read_bytes())
    partner = json.loads((folder / "partner.json").read_bytes())
    other = json.loads((folder / "crosscheck.json").read_bytes())
    table = rows(folder / "seeds.csv")
    train, n = SIZES[dataset]
    check([int(t["seed"]) for t in table] == r["seeds"] == SEEDS, "Seed sequence")
    check(r["dataset"] == other["dataset"] == dataset, "Dataset mismatch")
    check(sum(r["audit"]["train_types"].values()) == train and not r["audit"]["missing"],
          "Incomplete audit")
    overlap = r["audit"]["split_overlap"]
    check(len(overlap) >= 5 and not any(overlap.values()), "Recorded split overlap")
    check(r["bootstrap"]["draws"] == 100000 and r["bootstrap"]["family"] == 2, "Bootstrap")
    all_rows = r["results"]["all"]
    check(sum(r["audit"]["evaluation_types"].values()) == n == all_rows["questions"]
          == r["audit"]["unique_question_clusters"] == other["questions"], "Cohort size")
    check(sum(other[k + "_questions"] for k in ("positive", "negative", "tied")) == n,
          "Unique question counts")
    for label, m in r["audit"]["evaluation_types"].items():
        check(r["results"]["type_" + label]["questions"] == m, "Type size")
    for group, detail in r["results"].items():
        count = detail["questions"]
        c = detail["contrasts"][STUDY]
        p = partner[group.removeprefix("type_")]
        for name, scores in detail["means"].items():
            size = count if name in ("trees", "tree_hybrid") else 5 * count
            check(0 <= scores["complete_rows"] <= scores["rows"] == size, name + " rows")
            close(scores["complete2"], 100 * scores["complete_rows"] / size)
            if name in detail["by_seed"]:
                seed_rows = [detail["by_seed"][name][str(s)] for s in SEEDS]
                check(all(row["rows"] == count for row in seed_rows), "Seed rows")
                for row in seed_rows:
                    close(row["complete2"], 100 * row["complete_rows"] / count)
                close(scores["complete2"], mean(row["complete2"] for row in seed_rows))
                close(scores["sd_complete2"], stdev(row["complete2"] for row in seed_rows))
            if name in ARMS:
                e = p[name.removesuffix("_joint")]
                check(e["first_errors"] == scores["first_errors"] and
                      e["second_errors"] == scores["second_errors_after_hit"] and
                      e["first_errors"] + e["second_errors"] + scores["complete_rows"] == size,
                      "Error counts")
        check((p["same_correct_count"], p["gains"], p["losses"]) ==
              (c["same_correct_anchor_rows"], c["gains_same_correct_anchor"], c["losses_same_correct_anchor"]),
              "Anchor mismatch")
        check(c["better"] == p["gains"] + c["gains_changed_anchor"] and
              c["worse"] == p["losses"] + c["losses_changed_anchor"], "Anchor accounting")
        for key, contrast in detail["contrasts"].items():
            baseline = key.removeprefix("revised_joint_minus_")
            close(contrast["points"], detail["means"]["revised_joint"]["complete2"]
                  - detail["means"][baseline]["complete2"])
            close(contrast["points"], 100 * (contrast["better"] - contrast["worse"]) / (5 * count))
            close(contrast["points"], mean(contrast["paired_seed_points"]))
            if group == "all":
                interval(contrast, "ci95")
        if group == "all":
            interval(c, "bonferroni_97_5")
            check(c["bonferroni_97_5"][0] <= c["ci95"][0] <= c["ci95"][1] <= c["bonferroni_97_5"][1],
                  "Interval adjustment")
    effects = []
    qa = r["qa"]["all"]
    for i, t in enumerate(table):
        check(t["dataset"] == dataset and int(t["questions"]) == n, "Seed table dataset")
        s = t["seed"]
        for name, key in zip((*ARMS, "phase1", "source"), ("control", "revised", "phase1", "source")):
            check(int(t[key + "_complete"]) == all_rows["by_seed"][name][s]["complete_rows"], "Pair count")
        diff = 100 * (int(t["revised_complete"]) - int(t["control_complete"])) / n
        close(diff, t["delta_pp"])
        close(diff, all_rows["contrasts"][STUDY]["paired_seed_points"][i])
        effects.append(diff)
    primary = all_rows["contrasts"][STUDY]
    close(mean(effects), primary["points"])
    check(sum(d > 0 for d in effects) == primary["wins"], "Positive seeds")
    for i in range(5):
        close(other["leave_one_seed_out_pp"][i], mean(effects[:i] + effects[i+1:]))
    for i, metric in enumerate(("em", "f1")):
        for key in ("control", "revised"):
            close(mean(float(t[key + "_" + metric.upper()]) for t in table), qa["means"][key+"_joint"][metric])
        v = qa["contrasts"][STUDY][metric]
        interval(v, "ci95")
        close(v["points"], qa["means"]["revised_joint"][metric] - qa["means"]["control_joint"][metric])
        close(v["points"], other["qa_total_pp"][i])
        close(v["points"], other["qa_order_only_pp"][i] + other["qa_changed_pairs_pp"][i])
    return primary


def verify_controls(root):
    controls = rows(root / "development.csv")
    check(len(controls) == 4 and {(r["dataset"], r["encoder"]) for r in controls} ==
          {(ds, e) for ds in SIZES for e in ("MiniLM", "BGE")}, "Control grid")
    for r in controls:
        check(int(r["questions"]) == {"wiki": 2500, "hotpot": 10000}[r["dataset"]], "Control size")
        for method in ("global", "question"):
            diff = float(r["source"]) - float(r[method])
            close(diff, r["source_minus_" + method])
            check(float(r[method + "_lo"]) <= diff <= float(r[method + "_hi"]) and
                  0 <= int(r[method + "_wins"]) <= 5, "Control limits")
        for key in ("source", "phase1", "phase2_conditional", "phase2_independent", "phase2_unordered"):
            count = float(r[key]) * int(r["questions"]) * 5 / 100
            close(count, round(count))


if __name__ == "__main__":
    verify_controls(ROOT)
    for ds in SIZES:
        effect = verify_selection(ROOT, ds)
        print(f"{ds} Complete@2 {effect['points']:+.3f} points, {effect['wins']}/5 positive seeds")
