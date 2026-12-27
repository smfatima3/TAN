"""Consistency checks for the public H10 reports. Standard library only.

Run python retrieval/check_strength_reports.py from the repository root.
These are checks on published aggregates. Use the separate replay files
to recompute metrics and intervals from saved predictions.
"""
from pathlib import Path
import json
from math import isclose, isfinite
from statistics import mean

BASE = Path(__file__).resolve().parents[1]/"results/retrieval/strength"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(a, b, label):
    require(isclose(a, b, abs_tol=1e-7), f"{label}: {a} versus {b}")


def read(d, name):
    return json.loads((BASE/d/(name+".json")).read_bytes())


def check_cohort(block, primary):
    scores = block["means"]
    for name, row in scores.items():
        for k, value in row.items():
            require(isfinite(value) and 0 <= value <= 100, name+" "+k)
            if name in block["by_seed"]:
                close(value, mean(s[k] for s in block["by_seed"][name].values()), name+" "+k)
        if "complete2" in row:
            require(row["complete2"] <= row["complete4"] and row["recall2"] <= row["recall4"], name)
            for k in ("2", "4"):
                require(row["complete"+k] <= row["recall"+k]+1e-8, name+" recall")
    for contrast, fields in block["contrasts"].items():
        left, right = contrast.split("_minus_")
        for k, row in fields.items():
            close(scores[left][k] - scores[right][k], row["points"], contrast+" "+k)
            close(mean(row["paired_seed_points"]), row["points"], contrast+" seeds")
            require(row["low"] <= row["high"], contrast)
            adjusted = row.get("bonferroni_98_75")
            require((adjusted is not None) == (contrast in primary and k in ("complete2", "f1")), contrast)
            if adjusted:
                require(adjusted[0] <= row["low"] <= row["high"] <= adjusted[1], contrast)


def check(d, n):
    report, audit, log, temp = [read(d, k) for k in ("summary", "audit", "provenance", "common_tau")]
    digest = report["input_sha256"]
    require(digest == audit["input_sha256"]["scores.npz"] == log["scores_sha256"]
            == temp["scores_sha256"], "scores digest")
    require(len(report["primary_pairs"]) == 4 and report["bootstrap"]["draws"] == 10000, "plan")
    require(audit["completed"] == 30 and audit["within_tolerance"]
            and audit["question_model_pairs"] == 30*n and audit["reader"]["requests"] == 32*n
            and audit["reader"]["order_verified"] and log["checks"]["verified_checkpoints"] == 30,
            "checkpoints or reader")
    allq = report["results"]["all"]
    require(allq["questions"] == n and report["results"]["non_yesno"]["questions"] ==
            n - allq["yesno_questions"], "sample counts")
    for k, cohort in report["results"].items():
        if cohort:
            check_cohort(cohort, report["primary_pairs"] if k == "all" else [])
    for enc, row in temp["results"].items():
        for k in ("complete2", "complete4"):
            r = row[k]
            close(r["saved"], allq["means"][enc+"_temperature"][k], "temperature")
            close(r["original"] - r["common"], r["points"], "intervention")
    if d == "wiki":
        require(not any(log["split"]["overlap"].values()), "unexpected overlap")
        groups = read(d, "breakdown")
        require(groups["scores_sha256"] == digest, "types digest")
        for block in groups["results"].values():
            check_cohort(block, [])
        for name, row in allq["means"].items():
            for k, value in row.items():
                close(value, sum(b["questions"]*b["means"][name][k] for b in
                                 groups["results"].values())/n, "type aggregation")
        cue = read(d, "cues")
        require(cue["scores_digest"] == digest, "title diagnostic digest")
        close(cue["tree_correct"]*100/n, allq["means"]["trees"]["complete2"], "tree count")
    else:
        refits = read(d, "refits")
        require(refits["inputs_sha256"]["h10"] == digest and all(refits["matching_arrays"].values()),
                "refit alignment")
        for name, row in refits["methods"].items():
            for k, v in row["h10"].items():
                close(v, allq["means"][name][k], "refit "+name)
    print(d, n, "questions. Aggregate checks passed.")


if __name__ == "__main__":
    check("wiki", 2500)
    check("hotpot", 10000)
