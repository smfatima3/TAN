"""Check the public H5 study with the Python standard library, from any directory."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"results/retrieval/transfer"
SEEDS = (42, 73, 101, 151, 211)
MODES = ("learned3", "equal3", "learned1", "equal1")
FIELDS = ("complete", "f1", "recall", "ndcg", "complete5")
REFERENCES = {"h3_hybrid": "hybrid", "h3_uniform": "uniform", "setce": "setce"}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(x, y, label):
    check(math.isclose(x, y, rel_tol=0, abs_tol=1e-8), f"{label} {x} vs {y}")


def population(row, questions, eligible):
    counts = row["counts"]
    check(counts["questions"] == questions and counts["eligible"] == eligible, "population")
    arms = set(MODES) | set(REFERENCES) | {"frozen_" + k for k in ("equal1","equal3","learned1","base")}
    check(set(row["means"]) == set(row["by_seed"]) == arms, "arms")
    check(set(row["contrasts"]) == arms - {"learned3"}, "comparisons")
    for metric in FIELDS:
        n = eligible if metric.startswith("complete") else questions
        values = {}
        for name, data in row["by_seed"].items():
            scores = [data[str(s)][metric] for s in SEEDS]
            check(len(data) == 5 and all(0 <= v <= 100 for v in scores), name)
            close(mean(scores), row["means"][name][metric], name+" "+metric)
            values[name] = scores
        def diff(a, b):
            return [x-y for x,y in zip(values[a],values[b],strict=True)]
        w3, w1 = diff("learned3","equal3"), diff("learned1","equal1")
        d3, d1 = diff("learned3","learned1"), diff("equal3","equal1")
        expected = {arm: diff("learned3", arm) for arm in row["contrasts"]}
        expected["weighting"] = [(x+y)/2 for x,y in zip(w3,w1)]
        expected["depth"] = [(x+y)/2 for x,y in zip(d3,d1)]
        expected["interaction"] = [x-y for x,y in zip(w3,w1)]
        for name, per_seed in expected.items():
            result = (row["contrasts"] | row["factorial"])[name][metric]
            check(result["questions"] == n and sum(result[k] for k in ("better","worse","tied")) == 5*n,
                  "paired denominators")
            close(mean(per_seed), result["points"], name+" difference")
            for x, y in zip(per_seed, result["paired_seed_points"], strict=True):
                close(x, y, name+" paired seed")
            check(result["wins"] == sum(x > 1e-10 for x in per_seed), name+" wins")
            check(-200 <= result["low"] <= result["high"] <= 200, "interval")
            if metric.startswith("complete") and name in row["contrasts"]:
                close(100*(result["better"]-result["worse"])/(5*n), result["points"], "paired cases")


def main():
    report = json.loads((BASE/"analysis.json").read_bytes())
    audit = json.loads((BASE/"audit.json").read_bytes())
    graph = json.loads((BASE/"paths.json").read_bytes())
    extra = json.loads((BASE/"diagnostics.json").read_bytes())
    ties = json.loads((BASE/"ties.json").read_bytes())
    check(extra["archive_sha256"] == report["archive_sha256"], "diagnostic inputs")
    check(ties["rows"] <= ties["total"] == 48315 and sum(ties["by_hop"].values()) == ties["questions"]
          and 0 <= ties["max_error"] <= ties["tolerance"] <= 1e-14, "tied reader links")
    ref = BASE.parent/"comparisons/analysis.json"
    old = json.loads(ref.read_bytes())
    check(report["reference_sha256"] == sha(ref) and report["complete"], "reference")
    check(report["seeds"] == list(SEEDS) and report["modes"] == list(MODES), "study design")
    check(report["bootstrap"]["draws"] == 10000, "resampling")
    calls = audit["datasets"][0]["manifest"]["gpu_calls"]
    check(len(calls) == audit["calls"] and 1 <= len(calls) <= 5, "call count")
    check(all(0 < c["seconds"] <= 115 for c in calls), "allocation time")
    close(sum(c["seconds"] for c in calls), audit["seconds"], "GPU time")
    jobs = [[ds,m,s] for s in SEEDS for ds in ("qasper","musique") for m in MODES]
    check([job for c in calls for job in c["jobs"]] == jobs, "training schedule")
    check([x["dataset"] for x in audit["datasets"]] == ["qasper","musique"], "datasets")
    for entry in audit["datasets"]:
        ds, meta = entry["dataset"], entry["manifest"]
        result, paths = report["results"][ds], graph["results"][ds]
        previous = old["results"][ds]
        check(meta["gpu_calls"] == calls and meta["dataset"] == ds, "training log")
        check(entry["sha256"] == result["run_sha256"] == report["archive_sha256"][f"TAN-h5-{ds}.zip"],
              "archive alignment")
        check(entry["edges_sha256"] == paths["edges_sha256"], "graph alignment")
        check(result["labels_sha256"] == paths["labels_sha256"] == previous["labels_sha256"]
              == meta["data"]["validation"]["labels_sha256"], "label alignment")
        check(result["counts"] == previous["counts"] and entry["candidates"] == result["counts"]["candidates"],
              "pool alignment")
        check(len(meta["source"]) >= 17, "missing training modules")
        for filename, digest in meta["source"].items():
            check(Path(filename).name == filename and sha(ROOT/"retrieval"/filename) == digest, filename)
        check(len(meta["fits"]) == entry["verified_checkpoints"] == 20, "checkpoint count")
        check([(r["mode"],r["seed"]) for r in meta["fits"]] == [(m,s) for s in SEEDS for m in MODES],
              "checkpoint order")
        check(all(r["parameters"] == 29505 and r["sender_delta_l2"] > 0 and
                  r["epochs"] == len(r["losses"]) == 6 and all(map(math.isfinite, r["losses"]))
                  for r in meta["fits"]), "fit diagnostics")
        for key, limit in (("mass",2e-6), ("propagation",5e-5), ("replay",2e-3)):
            check(0 <= entry["maximum_error"][key] < limit, key)
        check(entry["minimum_encoder_cosine"] > .999 and entry["encoder_samples"] == 16, "encoder")
        for k, v in REFERENCES.items():
            for seed in map(str, SEEDS):
                for field in FIELDS:
                    close(result["by_seed"][k][seed][field], previous["by_seed"][v][seed][field],
                          "prior scores")
        if ds == "qasper":
            population(result, 888, 217)
            population(result["without_singleton"], 115, 115)
        else:
            population(result, 2417, 2417)
            for h, n in enumerate((1252, 760, 405), 2):
                population(result["by_hop"][str(h)], n, n)
            for arm, table in result["means"].items():
                for k, value in table.items():
                    close(sum(x["means"][arm][k]*x["counts"]["questions"]
                              for x in result["by_hop"].values())/2417, value, "hop totals")
        for h, data in paths["counts"].items():
            group = result if h == "all" else result["by_hop"][h]
            counts = group["counts"]
            diagnostic = extra["results"][ds][h]
            check(diagnostic["questions"] == counts["eligible"], "diagnostic sample")
            for k, v in diagnostic["one_step_minus"].items():
                close(group["means"]["learned1"]["complete"] - group["means"][k]["complete"],
                      v["points"], "one-step difference")
            for arm, info in diagnostic.get("support_counts", {}).items():
                hist = info["missing_at_four"]
                check(len(hist) == int(h)+1 and sum(hist) == info["total"] == counts["questions"]*5,
                      "support histogram")
                scores = group["means"][arm]
                close(100*hist[0]/info["total"], scores["complete"], "complete count")
                close(100*(hist[0]+info["completed_at_five"])/info["total"], scores["complete5"], "rank five")
                close(100*sum(c*(int(h)-i) for i,c in enumerate(hist))/(info["total"]*int(h)),
                      scores["recall"], "support recall")
            check(0 <= data["original"] <= data["extended"] <= data["queries"] == counts["eligible"],
                  "graph counts")
        print(ds, "20 fits, source hashes, populations and paired differences agree")
    print("PASS. Raw predictions are required to recompute intervals and replay model weights.")


if __name__ == "__main__":
    main()
