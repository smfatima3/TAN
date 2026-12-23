"""Offline integrity and arithmetic checks for the public aggregate tables."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import math
import statistics

from materialize_evidence import constant, materialize

RESULTS=Path(__file__).resolve().parents[1]/"results"/"retrieval"
SEEDS=["42","73","101","151","211"]
ANCHORS={"hybrid","uniform","mix"}
FROZEN={"minilm","bge","ettin","bear","contriever"}
REPEATED={"setce","cage","combined"}
METRICS={"complete","f1","recall","ndcg","complete5"}


def load(name):
    return json.loads((RESULTS/name).read_bytes())


def same(a,b):
    if not math.isclose(a,b,abs_tol=1e-7):
        raise ValueError(f"Difference in reported metrics {a} versus {b}")


def check_sources(kind,hashes):
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        materialize(kind,folder)
        for name,key in hashes.items():
            if Path(name).name!=name or hashlib.sha256((folder/name).read_bytes()).hexdigest()!=key:
                raise ValueError(f"Source mismatch in {kind}/{name}")


def check_pairs(anchors,ref,means):
    for name,by_metric in ref.items():
        for metric,c in by_metric.items():
            same(anchors[metric]-means[name][metric],c["points"])
            if not -100<=c["low"]<=c["high"]<=100:
                raise ValueError("Invalid confidence limits")


def check_seeds(info,arms,single=()):
    if set(info["by_seed"])!=arms or set(info["means"])!=arms:
        raise ValueError("Missing or unexpected arm")
    for arm,records in info["by_seed"].items():
        seeds=["fixed"] if arm in FROZEN else SEEDS[:1] if arm in single else SEEDS
        if set(records)!=set(seeds) or set(info["means"][arm])!=METRICS:
            raise ValueError("Seed or metric coverage for "+arm)
        for metric,value in info["means"][arm].items():
            same(value,statistics.mean(s[metric] for s in records.values()))


def check_manifest(cmp):
    primary=cmp["manifest"]
    bootstrap=cmp["bootstrap"]
    seeds=list(map(int,SEEDS))
    if (primary["status"]!="complete" or primary["seeds"]!=seeds or
        bootstrap["fitted_seeds"]!=seeds or set(bootstrap["fixed_h4"])!=FROZEN or
        set(primary["source"])!=set(constant("h4_run.py","SOURCES"))):
        raise ValueError("Primary comparison configuration")
    check_sources("comparison",primary["source"])
    if "supplement" not in cmp:
        if (bootstrap["paired_h4"]!=["paraset"] or
            bootstrap["single_seed_h4"]!={arm:42 for arm in REPEATED}):
            raise ValueError("Expected the single-seed analysis")
        print("Primary analysis only. CAGE, SetCE and the combined arm use seed 42.")
        return
    extra=cmp["supplement"]
    if (extra["status"]!="complete" or extra["seeds"]!=seeds[1:] or
        bootstrap["single_seed_h4"] or set(bootstrap["paired_h4"])!=REPEATED|{"paraset"} or
        set(extra["source"])!=set(primary["source"])|{"h4_repeats.py"}):
        raise ValueError("Supplemental comparison configuration")
    check_sources("comparison",extra["source"])
    for field in ("datasets","models","spacy","budget","training_counts",
                  "qasper_revision","musique_revision"):
        if extra[field]!=primary[field]:
            raise ValueError("Supplement disagrees with primary run on "+field)
    jobs={f"{ds}-{arm}-{seed}":int(seed) for ds in ("qasper","musique")
          for arm in REPEATED|{"paraset"} for seed in SEEDS[1:]}
    if {key:r["seed"] for key,r in extra["records"].items()}!=jobs:
        raise ValueError("Supplemental fit grid")
    print("Supplement included. CAGE, SetCE and the combined arm use five seeds.")


def check_replay(cmp,ds):
    result=cmp["results"][ds]
    proposals=result["proposals_by_seed"]
    agreement=result["paraset_agreement"]
    rows=agreement["by_seed"]
    if (set(proposals)!=set(SEEDS) or result["proposals"]!=proposals["42"] or
        set(rows)!=set(SEEDS[1:])):
        raise ValueError("Proposal or replay seed coverage")
    for seed in SEEDS:
        first=seed=="42"
        records=cmp["manifest" if first else "supplement"]["records"]
        key=ds+"-combined"+("" if first else "-"+seed)
        if proposals[seed]["count"]!=records[key]["eval_sets"]:
            raise ValueError("Proposal count disagrees with SetCE evaluations")
    for row in rows.values():
        q,n=result["counts"]["questions"],result["counts"]["candidates"]
        if (row["questions"]!=q or row["candidates"]!=n or
            not 0<=row["changed_topk_sets"]<=row["changed_rankings"]<=q or
            not 2*row["changed_rankings"]<=row["changed_slots"]<=n or
            row["exact"]!=(row["changed_slots"]==0) or
            row["exact"] and any(row["replay_minus_original"].values())):
            raise ValueError("Inconsistent ParaSet ranking agreement")
    for field in ("questions","candidates","changed_slots","changed_rankings","changed_topk_sets"):
        if agreement[field]!=sum(row[field] for row in rows.values()):
            raise ValueError("ParaSet replay total for "+field)
    if agreement["exact"]!=all(row["exact"] for row in rows.values()):
        raise ValueError("ParaSet replay flag")
    print(ds,"ParaSet replay",agreement["changed_topk_sets"],"changed sets across",
          agreement["questions"],"question-seed pairs")


def verify(comparison=None):
    ext=load("hybrid/external-analysis.json")
    cmp=load(comparison or "comparisons/analysis.json")
    if not cmp["complete"] or cmp["missing"]:
        raise ValueError("Incomplete comparison grid")
    check_sources("external",ext["manifest"]["source"])
    check_manifest(cmp)
    for dataset,questions,n,eligible in (("qasper",888,40973,217),("musique",2417,48315,2417)):
        train=load(f"hybrid/{dataset}-analysis.json")
        audit=load(f"hybrid/{dataset}-audit.json")
        check_sources("train",audit["source_sha256"])
        bases=ext["results"][dataset]
        comparisons=cmp["results"][dataset]
        pools=cmp["manifest"]["datasets"][dataset]
        if (pools!=ext["manifest"]["datasets"][dataset] or pools["candidates"]!=n or
            pools["questions"]!=questions or train["counts"]["eligible"]!=eligible or
            train["counts"]["fits"]!=35 or audit["verified_checkpoints"]!=35):
            raise ValueError(dataset+" sample or checkpoint counts")
        if len({r["run_sha256"] for r in (train,audit,bases,comparisons)})!=1:
            raise ValueError(dataset+" run digest")
        if len({r["labels_sha256"] for r in (train,audit,pools,comparisons)})!=1:
            raise ValueError(dataset+" label digest")
        for field,value in comparisons["counts"].items():
            if audit["validation"][field]!=value:
                raise ValueError(dataset+" count mismatch for "+field)
        check_seeds(train,set(train["modes"]))
        arms=FROZEN|REPEATED|{"paraset"}
        check_seeds(comparisons,ANCHORS|arms,cmp["bootstrap"]["single_seed_h4"])
        if "supplement" in cmp:
            check_replay(cmp,dataset)
        for metric in METRICS:
            same(bases["means"]["ettin"][metric],comparisons["means"]["ettin"][metric])
            for arm in ANCHORS:
                for seed in SEEDS:
                    same(train["by_seed"][arm][seed][metric],comparisons["by_seed"][arm][seed][metric])
        if (set(comparisons["contrasts"])!=ANCHORS or
            any(set(c)!=arms for c in comparisons["contrasts"].values())):
            raise ValueError("Comparison contrast grid")
        for result in (train,bases):
            check_pairs(train["means"]["hybrid"],result["contrasts"],result["means"])
        for arm,comp in comparisons["contrasts"].items():
            check_pairs(train["means"][arm],comp,comparisons["means"])
        print(dataset,questions,"queries",n,"candidates",eligible,"eligible")
    print("PASS. Sources, sample alignment, seed averages and aggregate differences agree.")
    print("Recomputing the bootstrap intervals requires the original per-question predictions.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--comparison",type=Path,help="Check a supplied primary or paired H4 JSON report")
    args=cli.parse_args()
    verify(args.comparison.resolve() if args.comparison else None)
