"""Audit a bridge QASPER ZIP offline. Usage: python verify_bridge.py run.zip

The ranks, labels and links in records.jsonl suffice to recompute scores.
This checks internal consistency and does not attest to how models were trained.
"""
import argparse
from collections import defaultdict
from io import BytesIO
from itertools import product
import json
import math
from statistics import fmean
from zipfile import ZipFile, BadZipFile

import numpy as np

from bridge_report import summarize


ARMS = ("self", "local", "knn", "mix", "tan")
SEEDS = (42, 73, 101, 151, 211)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(actual, expected, name):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), name + " fields")
        for k, v in expected.items():
            compare(actual[k], v, name+"."+k)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), name + " list")
        for i, v in enumerate(expected):
            compare(actual[i], v, f"{name}[{i}]")
    elif type(expected) is float:
        require(type(actual) in (int, float) and math.isclose(actual, expected, abs_tol=1e-8),
                f"{name} reported {actual}, recomputed {expected}")
    else:
        require(type(actual) is type(expected) and actual == expected, f"{name} mismatch")


def indices(values, n):
    require(isinstance(values, list) and all(type(i) is int and 0 <= i < n for i in values),
            "out-of-range paragraph index")
    require(len(set(values)) == len(values), "repeated paragraph")
    return frozenset(values)


def rescore(r):
    n = r["n"]
    require(type(n) is int and n > 0, "candidate count")
    gold = indices(r["gold"], n)
    order = r["order"]
    require(gold and len(indices(order, n)) == min(10, n), "gold or top ten")
    groups = [indices(g, n) for g in r["groups"]]
    require(all(2 <= len(g) <= 3 and g <= gold for g in groups), "invalid reference")
    require(len(groups) == len(set(groups)), "duplicate reference")
    require(type(r["singleton"]) is bool, "invalid singleton flag")
    anchors = frozenset().union(*groups)
    neighbors = {}
    for source, targets in r["neighbors"]:
        require(type(source) is int and source in anchors and source not in neighbors,
                "unexpected or duplicate anchor")
        dest = indices(targets, n)
        neighbors[source] = dest
        if r["mode"] == "self":
            require(dest == {source}, "incorrect Self edge")
        else:
            require(source not in dest and len(dest) == min(3, n-1), "invalid degree or loop")
            if r["mode"] in ("local", "mix", "tan"):
                count = 3 if r["mode"] == "local" else 2
                nearest = sorted(range(n), key=lambda i: abs(i-source))[1:count+1]
                require(set(nearest) <= dest, "missing local edge")
    require(set(neighbors) == anchors, "missing reference anchor")
    top = set(order[:3])
    hits = len(top & gold)
    discount = [1/math.log2(i+2) for i in range(len(order))]
    dcg = sum(d for i, d in zip(order, discount) if i in gold)
    complete = edge = None
    if groups:
        complete = float(any(g <= top for g in groups))
        edge = fmean(fmean(bool((g-{i}) & neighbors[i]) for i in g) for g in groups)
    scores = dict(f1=2*hits/(len(top)+len(gold)), recall=hits/len(gold),
                  ndcg=dcg/sum(discount[:len(gold)]), complete=complete, edge=edge)
    for key, value in scores.items():
        compare(r[key], value, key)
    return (n, gold, frozenset(groups), r["singleton"]), scores, neighbors


def check_artifacts(z, jobs, predictions):
    """When supplied, verify the complete score vector and all valid links."""
    if not any(name.startswith("artifacts/") for name in z.namelist()):
        return
    fixed = {}
    for mode, seed in jobs:
        prefix = f"artifacts/{mode}-{seed}"
        for ext in (".npz", ".safetensors"):
            name = prefix + ext
            require(z.namelist().count(name) == 1 and z.read(name), "empty or missing "+name)
        rows = sorted(predictions[mode, seed], key=lambda r: r["qid"])
        with np.load(BytesIO(z.read(prefix+".npz")), allow_pickle=False) as arrays:
            scores, edges, lengths = (arrays[k] for k in ("scores", "edges", "lengths"))
        total = sum(r["n"] for r in rows)
        require(lengths.tolist() == [r["n"] for r in rows], prefix+" lengths")
        require(scores.shape == (total,) and np.isfinite(scores).all(), prefix+" scores")
        require(edges.shape == (total, 3) and edges.dtype.kind in "iu", prefix+" edges")
        offset = 0
        for i, row in enumerate(rows):
            n = row["n"]
            require(i == row["qid"], "unexpected artifact question index")
            values = scores[offset:offset+n]
            links = edges[offset:offset+n]
            offset += n
            tie = np.random.default_rng(42).permutation(n)
            order = tie[np.argsort(-values[tie], kind="stable")][:10]
            require(order.tolist() == row["order"], prefix+" rank mismatch")
            live = links >= 0
            positions = np.arange(n)[:, None]
            require((links >= -1).all() and (links < n).all(), prefix+" invalid index")
            if mode == "self":
                require(((links == positions) == live).all() and (live.sum(1) == 1).all(),
                        prefix+" invalid Self links")
            else:
                require((links != positions).all() and (live.sum(1) == min(3, n-1)).all(),
                        prefix+" invalid neighbor degree")
                ordered = np.sort(links, axis=1)
                require(~((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any(),
                        prefix+" repeated links")
            for source, dest in row["neighbors"]:
                require(links[source, live[source]].tolist() == dest, prefix+" anchor links")
            if mode in ("local", "mix"):
                key = mode, row["pid"]
                require(fixed.setdefault(key, links.tobytes()) == links.tobytes(),
                        prefix+" fixed edges vary across queries or seeds")


def verify(path, smoke=False):
    """Recompute the complete five-arm report. Smoke mode accepts partial grids."""
    with ZipFile(path) as z:
        for name in ("manifest.json", "records.jsonl", "summary.json"):
            require(z.namelist().count(name) == 1, f"missing or repeated {name}")
        manifest = json.loads(z.read("manifest.json"))
        summary = json.loads(z.read("summary.json"))
        fits = manifest["fits"]
        jobs = {(f["mode"], f["seed"]) for f in fits}
        require(bool(jobs) and len(jobs) == len(fits), "empty or duplicated fits")
        require(all(m in ARMS and type(s) is int for m, s in jobs), "unexpected fit")
        if not smoke:
            require(jobs in (set(product(ARMS, SEEDS[:3])), set(product(ARMS, SEEDS))),
                    "expected 15 or 25 paired fits")
        for field in ("epochs", "parameters"):
            values = {f[field] for f in fits}
            require(len(values) == 1 and all(type(v) is int and v > 0 for v in values),
                    "unequal or invalid "+field)
        require(all(math.isfinite(f["seconds"]) and f["seconds"] >= 0 for f in fits),
                "fit durations")
        for f in fits:
            if "losses" in f:
                require(len(f["losses"]) == f["epochs"] and
                        all(math.isfinite(v) for v in f["losses"]), "loss history")
        labels, sizes, mixes, records = {}, {}, {}, []
        predictions = defaultdict(list)
        seen = defaultdict(set)
        with z.open("records.jsonl") as stream:
            for line, raw in enumerate(stream, start=1):
                try:
                    r = json.loads(raw)
                    pid, qid = r["pid"], r["qid"]
                    require(all(type(i) is int and i >= 0 for i in (pid, qid)), "question ID")
                    job = (r["mode"], r["seed"])
                    require(type(job[1]) is int and job in jobs, "unlisted fit")
                    key = (pid, qid)
                    require(key not in seen[job], "duplicate question in fit")
                    seen[job].add(key)
                    label, scores, neighbors = rescore(r)
                    require(labels.setdefault(key, label) == label, "labels changed across fits")
                    require(sizes.setdefault(pid, r["n"]) == r["n"], "paper length changed")
                    if job[0] == "mix":
                        for anchor, links in neighbors.items():
                            require(mixes.setdefault((pid, anchor), links) == links,
                                    "static mix changed across questions or seeds")
                    records.append(dict(mode=job[0], seed=job[1], pid=pid, qid=qid,
                                        singleton=r["singleton"], **scores))
                    predictions[job].append(r)
                except (TypeError, KeyError, ValueError) as exc:
                    raise ValueError(f"records.jsonl line {line}: {exc}") from exc
        check_artifacts(z, jobs, predictions)
    require(labels and set(seen) == jobs and all(keys == labels.keys() for keys in seen.values()),
            "unpaired or empty question sets")
    if not smoke:
        eligible = [k for k, value in labels.items() if value[2]]
        counts = (len(labels), len(sizes), len(eligible), len({pid for pid, _ in eligible}),
                  sum(labels[k][3] for k in eligible))
        require(counts == (888, 276, 217, 155, 102), "unexpected QASPER population")
    # Use the same deterministic bootstrap on independently reconstructed metrics.
    rebuilt = summarize(records)
    compare(summary, rebuilt, "summary")
    if not smoke:
        def gap(seed, metric):
            values = {mode: fmean(r[metric] for r in records if r["mode"] == mode
                                      and r["seed"] == seed and r[metric] is not None)
                      for mode in ("tan", "self")}
            return 100*(values["tan"]-values["self"])
        gains = [gap(s, "complete") for s in SEEDS[:3]]
        passed = (fmean(gains) >= 2 and sum(x > 0 for x in gains) >= 2
                  and fmean(gap(s, "f1") for s in SEEDS[:3]) >= -0.5-1e-10)
        require(passed is rebuilt["pilot"]["proceed"], "screening decision")
    return rebuilt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--smoke", action="store_true", help="Allow incomplete fit grids and subsets")
    args = parser.parse_args()
    try:
        result = verify(args.path, smoke=args.smoke)
    except (OSError, BadZipFile, TypeError, KeyError, ValueError) as e:
        raise SystemExit(f"FAIL: {e}") from e
    print("PASS", result["counts"], result["pilot"])
