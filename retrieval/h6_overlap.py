"""HotpotQA passage-reuse sensitivity. Offline, with the H6 raw cache and anonymous scores.

python retrieval/h6_overlap.py --raw runs/h6/raw --scores h6diag --out overlap.json
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import analyze_h6 as report
from analyze_h4 import _require
import h6_hotpot as hp


def ordered(row):
    """Reconstruct the full, untruncated model inputs in the H6 order."""
    q = row["question"]
    titles = row["context"]["title"]
    bodies = [" ".join(s.strip() for s in seq).strip() for seq in row["context"]["sentences"]]
    salt = sha256(("TAN-h3-1\0"+q).encode()).digest()
    order = sorted(range(len(titles)), key=lambda i:
                   sha256(salt+(titles[i]+"\0"+bodies[i]).encode()).digest())
    passages = [(titles[i]+"\n"+bodies[i]).strip() for i in order]
    targets = set(row["supporting_facts"]["title"])
    return passages, [titles[i] in targets for i in order]


def scan(rows, expected, trained, grid=None):
    """Hash each ordered pool and check validation flags before making any subset."""
    digest = sha256()
    unseen = []
    offset = 0
    for i, row in enumerate(rows):
        texts, flags = ordered(row)
        pair = json.dumps([row["question"], texts], ensure_ascii=False, separators=(",", ":"))
        digest.update(pair.encode()+b"\n")
        keys = [sha256(t.encode()).digest() for t in texts]
        if grid is None:
            trained.update(keys)
            continue
        end = offset+len(keys)
        _require(grid["lengths"][i] == len(keys) and sum(flags) == 2 and
                 np.array_equal(grid["gold"][offset:end], flags), "Wrong candidate order or labels")
        offset = end
        unseen.append((not any(k in trained for k, gold in zip(keys, flags) if gold),
                       trained.isdisjoint(keys)))
    _require(digest.hexdigest() == expected, "Unexpected question or passage order")
    if grid is not None:
        _require(offset == len(grid["gold"]), "Incomplete validation grid")
        return np.asarray(unseen).T


def run(raw, scores):
    record = json.loads((scores/"provenance.json").read_bytes())["datasets"]["hotpot"]
    info = record["audit"]["info"]
    _require(info["revision"] == hp.REVISION and info["files"] == hp.FILES and
             all(hp.data.sha(raw/f) == h for f, h in hp.FILES.items()), "Raw inventory mismatch")
    payload = (scores/"hotpot.npz").read_bytes()
    _require(sha256(payload).hexdigest() == record["anonymous_sha256"], "Changed score file")
    data = report.arrays(payload)
    scorer, supports = report.reconstruct(data, 4)
    _require(np.all(supports == 2), "Unexpected support counts")
    dev, blocked, ids, _ = hp.select(hp.stream(raw, "validation"), set())
    train, _, train_ids, _ = hp.select(hp.stream(raw, "train"), blocked, hp.N_TRAIN)
    _require(not (ids & train_ids) and len(dev) == len(scorer.n) == hp.SIZES["validation"],
             "Unexpected split")
    seen = set()
    scan(hp.stream(raw, "train", train), info["train"]["input_sha256"], seen)
    masks = scan(hp.stream(raw, "validation", dev), info["validation"]["input_sha256"], seen, data)
    ranks = {m:np.stack([report.ranks_and_finish(scorer, y)[1] for y in data[m]])
             for m in report.ARMS["hotpot"]}
    result = dict(exploratory=True, training_questions=len(train), validation_questions=len(dev),
                  match="Exact full title and body against any sampled training candidate.",
                  effect="TAN-1 minus each control in percentage points.",
                  paired_bootstrap=dict(draws=report.REPEATS, seed=report.RNG_SEED, confidence=.95,
                      units="Normalized question clusters and fitted seeds, resampled independently."),
                  subsets={})
    for label, mask in zip(("neither_support_seen", "no_candidate_seen"), masks):
        values = {m:100.*(f[:, mask, None] <= [2, 4]) for m, f in ranks.items()}
        means, contrasts = report.compare(values, data["cluster"][mask], ["complete2", "complete4"])
        result["subsets"][label] = dict(questions=int(mask.sum()), means=means, contrasts=contrasts)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "scores", "out"):
        cli.add_argument("--"+arg, type=Path, required=True)
    args = cli.parse_args()
    report.write(args.out, run(args.raw, args.scores))
