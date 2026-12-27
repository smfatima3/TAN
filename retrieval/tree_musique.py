"""Apply the HotpotQA supervised lexical tree recipe to MuSiQue-Ans.

From the supplement root:
    python retrieval/tree_musique.py --raw ../raw
    python retrieval/tree_musique.py --replay

The fit requires scikit-learn, NumPy and the two pinned local JSONL files.
Replay is read-only and needs only NumPy and the local scoring modules.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

if __name__ in ("__main__", "__mp_main__"):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np

import h3_musique as mu
import tree_control as tree
from tree_control import ROOT, SEEDS, REPEATS, RNG_SEED, digest, hashed, write, require
from analyze_h3 import intervals
from analyze_h6 import reconstruct, ranks_and_finish


OUT = ROOT/"tree_musique"


def feature_row(item):
    return tree.features(*item)


def build(raw, split, info, pool):
    suffix, count = mu.SPLITS[split]
    path = raw/f"musique_ans_v1.0_{suffix}.jsonl"
    require(digest(path) == mu.FILES[path.name], split+" raw checksum")
    ordered = hashlib.sha256()
    lengths, annotations, gold, clusters = [], [], [], []

    def questions():
        with path.open("rb") as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                q = row["question"]
                salt = hashed("TAN-h3-1\0"+q)
                candidates = sorted(row["paragraphs"], key=lambda p:
                    hashlib.sha256(salt+(p["title"]+"\0"+p["paragraph_text"]).encode()).digest())
                titles = [p["title"] for p in candidates]
                bodies = [p["paragraph_text"] for p in candidates]
                pair = [q, [(t+"\n"+b).strip() for t, b in zip(titles, bodies)]]
                ordered.update(json.dumps(pair, ensure_ascii=False, separators=(",", ":")).encode()+b"\n")
                flags = [p["is_supporting"] for p in candidates]
                ids = [j for j, flag in enumerate(flags) if flag]
                steps = row["question_decomposition"]
                cluster = hashed(str(steps[0]["id"])).hex()[:24]
                annotations.append(dict(pid=i, n=len(flags), gold=ids, groups=[ids],
                                        singleton=len(ids) == 1, cluster=cluster, hops=len(steps),
                                        qid=str(row["id"]), order=[int(p["idx"]) for p in candidates]))
                lengths.append(len(flags))
                gold.extend(flags)
                clusters.append(cluster)
                # No annotation or ID reaches either feature worker.
                yield q, titles, bodies

    rows = []
    for i, x in enumerate(pool.imap(feature_row, questions(), chunksize=32), 1):
        rows.append(x)
        if i % 2000 == 0 or i == count:
            print(split, i, flush=True)
    require(len(rows) == count == info["questions"] and ordered.hexdigest() == info["input_sha256"]
            and hashed(json.dumps(annotations, allow_nan=False)).hex() == info["labels_sha256"],
            split+" ordered question, pool or label mismatch")
    x = np.concatenate(rows)
    require(x.shape == (info["candidates"], len(tree.FEATURES)) and np.isfinite(x).all(),
            split+" feature dimensions")
    return x, np.array(gold, bool), np.array(lengths), np.array(clusters)


def complete_count(scores, y, n):
    start = n.cumsum()-n
    needed = np.add.reduceat(y, start)
    complete = 0
    for width in np.unique(n):
        idx = np.flatnonzero(n == width)
        flat = start[idx, None]+np.random.default_rng(42).permutation(width)
        order = np.argsort(-scores[flat], axis=1, kind="stable")[:, :4]
        found = np.take_along_axis(y[flat], order, axis=1).sum(1)
        complete += int((found == needed[idx]).sum())
    return complete


def fit(raw, info, data):
    import multiprocessing as mp
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier as Tree
    from threadpoolctl import threadpool_limits
    with mp.get_context("spawn").Pool(2) as pool:
        x, y, n, clusters = build(raw, "train", info["train"], pool)
    hold = np.array([int.from_bytes(hashed(tree.SPLIT_SALT+k)[:8], "big") % 10 == 0
                     for k in clusters])
    require(not (set(clusters[hold]) & set(clusters[~hold])) and hold.any() and (~hold).any(),
            "invalid inner split")
    mask = np.repeat(hold, n)
    grid = []
    with threadpool_limits(limits=2):
        for leaves in tree.LEAVES:
            model = Tree(**tree.OPTIONS, max_leaf_nodes=leaves, max_iter=max(tree.ROUNDS))
            model.fit(x[~mask], y[~mask])
            for epoch, pred in enumerate(model.staged_predict_proba(x[mask]), 1):
                if epoch in tree.ROUNDS:
                    count = complete_count(pred[:, 1], y[mask], n[hold])
                    grid.append(dict(max_leaf_nodes=leaves, max_iter=epoch, completed=count,
                                     complete4=100.*count/int(hold.sum())))
                    print(grid[-1], flush=True)
        best = max(grid, key=lambda g: g["completed"])
        model = Tree(**tree.OPTIONS, max_leaf_nodes=best["max_leaf_nodes"], max_iter=best["max_iter"])
        model.fit(x, y)
    with mp.get_context("spawn").Pool(2) as pool:
        test_x, test_y, test_n, test_groups = build(raw, "validation", info["validation"], pool)
    require(np.array_equal(test_y, data["gold"]) and np.array_equal(test_n, data["lengths"])
            and np.array_equal(np.unique(test_groups, return_inverse=True)[1], data["cluster"]),
            "H7 validation pool, gold or cluster mismatch")
    with threadpool_limits(limits=2):
        scores = model.predict_proba(test_x)[:, 1]
    np.savez_compressed(OUT/"scores.npz", scores=scores)
    return dict(model="sklearn.ensemble.HistGradientBoostingClassifier", options=tree.OPTIONS,
                description="Supervised lexical passage classifier with the same 27 features as the "
                            "HotpotQA comparator. No pretrained cross-encoder or learned embeddings.",
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              sklearn=sklearn.__version__),
                features=tree.FEATURES, fit_questions=int((~hold).sum()), holdout_questions=int(hold.sum()),
                fit_clusters=len(set(clusters[~hold])), holdout_clusters=len(set(clusters[hold])),
                holdout_rule="First eight bytes of SHA256(salt + H7 first-component cluster key), "
                             "big endian, modulo ten equals zero. No decomposition features.",
                split_salt=tree.SPLIT_SALT, grid=grid, selected=best,
                criterion="Maximum inner Complete@4, ties by fewer leaves then fewer iterations.",
                tuning="Two staged training curves, then refit on all training questions.",
                refit_questions=len(n), validation_questions=len(test_n),
                raw_sha256=mu.FILES, scores_sha256=digest(OUT/"scores.npz"),
                ordered_inputs_sha256={s: info[s]["input_sha256"] for s in mu.SPLITS},
                ordered_labels_sha256={s: info[s]["labels_sha256"] for s in mu.SPLITS},
                source_sha256={k: digest(Path(__file__).with_name(k))
                               for k in ("tree_musique.py", "tree_control.py", "h3_musique.py", "h5_links.py")})


def compare(data, scores, meta):
    scorer, supports = reconstruct(data, 4)
    require(np.array_equal(scorer.g, supports) and set(supports) == {2, 3, 4}
            and scores.shape == (int(scorer.n.sum()),) and np.isfinite(scores).all()
            and (scores >= 0.).all() and (scores <= 1.).all(), "invalid score grid")

    def complete(row):
        return 100.*(ranks_and_finish(scorer, row)[1] <= 4)

    fixed = complete(scores)
    tan = np.stack([complete(row) for row in data["learned1"]])
    delta = tan-fixed

    def subset(use):
        d = delta[:, use]
        groups = data["cluster"][use]
        ci = intervals(d[:, :, None], groups)[:, 0]
        return dict(questions=int(use.sum()), clusters=len(np.unique(groups)),
                    tree=float(fixed[use].mean()), tan=float(tan[:, use].mean()),
                    difference=float(d.mean()), paired_95=ci.tolist(),
                    tan_minus_tree_by_seed=d.mean(1).tolist())

    return dict(seeds=list(SEEDS), draws=REPEATS, rng=RNG_SEED,
                scores_sha256=meta["scores_sha256"],
                method="TAN-1 minus tree, Complete@4 percentage points. Paired 95% percentile "
                       "intervals resample first-component clusters and TAN seeds independently. "
                       "The same fixed tree prediction is used for every seed.",
                caveat="Exploratory development comparison. Intervals condition on the tree fit "
                       "and tuning decision. No multiplicity or model selection adjustment.",
                complete4=subset(np.ones(len(supports), dtype=bool)),
                by_support={str(k): subset(supports == k) for k in (2, 3, 4)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw", type=Path, help="folder containing the two pinned MuSiQue JSONL files")
    mode.add_argument("--replay", action="store_true", help="verify the saved report using only NumPy")
    args = parser.parse_args()
    provenance = json.loads((ROOT/"provenance.json").read_bytes())["datasets"]["musique"]
    file = ROOT/"musique.npz"
    require(digest(file) == provenance["anonymous_sha256"], "H7 scores checksum")
    with np.load(file, allow_pickle=False) as data:
        if args.raw:
            OUT.mkdir(exist_ok=True)
            meta = fit(args.raw, provenance["info"], data)
            meta["reference_sha256"] = provenance["anonymous_sha256"]
            write(OUT/"metadata.json", meta)
        meta = json.loads((OUT/"metadata.json").read_bytes())
        require(meta["reference_sha256"] == provenance["anonymous_sha256"] and
                digest(OUT/"scores.npz") == meta["scores_sha256"], "score digest mismatch")
        with np.load(OUT/"scores.npz", allow_pickle=False) as pred:
            result = compare(data, pred["scores"], meta)
        if args.replay:
            require(tree.agrees(result, json.loads((OUT/"summary.json").read_bytes())), "summary mismatch")
            print("Verified stored MuSiQue summary and exploratory support-count breakdown.")
        else:
            write(OUT/"summary.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
