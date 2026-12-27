"""A supervised lexical tree comparator on the identical HotpotQA pools.

From the supplement root:
    python retrieval/tree_control.py --raw ../raw
    python retrieval/tree_control.py --replay

Fitting needs the three pinned HotpotQA distractor parquet shards, PyArrow,
NumPy and scikit-learn. Replay only uses NumPy and the supplied local scoring
code. Neither command makes network requests. No raw text, question IDs,
model pickle or answers are saved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np

from analyze_h3 import intervals, REPEATS, RNG_SEED, SEEDS
from analyze_h6 import reconstruct, ranks_and_finish


ROOT = Path("h7diag")
OUT = ROOT/"tree"
LEAVES, ROUNDS = (15, 31), (80, 160)
SPLIT_SALT = "tree-control-inner-1\0"
OPTIONS = dict(loss="log_loss", learning_rate=.1, min_samples_leaf=20,
               l2_regularization=1., early_stopping=False, random_state=42, max_bins=255)
BASE = ["tfidf", "bm25", "overlap", "log_length", "relative_tfidf", "relative_bm25",
        "title_overlap", "title_tfidf", "title_in_question", "title_coverage",
        "query_content_coverage", "relative_coverage", "query_title_coverage"]
LINK = ["mentions_other_title", "other_mentions_title", "covers_other_title",
        "other_covers_title", "body_cosine", "nonquery_bridge", "other_adds_query"]
FEATURES = BASE + [prefix+k for prefix in ("max_", "max_anchor_") for k in LINK]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False)+"\n").encode())


def canonical(q):
    return " ".join(q.casefold().split())


def hashed(s):
    return hashlib.sha256(s.encode()).digest()


def features(q, titles, bodies):
    """One row per passage. All statistics are local to this question's pool."""
    import h3_musique as base
    import h5_links as pair
    x = base.features(bodies, titles, q)[0][:, [0, 1, 2, 3, 6, 7, 8, 9]]
    words = pair._words(q)
    phrase = " "+" ".join(words)+" "
    query = set(words)-pair._STOP
    extra = []
    for t, b in zip(titles, bodies):
        title = pair._words(pair._QUALIFIER.sub("", t))
        content = set(title)-pair._STOP
        hit = len(query & content)
        covered = len(query & (content | set(pair._words(b))))/max(1, len(query))
        extra.append([float(bool(content) and (" "+" ".join(title)+" ") in phrase),
                      hit/max(1, len(content)), covered, covered, hit/max(1, len(query))])
    extra = np.array(extra, dtype=np.float32)
    extra[:, 3] /= max(.001, extra[:, 2].max())
    # e[i,j] measures the link from candidate i to a different pool member j.
    # The fixed anchor score gives higher weight to query-relevant neighbors.
    e = pair.links(q, titles, bodies)[:, :, :7]
    anchor = (x[:, 4]+x[:, 5]+extra[:, 3]+extra[:, 0])/4.
    return np.column_stack((x, extra, e.max(1), (e*anchor[None, :, None]).max(1)))


def stream(raw, names, split, selected=None):
    import pyarrow.parquet as pq
    columns = ["id", "question", "context.title", "supporting_facts.title"]
    if selected is not None:
        columns.append("context.sentences")
    for name in sorted(names):
        if name.startswith(split+"-"):
            reader = pq.ParquetFile(raw/name)
            for batch in reader.iter_batches(batch_size=512, columns=columns, use_threads=False):
                if selected is not None:
                    idx = [i for i, k in enumerate(batch.column("id").to_pylist()) if k in selected]
                    if not idx:
                        continue
                    batch = batch.take(idx)
                yield from batch.to_pylist()


def pools(raw, info):
    """Mirror H6 sampling and reject any changed ordered input or annotation."""
    blocked, selected = set(), {}
    for name, target in info["files"].items():
        require(digest(raw/name) == target, "raw digest mismatch for "+name)
    for split in ("validation", "train"):
        eligible = []
        for r in stream(raw, info["files"], split):
            titles = r["context"]["title"]
            gold = set(r["supporting_facts"]["title"])
            key = canonical(r["question"])
            if split == "train" and (len(titles) < 4 or key in blocked):
                continue
            if split == "validation":
                blocked.add(key)
            require(key and len(gold) == 2 and all(t.strip() and titles.count(t) == 1 for t in gold),
                    "unaligned HotpotQA labels")
            eligible.append(r["id"])
        if split == "train":
            eligible = sorted(eligible, key=lambda k: hashed(info["sampling_salt"]+k))[:20000]
        selected[split] = set(eligible)
        require(len(selected[split]) == info[split]["questions"], "sample size")
    return selected


def build(raw, info, selected, split):
    rows, labels, lengths, targets, holdout = [], [], [], [], []
    ordered = hashlib.sha256()
    for i, item in enumerate(stream(raw, info["files"], split, selected)):
        q = item["question"]
        titles = item["context"]["title"]
        bodies = [" ".join(s.strip() for s in seq).strip() for seq in item["context"]["sentences"]]
        salt = hashed("TAN-h3-1\0"+q)
        order = sorted(range(len(titles)), key=lambda j:
                       hashlib.sha256(salt+(titles[j]+"\0"+bodies[j]).encode()).digest())
        titles = [titles[j] for j in order]
        bodies = [bodies[j] for j in order]
        texts = [(t+"\n"+b).strip() for t, b in zip(titles, bodies)]
        ordered.update(json.dumps([q, texts], ensure_ascii=False, separators=(",", ":")).encode()+b"\n")
        gold = set(item["supporting_facts"]["title"])
        indices = [j for j, title in enumerate(titles) if title in gold]
        canonical_q = canonical(q)
        labels.append(dict(pid=i, n=len(order), gold=indices, groups=[indices], singleton=False,
                           cluster=hashed(canonical_q).hex()[:24], hops=2, qid=item["id"], order=order))
        holdout.append(int.from_bytes(hashed(SPLIT_SALT+canonical_q)[:8], "big") % 10 == 0)
        lengths.append(len(order))
        targets.extend(t in gold for t in titles)
        rows.append(features(q, titles, bodies))
        if (i+1) % 2500 == 0:
            print(split, i+1, flush=True)
    expected = info[split]
    require(ordered.hexdigest() == expected["input_sha256"] and
            hashed(json.dumps(labels, allow_nan=False)).hex() == expected["labels_sha256"],
            split+" ordered inputs or label digest mismatch")
    x = np.concatenate(rows)
    require(x.shape == (expected["candidates"], len(FEATURES)) and np.isfinite(x).all(),
            split+" feature dimensions")
    return x, np.array(targets), np.array(lengths), np.array(holdout)


def inner_complete(scores, y, n):
    """Apply the official seeded tie rule at K=4 on the inner holdout only."""
    start = n.cumsum()-n
    hit = np.zeros(len(n), dtype=bool)
    for width in np.unique(n):
        idx = np.flatnonzero(n == width)
        flat = start[idx, None]+np.random.default_rng(42).permutation(width)
        order = np.argsort(-scores[flat], axis=1, kind="stable")[:, :4]
        hit[idx] = np.take_along_axis(y[flat], order, axis=1).sum(1) == 2
    return int(hit.sum())


def fit(raw, info, data):
    import pyarrow as pa
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier as Tree
    from threadpoolctl import threadpool_limits
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    selected = pools(raw, info)
    x, y, n, hold = build(raw, info, selected["train"], "train")
    mask = np.repeat(hold, n)
    grid = []
    with threadpool_limits(limits=1):
        for leaves in LEAVES:
            model = Tree(**OPTIONS, max_leaf_nodes=leaves, max_iter=max(ROUNDS))
            model.fit(x[~mask], y[~mask])
            for epoch, pred in enumerate(model.staged_predict_proba(x[mask]), 1):
                if epoch in ROUNDS:
                    count = inner_complete(pred[:, 1], y[mask], n[hold])
                    grid.append(dict(max_leaf_nodes=leaves, max_iter=epoch, completed=count,
                                     complete4=100.*count/int(hold.sum())))
                    print(grid[-1], flush=True)
        best = max(grid, key=lambda g: g["completed"])
        model = Tree(**OPTIONS, max_leaf_nodes=best["max_leaf_nodes"], max_iter=best["max_iter"])
        model.fit(x, y)
        test_x, test_y, test_n, _ = build(raw, info, selected["validation"], "validation")
        require(np.array_equal(test_n, data["lengths"]) and np.array_equal(test_y, data["gold"]),
                "validation grid mismatch")
        scores = model.predict_proba(test_x)[:, 1]
    output = OUT/"scores.npz"
    np.savez_compressed(output, scores=scores)
    return dict(model="sklearn.ensemble.HistGradientBoostingClassifier", options=OPTIONS,
                description="Supervised lexical passage classification with pooled pair features. "
                            "One deterministic refit. No pretrained cross-encoder or learned embeddings.",
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              pyarrow=pa.__version__, sklearn=sklearn.__version__),
                features=FEATURES, fit_questions=int((~hold).sum()), holdout_questions=int(hold.sum()),
                holdout_rule="First eight bytes of SHA256(salt + normalized question), big endian, "
                             "modulo ten equals zero. Keep duplicate questions together.",
                split_salt=SPLIT_SALT, grid=grid, selected=best,
                criterion="Maximum inner Complete@4, ties by fewer leaves then fewer iterations.",
                tuning="Two staged training curves, then refit on all selected training questions.",
                refit_questions=len(n), validation_questions=len(test_n),
                raw_sha256=info["files"], scores_sha256=digest(output),
                ordered_inputs_sha256={s: info[s]["input_sha256"] for s in selected},
                ordered_labels_sha256={s: info[s]["labels_sha256"] for s in selected},
                source_sha256={k: digest(Path(__file__).with_name(k))
                               for k in ("tree_control.py", "h3_musique.py", "h5_links.py")})


def compare(data, score, meta):
    scorer, support = reconstruct(data, 4)
    require((support == 2).all() and len(np.unique(data["cluster"])) == len(support)
            and score.shape == (int(scorer.n.sum()),) and np.isfinite(score).all()
            and (score >= 0.).all() and (score <= 1.).all(), "invalid score grid")
    def metric(row):
        return 100.*(ranks_and_finish(scorer, row)[1][:, None] <= [2, 4])
    fixed = metric(score)
    tan = np.stack([metric(row) for row in data["learned1"]])
    delta = tan-fixed
    result = dict(seeds=list(SEEDS), draws=REPEATS, rng=RNG_SEED, validation=len(support),
                  scores_sha256=meta["scores_sha256"],
                  method="TAN-1 minus tree, percentage points. Paired 95% percentile intervals "
                         "resample normalized question clusters and TAN seeds independently. "
                         "The same fixed tree prediction is used for every seed.",
                  caveat="Exploratory development comparison. Intervals condition on the tree fit "
                         "and tuning decision. No multiplicity or model selection adjustment.")
    def subset(use):
        ci = intervals(delta[:, use], data["cluster"][use])
        estimates = {"questions": int(use.sum())}
        for j, k in enumerate((2, 4)):
            d = delta[:, use, j]
            estimates[f"complete{k}"] = dict(tree=float(fixed[use, j].mean()),
                                             tan=float(tan[:, use, j].mean()),
                                             difference=float(d.mean()), paired_95=ci[:, j].tolist(),
                                             tan_minus_tree_by_seed=d.mean(1).tolist())
        return estimates
    result.update(subset(np.ones(len(support), dtype=bool)))
    # Only the reporting step sees the question-type annotations.
    labels = data["question_type"]
    require(set(labels) == {"bridge", "comparison"}, "question types")
    result["by_type"] = {t: subset(labels == t) for t in ("bridge", "comparison")}
    return result


def agrees(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(agrees(a[k], b[k]) for k in a)
    if isinstance(a, (list, float)):
        return np.shape(a) == np.shape(b) and np.allclose(a, b, atol=1e-10, rtol=0.)
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw", type=Path, help="local directory with three pinned parquet files")
    mode.add_argument("--replay", action="store_true", help="check stored summary with NumPy, read only")
    mode.add_argument("--summarize", action="store_true", help="regenerate summary from saved scores")
    args = parser.parse_args()
    provenance = json.loads((ROOT/"provenance.json").read_bytes())["datasets"]["hotpot"]
    file = ROOT/"hotpot.npz"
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
            require(agrees(result, json.loads((OUT/"summary.json").read_bytes())), "summary mismatch")
            print("Verified stored summary, including the exploratory question-type breakdown.")
        else:
            write(OUT/"summary.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
