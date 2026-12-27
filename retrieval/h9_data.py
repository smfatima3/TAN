"""HotpotQA distractors. Keep the H6 fit set and draw an independent question holdout.

Only targets.npz and split.json are intended for export. All source records,
IDs and text stay in the temporary cache or in memory during preparation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import h6_hotpot as hp
import tree_control as tree


N_HOLDOUT = 10_000
SALT = "TAN-h9-holdout-1\0"
FIT_DIGESTS = (
    "b241298eca9045612ab37eedb7c4ed550f7097e39064bc1d22b27faee59b3855",
    "112081e3f74d56ffa03b6a5573abd70794e1a82236b69e36dbafe2631399a6d7",
)
TREE_OPTIONS = dict(tree.OPTIONS, max_leaf_nodes=15, max_iter=160)


def select(cache):
    """Block H6 development and fitting questions before applying the new hash."""
    dev, blocked, dev_ids, dev_excluded = hp.select(hp.stream(cache, "validation"), set())
    by_id = {}

    def records():
        for r in hp.stream(cache, "train"):
            if hp.canonical(r["question"]) not in blocked and not hp.exclusion(r) and len(r["context"]["title"]) >= 4:
                by_id[r["id"]] = hp.canonical(r["question"])
            yield r

    train, _, ids, rejected = hp.select(records(), blocked, hp.N_TRAIN)
    if (len(ids) != hp.SIZES["train"] or dev_ids & ids or dev != dev_ids
            or len(dev) != hp.SIZES["validation"] or dev_excluded):
        raise ValueError("Unexpected HotpotQA split")
    fit_q = {by_id[k] for k in train}
    eligible = [k for k, q in by_id.items() if q not in fit_q]
    holdout = set(sorted(eligible, key=lambda k: tree.hashed(SALT+k))[:N_HOLDOUT])
    held_q = {by_id[k] for k in holdout}
    if (len(holdout) != N_HOLDOUT or train & holdout or held_q & fit_q
            or (fit_q | held_q) & blocked):
        raise ValueError("Insufficient eligible questions or cross-split overlap")
    audit = dict(source=hp.REPO, revision=hp.REVISION, files=hp.FILES,
                 fit_salt=hp.SALT, holdout_salt=SALT, source_counts=hp.SIZES,
                 fit_exclusions=rejected, holdout_eligible=len(eligible),
                 additional_fit_question_duplicates_removed=len(by_id)-len(train)-len(eligible),
                 shared_ids=dict(train_dev=len(train & dev), holdout_dev=len(holdout & dev),
                                 train_holdout=len(train & holdout)),
                 shared_normalized_questions=dict(train_dev=len(fit_q & blocked),
                                                  holdout_dev=len(held_q & blocked),
                                                  train_holdout=len(fit_q & held_q)))
    return train, holdout, dev, audit


def _content(item, order):
    context = item["context"]
    titles = [context["title"][j] for j in order]
    bodies = [" ".join(s.strip() for s in context["sentences"][j]).strip() for j in order]
    return titles, bodies, [(t+"\n"+b).strip() for t, b in zip(titles, bodies)]


def aligned(item, row, index):
    """Check the tree feature order and both gold indices against full inputs."""
    n = len(item["context"]["title"])
    if not 4 <= n <= 10 or sorted(row["order"]) != list(range(n)):
        raise ValueError("Invalid candidate order or pool size")
    titles, bodies, passages = _content(item, row["order"])
    gold = set(item["supporting_facts"]["title"])
    flags = [t in gold for t in titles]
    if (sum(flags) != 2 or not np.array_equal(row["y"], flags)
            or row["groups"] != [np.flatnonzero(flags).tolist()]
            or row["qi"] != index[item["question"]]
            or not np.array_equal(row["pi"], [index[t] for t in passages])):
        raise ValueError("Misaligned question, candidates or supports")
    return titles, bodies, passages


def overlap(rows, seen):
    """Exact full title and body matches with any candidate in a reference split."""
    matches = np.array([[p in seen for p in row["pi"]] + [False]*(10-len(row["pi"]))
                        for row in rows])
    support = np.array([any(p in seen for p, y in zip(row["pi"], row["y"]) if y)
                        for row in rows])
    clean = ~matches.any(axis=1)
    return clean, dict(unseen_pools=int(clean.sum()), unseen_support_pairs=int((~support).sum()),
                       matched_candidate_slots=int(matches.sum()))


def build(cache):
    train, holdout, dev, info = select(cache)
    index, groups = {}, {"train": [], "holdout": []}
    features = {s: [] for s in groups}
    digests = {s: hashlib.sha256() for s in groups}

    def intern(text):
        return index.setdefault(text, len(index))

    for i, item in enumerate(hp.stream(cache, "train", train | holdout), 1):
        split = "train" if item["id"] in train else "holdout"
        row = hp.row_for(item, len(groups[split]), intern)
        titles, bodies, passages = aligned(item, row, index)
        q = item["question"]
        digests[split].update(json.dumps([q, passages], ensure_ascii=False,
                                         separators=(",", ":")).encode()+b"\n")
        groups[split].append(row)
        features[split].append(tree.features(q, titles, bodies))
        if i % 2500 == 0:
            print("Prepared HotpotQA pools", i, flush=True)

    for split, selected in (("train", train), ("holdout", holdout)):
        rows = groups[split]
        if len(rows) != len(selected) or {r["qid"] for r in rows} != selected:
            raise ValueError("Missing or duplicated selected records")
        inputs = digests[split].hexdigest()
        labels = tree.hashed(json.dumps(hp.br.labels(rows), allow_nan=False)).hex()
        if split == "train" and (inputs, labels) != FIT_DIGESTS:
            raise ValueError("Fitting inputs or gold labels differ from H6")
        features[split] = np.concatenate(features[split])
        lengths = np.array([len(r["y"]) for r in rows])
        if (features[split].shape != (lengths.sum(), len(tree.FEATURES))
                or not np.isfinite(features[split]).all()):
            raise ValueError("Invalid lexical tree features")
        info[split] = dict(questions=len(rows), candidates=int(lengths.sum()),
                           trivial_at_four=int((lengths == 4).sum()),
                           input_sha256=inputs, labels_sha256=labels,
                           clusters=len({r["cluster"] for r in rows}))

    fitted = {i for r in groups["train"] for i in r["pi"]}
    development = set()
    for item in hp.stream(cache, "validation", dev):
        _, _, passages = _content(item, range(len(item["context"]["title"])))
        development.update(index[t] for t in passages if t in index)
    rows = groups["holdout"]
    clean, info["holdout_vs_train"] = overlap(rows, fitted)
    _, info["holdout_vs_dev"] = overlap(rows, development)
    info["texts"] = len(index)
    return list(index), groups, features, clean, info


def prepare(root: Path):
    """Fit the frozen tree specification. Only fitting labels enter model.fit."""
    import pyarrow as pa
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    cache = root/"raw"
    hp.obtain(cache)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    with threadpool_limits(limits=1):
        texts, groups, features, clean, info = build(cache)
        y_train = np.concatenate([row["y"] for row in groups["train"]]).astype(bool)
        model = HistGradientBoostingClassifier(**TREE_OPTIONS)
        model.fit(features["train"], y_train)
        logits = model.decision_function(features["holdout"])
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite tree logits")
    rows = groups["holdout"]
    lengths = np.array([len(r["y"]) for r in rows], dtype=np.int64)
    live = np.arange(10) < lengths[:, None]
    y, trees = np.zeros_like(live), np.zeros(live.shape, dtype=np.float64)
    y[live] = np.concatenate([r["y"] for r in rows])
    trees[live] = logits
    _, cluster = np.unique([r["cluster"] for r in rows], return_inverse=True)
    if not np.all(y.sum(axis=1) == 2):
        raise ValueError("Invalid support count after padding")
    target = root/"targets.npz"
    np.savez_compressed(target, lengths=lengths, y=y, cluster=cluster, clean=clean, trees=trees)
    info.update(targets_sha256=tree.digest(target), tree_options=TREE_OPTIONS,
                versions=dict(sklearn=sklearn.__version__, pyarrow=pa.__version__, numpy=np.__version__))
    tree.write(root/"split.json", info)
    return texts, groups
