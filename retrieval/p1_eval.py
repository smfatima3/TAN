"""Offline Phase 1 paired evaluation using only NumPy.

The standalone evaluator checks the original run hashes. For new local
fits use retrieval/refit_selection.py, which checks the supplied data.

The H10 Source comparator is called temperature in the archived score arrays.
Use the same first passage as Source in every joint prediction. Do not score
answers for a changed input with the archived reader's answer for another pair.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from analyze_h9 import ENCODERS, REPEATS, RNG_SEED, SEEDS, require


REFERENCES = {
    "wiki": "7a892ace836fa7493751b23c4e7bf1d524e8616de73e65079c70b5a51541830f",
    "hotpot": "fe04dc819dc20109111e3b28ba0dba8a67be7967dab08602ad4b8232472a9ba7",
}
PRIMARY = tuple((e+"_joint", b) for e in ENCODERS for b in (e+"_temperature", "trees"))
META = ("lengths", "seeds", "cluster", "clean", "y")
BASELINES = ("trees",) + tuple(e+"_temperature" for e in ENCODERS)


def rank(scores, mask, count):
    require(scores.shape == (count, *mask.shape) and scores.dtype.kind in "fiu"
            and np.isfinite(scores[:, mask]).all(), "Invalid reference scores")
    return np.argsort(-np.where(mask, scores.astype(float), -np.inf),
                      axis=-1, kind="stable")[..., :2]


def validate(ref, pred):
    lengths, y = ref["lengths"], ref["y"]
    n = len(lengths)
    require(lengths.shape == (n,) and n > 0 and lengths.dtype.kind in "iu"
            and ((lengths >= 4) & (lengths <= 10)).all(), "Invalid pool sizes")
    mask = np.arange(10) < lengths[:, None]
    require(y.shape == mask.shape and np.isin(y, (0, 1)).all()
            and not y[~mask].any() and (y.sum(-1) == 2).all(), "Expected two live supports")
    require(np.array_equal(ref["seeds"], SEEDS), "Wrong reference seed order")
    require(ref["cluster"].shape == (n,) and ref["cluster"].dtype.kind in "iu"
            and ref["clean"].shape == (n,) and np.isin(ref["clean"], (0, 1)).all(),
            "Invalid question clusters or clean subset")
    for k in META:
        if k in pred:
            require(np.array_equal(pred[k], ref[k]), "Mismatched prediction metadata " + k)
    pairs = {"trees": rank(ref["trees"][None], mask, 1)}
    for enc in ENCODERS:
        base = enc + "_temperature"
        pairs[base] = rank(ref[base], mask, len(SEEDS))
    for key, p in pred.items():
        if key in META:
            continue
        enc, _, arm = key.partition("_")
        require(enc in ENCODERS and arm and key not in BASELINES, "Invalid method " + key)
        require(p.shape == (len(SEEDS), n, 2) and p.dtype.kind in "iu",
                "Expected five integer rankings per row for " + key)
        require((p >= 0).all() and (p < lengths[None, :, None]).all()
                and (p[..., 0] != p[..., 1]).all(), "Invalid or repeated passage in " + key)
        pairs[key] = p.astype(np.int64, copy=False)
    for enc in ENCODERS:
        key = enc + "_joint"
        require(key in pairs, "Missing primary predictions " + key)
        require(np.array_equal(pairs[key][..., 0], pairs[enc+"_temperature"][..., 0]),
                "Changed Source anchor or misaligned rows in " + key)
    return pairs


def limits(delta, clusters, repeats):
    """Paired H9-style resampling of seed and cluster axes for Complete@2."""
    group = np.unique(clusters, return_inverse=True)[1].reshape(-1)
    sizes = np.bincount(group)
    n, (m, _, k) = len(sizes), delta.shape
    totals = np.zeros((n, m, k))
    np.add.at(totals, group, delta.swapaxes(0, 1))
    totals = totals.reshape(n, -1)
    rng = np.random.default_rng(RNG_SEED)
    draws = np.empty((repeats, k))
    for start in range(0, repeats, 64):
        b = min(64, repeats-start)
        row = np.arange(b)[:, None]
        which = rng.integers(n, size=(b, n))
        seeds = rng.integers(m, size=(b, m))
        counts = np.bincount((which + row*n).ravel(), minlength=b*n).reshape(b, n)
        sample = (counts.astype(float) @ totals).reshape(b, m, k)
        draws[start:start+b] = sample[row, seeds].mean(1) / (counts @ sizes)[:, None]
    tail = .05/(2*8)
    return np.quantile(draws, [tail, .025, .975, 1-tail], axis=0)


def describe(hits):
    """Percentage per metric. Conditional rate pools valid anchors across rows."""
    complete = hits.all(-1)
    first = hits[..., 0]
    denom = int(first.sum())
    return dict(complete2=100.*float(complete.mean()), recall2=100.*float(hits.mean()),
                first_hit=100.*float(first.mean()), second_hit=100.*float(hits[..., 1].mean()),
                second_given_first=100.*int(complete.sum())/denom if denom else None,
                rows=int(first.size), correct_anchors=denom, complete_rows=int(complete.sum()))


def cohort(pairs, ref, use, primary, repeats):
    if not use.any():
        return None
    cluster = ref["cluster"][use]
    y = ref["y"][use].astype(bool)
    n = len(y)
    means, by_seed, success = {}, {}, {}
    for key, p in pairs.items():
        hits = y[np.arange(n)[:, None], p[:, use, :]]
        means[key] = describe(hits)
        if len(p) == len(SEEDS):
            by_seed[key] = {str(seed): describe(row) for seed, row in zip(SEEDS, hits)}
        success[key] = hits.all(-1).astype(float) * 100.
    delta = np.stack([success[a]-success[b] for a, b in PRIMARY], axis=-1)
    bounds = limits(delta, cluster, repeats)
    contrasts = {}
    for i, (a, b) in enumerate(PRIMARY):
        d = delta[..., i]
        paired = d.mean(1)
        low8, low, high, high8 = bounds[:, i].tolist()
        effect = dict(points=float(d.mean()), low=low, high=high,
                      paired_seed_points=paired.tolist(),
                      wins=int((paired > 0).sum()), losses=int((paired < 0).sum()),
                      tied_seeds=int((paired == 0).sum()),
                      better=int((d > 0).sum()), worse=int((d < 0).sum()),
                      tied_rows=int((d == 0).sum()))
        if primary:
            effect["bonferroni_99_375"] = [low8, high8]
        require(abs(effect["points"] - (means[a]["complete2"]-means[b]["complete2"])) < 1e-9,
                "Inconsistent paired delta")
        left, right = pairs[a][:, use], pairs[b][:, use]
        same = (np.sort(left, axis=-1) == np.sort(right, axis=-1)).all(-1)
        require((d[same] == 0).all(), "Unchanged set with different Complete@2")
        contrasts[a+"_minus_"+b] = dict(complete2=effect,
            changed_sets=int((~same).sum()), changed_second=int((left[..., 1] != right[..., 1]).sum()))
    return dict(questions=n, clusters=len(np.unique(cluster)), candidates=int(ref["lengths"][use].sum()),
                means=means, by_seed=by_seed, contrasts=contrasts)


def summarize(ref, pred, repeats=REPEATS):
    require(isinstance(repeats, int) and repeats > 0, "Invalid draw count")
    pairs = validate(ref, pred)
    clean = ref["clean"].astype(bool)
    full = cohort(pairs, ref, np.ones_like(clean), True, repeats)
    subset = full if clean.all() else cohort(pairs, ref, clean, False, repeats)
    return dict(seeds=list(SEEDS), primary=[a+"_minus_"+b for a,b in PRIMARY],
                units="Percent. Contrasts in percentage points. First hit is a correct first passage. "
                      "Second given first is conditional success among all correct anchors pooled "
                      "over the cohort and seeds. No answer quality inference.",
                counts="Rows count question-seed pairs, except the fixed tree has one row per question. "
                       "Wins and losses count paired seed means. Better and worse count paired rows.",
                scope="The H10 temperature comparator is Source. Primary joint predictions preserve "
                      "its first passage. Clean means no exact training candidate match. Clean analyses "
                      "and other methods are descriptive. All evaluation sets have been used previously.",
                bootstrap=dict(draws=repeats, seed=RNG_SEED, confidence=.95,
                    procedure="Paired percentile intervals. Independently resample normalized-question "
                              "clusters and matched TAN seeds. Condition on the fitted Phase 1 scorer "
                              "and the single lexical tree. Repeated seeds do not supply independent "
                              "reranker fits. Different question clusters can share passages.",
                    adjustment="99.375% Bonferroni limits for eight full-cohort Complete@2 comparisons "
                               "across two datasets, two encoders and two references. No correction "
                               "for repeated data reuse or prior model development."),
                clean_identical_to_all=bool(clean.all()), results=dict(all=full, clean=subset))


def load(path, fields=None):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            return {k:z[k] for k in (z.files if fields is None else fields)}, h.hexdigest()


def evaluate(dataset, work, ref):
    base, ha = load(ref/dataset/"scores.npz", META+BASELINES)
    require(ha == REFERENCES[dataset], "H10 reference score checksum mismatch")
    pred, hb = load(work/dataset/"pred.npz")
    result = summarize(base, pred)
    result.update(dataset=dataset, input_sha256=dict(reference=ha, predictions=hb))
    (work/dataset/"eval.json").write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=tuple(REFERENCES), required=True)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--ref", type=Path, default=Path("data/old"))
    args = p.parse_args()
    report = evaluate(args.dataset, args.work, args.ref)
    for label, r in report["results"].items():
        if r is None or (label == "clean" and report["clean_identical_to_all"]):
            continue
        print(args.dataset, label, r["questions"], "Complete@2",
              {k:round(v["complete2"], 3) for k,v in r["means"].items()})
        for pair, metrics in r["contrasts"].items():
            d = metrics["complete2"]
            print(pair, f"{d['points']:+.3f}", "95%", [round(d[k],3) for k in ("low","high")],
                  "99.375%", [round(v,3) for v in d.get("bonferroni_99_375", [])],
                  "paired wins/losses", d["wins"], d["losses"])
