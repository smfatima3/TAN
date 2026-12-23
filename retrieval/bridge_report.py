"""Question-weighted QASPER pilot estimates and paired paper/seed intervals.

Each input record is one (mode, seed, pid, qid) prediction, with scores in [0,1].
An absent reference is represented by complete=None, never by a zero score.
All score outputs are points on a 0–100 scale.
"""
import numpy as np

MODES = ("self", "local", "knn", "mix", "tan")
PILOT = (42, 73, 101)
REPEATS = 10_000
RNG_SEED = 7411
FIELDS = ("f1", "recall", "ndcg", "complete", "edge")


def _paired_intervals(delta, papers):
    """Return intervals for [seed, question, metric] paired differences.

    Resample whole papers and fitted seed pairs independently. The same
    resampled seeds are used for every question of a bootstrap replicate.
    Divide by the number of questions in the drawn papers, not by papers.
    """
    _, ids = np.unique(papers, return_inverse=True)
    sizes = np.bincount(ids)
    n, s, m = len(sizes), len(delta), delta.shape[-1]
    totals = np.zeros((n, s, m))
    np.add.at(totals, ids, delta.transpose(1, 0, 2))
    rng = np.random.default_rng(RNG_SEED)
    estimates = np.empty((REPEATS, m))
    batch = min(256, max(1, 1_000_000 // (n*s*m)))
    for start in range(0, REPEATS, batch):
        b = min(batch, REPEATS-start)
        sample = rng.integers(n, size=(b, n))
        seeds = rng.integers(s, size=(b, s))
        weight = np.bincount((sample+n*np.arange(b)[:, None]).ravel(),
                             minlength=b*n).reshape(b, n)
        sums = np.einsum("bp,psm->bsm", weight, totals)
        num = sums[np.arange(b)[:, None], seeds].mean(axis=1)
        estimates[start:start+b] = num / sizes[sample].sum(axis=1, keepdims=True)
    return np.quantile(estimates, (0.025, 0.975), axis=0)


def _pilot(by_seed, counts):
    result = dict(proceed=None, seeds=list(PILOT), criteria=None,
                  status="incomplete or smoke", comparator="self")
    if not all(str(s) in by_seed.get(m, {}) for m in MODES for s in PILOT):
        return result
    # Keep the decision anchored to the original 15 fits even after confirmation.
    if (counts["questions"], counts["papers"], counts["eligible"],
            counts["eligible_papers"]) != (888, 276, 217, 155):
        result["status"] = "outside the planned QASPER validation population"
        return result
    def gains(name):
        return [by_seed["tan"][str(s)][name] - by_seed["self"][str(s)][name]
                for s in PILOT]
    complete = gains("complete")
    change, wins, f1 = float(np.mean(complete)), sum(d > 0 for d in complete), float(np.mean(gains("f1")))
    criteria = dict(complete_gain_at_least_2_points=change >= 2.0-1e-10,
                    wins_at_least_2_of_3=wins >= 2,
                    f1_loss_at_most_half_a_point=f1 >= -0.5-1e-10)
    proceed = all(criteria.values())
    result.update(proceed=proceed, criteria=criteria, complete_points=change,
                  wins=wins, f1_points=f1, status="proceed" if proceed else "stop")
    return result


def summarize(records):
    """Return JSON-safe means, TAN minus each control, and the pilot decision.

    Partially completed experiments get paired contrasts only for shared
    seeds. A missing mode, seed, or target population cannot pass the pilot.
    """
    runs, labels = {}, {}
    for r in records:
        mode, seed = str(r["mode"]), int(r["seed"])
        key = (int(r["pid"]), int(r["qid"]))
        run = runs.setdefault((mode, seed), {})
        if key in run:
            raise ValueError(f"Duplicate record {mode}, {seed}, {key}")
        eligible = r["complete"] is not None
        meta = eligible, bool(r["singleton"])
        if labels.setdefault(key, meta) != meta:
            raise ValueError(f"Inconsistent eligibility for {key}")
        row = [r[k] for k in FIELDS]
        if any(v is None for v in row[:3]) or any(
                v is not None and not 0 <= float(v) <= 1+1e-8 for v in row):
            raise ValueError(f"Invalid score for {key}")
        if eligible and r["complete"] not in (0, 1):
            raise ValueError("Complete retrieval must be binary")
        run[key] = row
    keys = sorted(labels)
    if any(len(run) != len(keys) for run in runs.values()):
        raise ValueError("Runs do not contain identical questions")
    pids = np.array([k[0] for k in keys], dtype=np.int64)
    multi = np.array([labels[k][0] for k in keys], dtype=bool)
    single = np.array([labels[k][1] for k in keys], dtype=bool)
    counts = dict(questions=len(keys), papers=len(set(pids)), fits=len(runs),
                  eligible=int(multi.sum()), eligible_papers=len(set(pids[multi])),
                  no_singleton=int((multi & ~single).sum()),
                  with_singleton=int((multi & single).sum()))
    slices = [
        ("", np.ones(len(keys), dtype=bool), FIELDS[:3]),
        ("", multi, FIELDS[3:]),
        ("_no_singleton", multi & ~single, FIELDS[3:]),
        ("_with_singleton", multi & single, FIELDS[3:]),
    ]
    by_seed, scores = {}, {}
    for (mode, seed), rows in sorted(runs.items()):
        vals = np.asarray([rows[k] for k in keys], dtype=float)*100
        scores[mode, seed] = vals
        means = {}
        for suffix, use, fields in slices:
            for metric in fields:
                arr = vals[use, FIELDS.index(metric)]
                if np.isnan(arr).any() and not np.isnan(arr).all():
                    raise ValueError(f"Partial {metric} coverage in {mode} {seed}")
                means[metric+suffix] = float(arr.mean()) if arr.size and np.isfinite(arr).all() else None
        by_seed.setdefault(mode, {})[str(seed)] = means
    averages = {}
    for mode, group in by_seed.items():
        averages[mode] = {}
        for metric in next(iter(group.values())):
            values = [v[metric] for v in group.values()]
            averages[mode][metric] = None if None in values else float(np.mean(values))
    contrasts = {}
    for other in sorted(by_seed.keys() - {"tan"}):
        seeds = sorted(map(int, by_seed[other].keys() & by_seed.get("tan", {}).keys()))
        if not seeds:
            continue
        diff = np.array([scores["tan", s]-scores[other, s] for s in seeds])
        out = contrasts[other] = {}
        for suffix, use, fields in slices:
            if not use.any():
                continue
            idx = [FIELDS.index(k) for k in fields]
            delta = diff[:, use, :][:, :, idx]
            available = np.isfinite(delta).all(axis=(0, 1))
            if not available.any():
                continue
            delta = delta[:, :, available]
            low, high = _paired_intervals(delta, pids[use])
            for i, metric in enumerate(np.asarray(fields)[available]):
                values = delta[:, :, i].mean(axis=1)
                out[str(metric)+suffix] = dict(
                    points=float(values.mean()), low=float(low[i]), high=float(high[i]),
                    wins=int((values > 1e-10).sum()), seeds=seeds,
                    paired_seed_points=values.tolist(), questions=int(use.sum()),
                    papers=len(set(pids[use])))
    return dict(counts=counts, means=averages, by_seed=by_seed, contrasts=contrasts,
                pilot=_pilot(by_seed, counts), scale="points (0–100)",
                bootstrap=dict(draws=REPEATS, seed=RNG_SEED, confidence=0.95,
                               method="Paired percentile, resample papers and fitted seeds independently",
                               direction="tan minus comparator", exploratory=True))
