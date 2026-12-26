"""Post-hoc, training-free H5 analyses and anonymous paired outcome exports.

From the repository root, run
  python retrieval/h6_diagnostics.py --runs RUN_DIR --out OUT_DIR [--historical]
  python retrieval/h6_diagnostics.py --replay OUT_DIR [--out CHECK_DIR]

RUN_DIR contains the two H5 ZIPs. --historical additionally requires the H3
and H4 archives used by analyze_h5.py. Replay uses only the anonymous NPZs
and NumPy. No question text, original IDs, embeddings or model states are exported.
Metric arrays are [seed, question, field] in percentage points. A deterministic
method has one row. Anonymous question indices are aligned across arms. A zero
finish rank denotes ineligibility, with NaN in completeness metric columns.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from analyze_h3 import Scorer, SEEDS, FIELDS, REPEATS, RNG_SEED, intervals
from analyze_h4 import BUDGET, POOLS, _require
import analyze_h4 as h4
import analyze_h5 as h5
import analyze_repeats as repeats

SHUFFLES = 128
PERM_SEED = 20261224
LEARNED = ("learned1", "learned3")


def ranks_and_finish(scorer, scores):
    """1-based ranks with the exact H5 tie rule. Zero means no eligible set."""
    starts = scorer.n.cumsum() - scorer.n
    ranks = np.empty(len(scores), np.int32)
    for _, _, ids in scorer.buckets:
        order = np.argsort(-scores[ids], axis=1, kind="stable")
        ranks[np.take_along_axis(ids, order, axis=1)] = np.arange(1, ids.shape[1]+1)
    finish = np.where(scorer.eligible, scorer.n + 1, 0)
    last = ranks[starts[scorer.owners, None] + scorer.refs].max(axis=1)
    np.minimum.at(finish, scorer.owners, last)
    return ranks, finish


def permute_within(scorer, mass, rng):
    """Uniform random permutations, independently for every query."""
    out = np.empty_like(mass)
    for _, _, ids in scorer.buckets:
        out[ids] = mass[rng.permuted(ids, axis=1)]
    return out


class Walk:
    """NumPy sparse forward pass, allowing source masses to change alone."""

    def __init__(self, base, edges, weights, n):
        starts = n.cumsum() - n
        self.start = starts
        self.sizes = np.repeat(n, n)
        self.base = base.astype(np.float64)
        m = len(base)
        _require(m == n.sum() and edges.shape == weights.shape and len(edges) == m,
                 "graph size")
        _require(((edges >= -1) & (edges < self.sizes[:, None])).all(), "edge range")
        live = edges >= 0
        _require((weights[live] > 0).all() and (weights[~live] == 0).all()
                 and np.allclose(weights.sum(1), live.any(1), atol=1e-6, rtol=0),
                 "invalid transition")
        self.src = np.nonzero(live)[0].astype(np.int64)
        self.dst = edges[live] + np.repeat(starts, n)[self.src]
        self.p = weights[live].astype(np.float64)
        self.isolated = ~live.any(1)
        mass = np.exp(self.base - np.repeat(np.maximum.reduceat(self.base, starts), n))
        self.mass = mass / np.repeat(np.add.reduceat(mass, starts), n)
        # Map each arc i->j to its reverse j->i or a zero sentinel at index E.
        key = self.src * m + self.dst
        order = np.argsort(key)
        sorted_key = np.r_[key[order], m*m]
        _require((np.diff(sorted_key) > 0).all() and (self.src != self.dst).all(),
                 "duplicate or self edge")
        rev = self.dst * m + self.src
        idx = np.searchsorted(sorted_key, rev)
        self.reverse = np.where(sorted_key[idx] == rev, np.r_[order, len(order)][idx], len(order))
        available = self._sum(self.src, self.p)[self.dst] - np.r_[self.p, 0.][self.reverse]
        self.dead = available <= 1.e-7
        self.divisor = np.where(self.dead, np.inf, available)

    def _sum(self, nodes, values):
        return np.bincount(nodes, weights=values, minlength=len(self.base))

    def forward(self, mass, depth):
        _require(depth in (1, 3), "invalid depth")
        flow = mass[self.src] * self.p
        stopped = mass * self.isolated
        received = self._sum(self.dst, flow) + stopped
        if depth == 3:
            received *= .5
            for coefficient in (.3, .2):
                stopped += self._sum(self.dst, flow * self.dead)
                x = flow / self.divisor
                # Exclude the immediate return from each outgoing arc's inflow.
                flow = self.p * (self._sum(self.dst, x)[self.src] - np.r_[x, 0.][self.reverse])
                received += coefficient * (self._sum(self.dst, flow) + stopped)
        _require(np.allclose(np.add.reduceat(received, self.start), 1, atol=2e-6, rtol=0),
                 "mass conservation")
        return self.base + np.log1p(self.sizes * received)


def source_diagnostic(scorer, record, depth, seed):
    """Reweight the sources only. The learned edges still encode base logits."""
    walk = Walk(record["base"], record["edges"], record["weights"], scorer.n)
    err = float(np.max(np.abs(walk.forward(walk.mass, depth)-record["scores"])))
    _require(err < 5e-5, "recorded scores do not match replay")
    rng = np.random.default_rng([PERM_SEED, seed])

    def hit(mass):
        return scorer(walk.forward(mass, depth))[:, 0]

    flat = hit(1. / walk.sizes)
    shuffled = np.zeros(len(scorer.n))
    for _ in range(SHUFFLES):
        shuffled += hit(permute_within(scorer, walk.mass, rng))
    return flat, shuffled / SHUFFLES, err


def examples(scorer, record):
    """First MuSiQue win and loss against both base and same-fit equal routing."""
    _require(np.array_equal(scorer.owners, np.arange(len(scorer.n))), "one reference per row")
    walk = Walk(record["base"], record["edges"], record["weights"], scorer.n)
    tags = ("base", "equal1", "learned1")
    ranks, ends = map(np.stack, zip(*(ranks_and_finish(scorer, record[k]) for k in tags)))
    hits = ends <= scorer.k
    output = {}
    for kind, want in (("win", True), ("loss", False)):
        selected = (hits[0] != want) & (hits[1] != want) & (hits[2] == want)
        for row in np.flatnonzero(selected):
            start, n = walk.start[row], scorer.n[row]
            sl = slice(start, start+n)
            r = ranks[:, sl]
            gold = scorer.gold[row, :n]
            src = int(r[0].argmin())
            if not gold[src]:
                continue
            dest = record["edges"][start+src]
            prob = record["weights"][start+src]
            live = dest >= 0
            promoted = (r[0] > scorer.k) & (r[1] > scorer.k) & (r[2] <= scorer.k) & (gold == want)
            candidates = np.flatnonzero(live & promoted[dest] & (prob > 1/live.sum()))
            if not len(candidates):
                continue
            j = int(dest[candidates[prob[candidates].argmax()]])
            inc = (record["edges"][sl] == j) * record["weights"][sl]
            if np.argmax(inc.sum(1)*walk.mass[sl]) != src:
                continue
            # IDs are local to this one question. All indices are zero based.
            nodes = []
            for i in np.argsort(r[0]):
                nodes.append(dict(id=int(i), gold=bool(gold[i]), mass=float(walk.mass[start+i]),
                                  ranks=r[:, i].tolist(), scores=[float(record[t][start+i]) for t in tags]))
            output[kind] = dict(row=int(row), seed=SEEDS[0], score_order=list(tags),
                                source=src, promoted=j, destinations=dest[live].tolist(),
                                transition=prob[live].tolist(), nodes=nodes)
            break
    _require(set(output) == {"win", "loss"}, "no qualifying win and loss to illustrate")
    return output


def historical(runs, reference, ds):
    """Check the complete H3/H4 archive digests in main before reading scores."""
    primary, extra = reference["manifest"], reference["supplement"]
    _, scorer, values = h4._reference(runs/f"TAN-h3-{ds}.zip", ds, primary)
    with ZipFile(runs/"TAN-h4-complete.zip") as first, ZipFile(runs/"TAN-h4-repeats.zip") as more:
        for arm in h4.ARMS:
            items = [h4._predictions(first, k, primary["records"][k], scorer)
                     for k in h4._keys(ds, arm)]
            if arm in h4.SINGLE:
                items.extend(repeats._repeat_scores(more, ds, arm, seed, primary, extra, scorer)
                             for seed in SEEDS[1:])
            values[arm] = np.stack([scorer(v) for v in items])
    result = {}
    for arm, scores in values.items():
        seeds = ("fixed",) if arm in h4.FROZEN else SEEDS
        table = reference["results"][ds]["by_seed"][arm]
        expected = [[table[str(seed)][field] for field in FIELDS] for seed in seeds]
        _require(np.allclose(np.nanmean(scores, axis=1), expected, rtol=0, atol=1e-8),
                 f"Reference scores differ for {ds} {arm}")
        result["h3_"+arm if arm in h4.ANCHORS else arm] = scores
    return result


def export(ds, runs, folder, reference=None):
    path = runs/f"TAN-h5-{ds}.zip"
    arrays = {}
    if reference is not None:
        arrays.update({k+"_metrics": v for k, v in historical(runs, reference, ds).items()})
    with ZipFile(path) as z:
        h5._grid(z, ds, POOLS[ds]["labels_sha256"])
        labels = json.loads(z.read("labels.json"))
        scorer = Scorer(labels, BUDGET[ds])
        clusters = np.unique([str(q["cluster"]) for q in labels], return_inverse=True)[1]
        minimum = [min(map(len, q["groups"]), default=0) for q in labels]
        arrays.update(cluster=clusters, min_support=minimum, lengths=scorer.n, seeds=SEEDS,
                      singleton=[bool(q["singleton"]) for q in labels], fields=FIELDS)
        max_error = 0.
        illustration = {}
        for mode in h5.MODES:
            print("Scoring", ds, mode, flush=True)
            for seed in SEEDS:
                stats = h5._predictions(z, mode, seed, scorer)
                for name, scores in stats.items():
                    arrays.setdefault(name+"_metrics", []).append(scores)
                with np.load(BytesIO(z.read(f"artifacts/{mode}-{seed}.npz")), allow_pickle=False) as f:
                    record = dict(f)
                _, finish = ranks_and_finish(scorer, record["scores"])
                arrays.setdefault(mode+"_finish", []).append(finish)
                if mode in LEARNED:
                    flat, shuffled, err = source_diagnostic(scorer, record, int(mode[-1]), seed)
                    arrays.setdefault(mode+"_flat", []).append(flat)
                    arrays.setdefault(mode+"_shuffled", []).append(shuffled)
                    max_error = max(max_error, err)
                if ds == "musique" and mode == "learned1" and seed == SEEDS[0]:
                    illustration = examples(scorer, record)
    anon = folder/f"{ds}.npz"
    np.savez_compressed(anon, **arrays)
    return dict(archive_sha256=h5._digest(path), maximum_score_error=max_error,
                anonymous_sha256=h5._digest(anon), examples=illustration)


def contrasts(values, clusters, pairs):
    delta = np.stack([values[a]-values[b] for a, b in pairs], axis=-1)
    limits = intervals(delta, clusters)
    return dict(questions=len(clusters), means={a:float(v.mean()) for a, v in values.items()},
                differences={a+"-minus-"+b:dict(points=float(delta[..., j].mean()),
                                                 low=float(limits[0, j]), high=float(limits[1, j]))
                             for j, (a, b) in enumerate(pairs)})


def replay(ds, path):
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    _require(tuple(data["seeds"]) == SEEDS and tuple(data["fields"]) == FIELDS, "export schema")
    clusters, minimum = data["cluster"], data["min_support"]
    eligible = minimum > 0
    metrics = {k.removesuffix("_metrics"):v for k, v in data.items() if k.endswith("_metrics")}
    historical_arms = {"h3_"+k for k in h4.ANCHORS} | set(h4.ARMS)
    current = set(h5.MODES) | set(h5.FROZEN)
    _require(set(metrics) in (current, current | historical_arms), "incomplete metric grid")
    for name, array in metrics.items():
        seeds = 1 if name in h4.FROZEN else len(SEEDS)
        _require(array.shape == (seeds, len(clusters), len(FIELDS)), "metric dimensions")
        _require(np.array_equal(np.isfinite(array[..., 0]), np.broadcast_to(eligible, array.shape[:2]))
                 and np.isfinite(array[..., 1:4]).all()
                 and np.array_equal(np.isfinite(array[..., 0]), np.isfinite(array[..., 4])),
                 "inconsistent eligibility")
    pairs = []
    outcomes = {}
    for arm in h5.MODES:
        finish = data[arm+"_finish"]
        _require(finish.shape == (len(SEEDS), len(clusters)) and
                 np.all((finish > 0) == eligible) and
                 np.all((finish >= minimum) & (finish <= data["lengths"])), "invalid finish ranks")
        for k, j in ((BUDGET[ds], 0), (5, 4)):
            expected = np.where(eligible, (finish <= k)*100., np.nan)
            _require(np.array_equal(expected, metrics[arm][:, :, j], equal_nan=True), "finish mismatch")
        if arm in LEARNED:
            outcomes[arm] = metrics[arm][:, eligible, 0]
            for rule in ("flat", "shuffled"):
                key = arm+"_"+rule
                outcomes[key] = data[key][:, eligible]
                _require(outcomes[key].shape == outcomes[arm].shape and
                         np.all((outcomes[key] >= 0) & (outcomes[key] <= 100)), "invalid intervention")
                pairs.append((arm, key))
    result = dict(interventions=contrasts(outcomes, clusters[eligible], pairs), budgets={})
    populations = {"eligible":eligible}
    if ds == "musique":
        populations.update({str(h):minimum == h for h in (2, 3, 4)})
    for name, mask in populations.items():
        sweep = {}
        for budget in range(2, 7):
            use = mask & (minimum <= budget)
            if use.any():
                values = {arm:100.*(data[arm+"_finish"][:, use] <= budget) for arm in h5.MODES}
                sweep[str(budget)] = contrasts(values, clusters[use],
                    [("learned1", "equal1"), ("learned3", "equal3"), ("learned1", "learned3")])
        result["budgets"][name] = sweep
    # Preserve one observation per frozen encoder. Never count these as five trained seeds.
    def summarize(mask):
        selected = {k:v[:, mask] for k, v in metrics.items() if k in h5.ARMS}
        return h5._summary(selected, clusters[mask], data["lengths"][mask], ds == "musique")

    primary = summarize(np.ones(len(clusters), bool))
    if ds == "musique":
        primary["by_hop"] = {k:summarize(mask) for k, mask in populations.items()
                             if k != "eligible" and mask.any()}
    elif np.any(eligible & ~data["singleton"]):
        primary["without_singleton"] = summarize(eligible & ~data["singleton"])
    if historical_arms <= set(metrics):
        names = {k.removeprefix("h3_"):metrics[k] for k in sorted(historical_arms)}
        primary["historical"] = repeats._means(names, clusters, data["lengths"])
    return result, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", type=Path)
    src.add_argument("--replay", type=Path)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.runs and not args.out:
        parser.error("--runs requires --out")
    if args.replay and args.historical:
        parser.error("--historical is only used with --runs")
    folder = args.replay or args.out
    report = dict(exploratory=True, shuffles=SHUFFLES, permutation_seed=PERM_SEED,
                  bootstrap_draws=REPEATS, bootstrap_seed=RNG_SEED, results={}, audit={})
    if args.runs:
        folder.mkdir(exist_ok=True, parents=True)
        ref = None
        if args.historical:
            ref = json.loads(h5.REFERENCE.read_bytes())
            report["reference_sha256"] = h5._check_inputs(args.runs, ref)
        for ds in BUDGET:
            report["audit"][ds] = export(ds, args.runs, folder, ref)
    primary = {}
    for ds in BUDGET:
        report["results"][ds], primary[ds] = replay(ds, folder/f"{ds}.npz")
        print(ds, report["results"][ds]["interventions"])
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        name = "replay" if args.replay else "summary"
        for stem, obj in ((name, report), ("original", primary)):
            (args.out/f"{stem}.json").write_bytes((json.dumps(obj, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
