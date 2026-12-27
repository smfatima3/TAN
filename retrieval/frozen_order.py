"""Post-hoc TAN-1 intervention preserving each row's probability multiset.

From the review root, run python retrieval/frozen_order.py for a read-only
NumPy replay. Pass --write to regenerate order.json from the frozen inputs.
No checkpoint, training, network access or Torch installation is required.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from frozen_pool import ROOT, check, ref, selected, sha


def reassign(edges, live, original, mean):
    """Sort valid destinations by decreasing shared score, then local ID."""
    # Padded slots have no probability and sort after every live slot.
    rank = np.lexsort((edges, np.where(live, -mean, np.inf)), axis=1)
    ordered = np.sort(original, axis=1)[:, ::-1]
    new = np.zeros_like(original)
    np.put_along_axis(new, rank, ordered, axis=1)
    check(np.array_equal(np.sort(new, axis=1), np.sort(original, axis=1))
          and np.array_equal(new > 0, live), "row probability multisets or valid edges changed")

    # Independently check every valid pair, including ties and reversed slots.
    a, b = np.triu_indices(edges.shape[1], 1)
    both = live[:, a] & live[:, b]
    tied = mean[:, a] == mean[:, b]
    check(not np.any(both & (edges[:, a] == edges[:, b])), "duplicate destination")
    first = (mean[:, a] > mean[:, b]) | (tied & (edges[:, a] < edges[:, b]))
    correct = np.where(first, new[:, a] >= new[:, b], new[:, a] <= new[:, b])
    check(correct[both].all(), "reassigned order violates shared score or ID priority")
    stats = dict(live_rows=int(live.any(1).sum()), dead_rows=int((~live.any(1)).sum()),
                 changed_rows=int((original != new).any(1).sum()),
                 neighbor_pairs=int(both.sum()), tied_mean_pairs=int((both & tied).sum()),
                 tied_probability_pairs=int((both & (original[:, a] == original[:, b])).sum()))
    return new, stats


def intervene(n, edges, base, bounded, rule="mean"):
    """Hold graph, base scores and source mass fixed, with optional re-normalization."""
    starts = n.cumsum()-n
    owner = np.repeat(np.arange(len(n)), n)
    live = edges >= 0
    dest = starts[owner, None] + np.maximum(0, edges)
    check(np.all((edges >= -1) & (edges < n[owner, None]))
          and not np.any(live & (dest == np.arange(len(base))[:, None])), "invalid graph")
    flat = dest[live]
    mass = np.exp(base-np.maximum.reduceat(base, starts)[owner])
    mass /= np.add.reduceat(mass, starts)[owner]
    weights = np.exp(np.where(live, bounded, -np.inf))
    weights /= np.maximum(1e-12, weights.sum(1, keepdims=True))
    total = np.bincount(flat, weights=bounded[live], minlength=len(base))
    mean = total / np.maximum(1, np.bincount(flat, minlength=len(base)))
    if rule == "max_logit":
        mean = np.full(len(base), -np.inf)
        np.maximum.at(mean, flat, bounded[live])
    elif rule == "mean_probability":
        total = np.bincount(flat, weights=weights[live], minlength=len(base))
        mean = total / np.maximum(1, np.bincount(flat, minlength=len(base)))
    elif rule in ("weighted_logit", "weighted_softmax"):
        numerator = np.bincount(flat, weights=(mass[:, None]*bounded)[live], minlength=len(base))
        denominator = np.bincount(flat, weights=np.broadcast_to(mass[:, None], live.shape)[live],
                                  minlength=len(base))
        mean = np.divide(numerator, denominator, out=np.zeros_like(total), where=denominator>0)
    else:
        check(rule == "mean", "unknown ordering")
    check(np.isfinite(mean[flat]).all(), "invalid shared scores")
    new, stats = reassign(edges, live, weights, mean[dest])
    if rule == "weighted_softmax":
        # In this separate arm only the shared score matters, not the row multiset.
        new = np.exp(np.where(live, mean[dest], -np.inf))
        new /= np.maximum(1e-12, new.sum(1, keepdims=True))
        check(np.array_equal(new > 0, live), "edge mask changed")
        stats["changed_rows"] = int((weights != new).any(1).sum())
        stats["multiset_preserved_by_design"] = False

    def transfer(w):
        received = np.bincount(flat, weights=(mass[:, None]*w)[live], minlength=len(base))
        received += mass * ~live.any(axis=1)
        check(np.max(np.abs(np.add.reduceat(received, starts)-1)) < 1e-10, "lost mass")
        return base + np.log1p(n[owner]*received)

    return transfer(weights), transfer(new), stats


def analyze(ds, args, audit, rule="mean"):
    path = args.frozen/(ds+".npz")
    reference = args.reference/(ds+".npz")
    check(sha(path) == audit["frozen_sha256"] and sha(reference) == audit["reference_sha256"],
          "unexpected frozen or reference inputs")
    with np.load(reference, allow_pickle=False) as z:
        data = {k: z[k] for k in ("lengths", "gold", "owners", "refs", "cluster",
                                   "singleton", "seeds", "learned1")}
    scorer, _ = ref.reconstruct(data, 4)
    check(scorer.eligible.all(), "incomplete references")
    with np.load(path, allow_pickle=False) as z:
        base, bounded, edges = z["base"], z["bounded"], z["edges"]
    check(base.shape == data["learned1"].shape == (len(ref.SEEDS), int(scorer.n.sum()))
          and bounded.shape == (*base.shape, 6) and edges.shape == bounded.shape[1:]
          and edges.dtype == np.int8 and np.isfinite(base).all()
          and np.max(np.abs(bounded)) <= 3., "invalid frozen inputs")
    rows, intact, reassigned = {}, [], []
    for s, seed in enumerate(ref.SEEDS):
        original, modified, stats = intervene(scorer.n, edges, base[s].astype(float), bounded[s].astype(float), rule)
        a, b = scorer(original), scorer(modified)
        old = data["learned1"][s]
        prior = audit["seeds"][str(seed)]
        check(float(a[:, 0].mean()) == prior["intact"] and np.max(np.abs(original-old)) < 2e-3
              and int((a[:, 0] != scorer(old)[:, 0]).sum()) == prior["archived_complete_changes"],
              "baseline disagrees with frozen pooling replay")
        intact.append(a)
        reassigned.append(b)
        changed = np.any(selected(scorer, original) != selected(scorer, modified), axis=1)
        rows[str(seed)] = dict(intact=float(a[:, 0].mean()), reassigned=float(b[:, 0].mean()),
                              delta=float((a[:, 0]-b[:, 0]).mean()), changed_sets=int(changed.sum()),
                              checks=stats)
    left, right = np.stack(intact), np.stack(reassigned)
    delta = left-right
    ci = ref.intervals(delta, data["cluster"])
    metrics = {name: dict(intact=float(left[:, :, j].mean()), reassigned=float(right[:, :, j].mean()),
                         delta=float(delta[:, :, j].mean()), ci95=ci[:, j].tolist())
               for j, name in enumerate(("Complete@4", "F1@4", "Recall@4", "nDCG@10", "Complete@5"))}
    totals = {k: sum(r["checks"][k] for r in rows.values()) for k in stats}
    if rule == "weighted_softmax":
        totals["multiset_preserved_by_design"] = False
    check(totals["live_rows"]+totals["dead_rows"] == base.size, "incomplete row accounting")
    return dict(questions=len(scorer.n), clusters=len(np.unique(data["cluster"])),
                **metrics.pop("Complete@4"), intact_only=int((delta[:, :, 0] > 0).sum()),
                reassigned_only=int((delta[:, :, 0] < 0).sum()),
                changed_sets=sum(r["changed_sets"] for r in rows.values()), checks=totals,
                seeds=rows, secondary=metrics, frozen_sha256=audit["frozen_sha256"],
                reference_sha256=audit["reference_sha256"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen", type=Path, default=ROOT/"h7diag"/"frozen")
    ap.add_argument("--reference", type=Path, default=ROOT/"h6diag")
    ap.add_argument("--write", action="store_true", help="regenerate order.json")
    args = ap.parse_args()
    prior = json.loads((args.frozen/"report.json").read_text(encoding="utf8"))
    report = dict(analysis="Exploratory Complete@4 points, intact minus reassigned, with no refitting.",
                  method="Within each question and seed, compute each destination's mean bounded "
                         "incoming logit over live edges. Assign each source's original probabilities "
                         "in decreasing order to its live neighbors by decreasing mean, breaking exact "
                         "ties by increasing local destination ID. Dead rows retain their original mass.",
                  interval=prior["interval"], datasets={},
                  checks="For every source row, check the exact float64 probability multiset and live "
                         "edge mask. Verify ordering on every pair of live neighbors. Counts sum across "
                         "seeds. Changed sets and exclusive completions count question-seed pairs.",
                  caveat="This retrospective intervention preserves outgoing concentration and entropy. "
                         "It can change incoming mass concentration, edge calibration and alignment with "
                         "base scores. It tests one alternative global order on existing validation data.")
    for ds in ("musique", "hotpot"):
        results = analyze(ds, args, prior["datasets"][ds])
        report["datasets"][ds] = results
        print(ds, {k: v for k, v in results.items() if k not in ("seeds", "secondary")}, flush=True)
    path = args.frozen/"order.json"
    if args.write:
        ref.write(path, report)
    else:
        check(report == json.loads(path.read_text(encoding="utf8")), "replay differs from saved order.json")
        print("Verified both concentration-preserving interventions.")


if __name__ == "__main__":
    main()
