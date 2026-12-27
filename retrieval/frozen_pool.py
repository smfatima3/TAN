"""Post-hoc, within-checkpoint TAN-1 pooling, without any model fitting.

NumPy-only replay from the review root:
    python retrieval/frozen_pool.py
To regenerate from TAN-h5-musique.zip and TAN-h6-40.zip (Torch, safetensors):
    python retrieval/frozen_pool.py --runs runs --frozen regenerated

Both arms use the same CPU-derived bounded logits, base scores and edges.
Labels, cluster indices and archived TAN-1 scores are reused from h6diag.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import analyze_h6 as ref


ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "TAN-h5-musique.zip": "33acb19a83b835a99b7275d1e07b33df33fa56ca745560adde1d7e4cd6af7d6d",
    "TAN-h6-40.zip": "da38d9adfaaddbba0b749ba1c563e1ac96a946f59f965330fa8f581bd7a61144",
}
EPS = 1e-5


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def recover(ds, data, runs, path):
    """Read local, verified archives, never import code or pickles from them."""
    import torch
    from safetensors.torch import load
    import h5_model
    import h5_run
    import h6_run
    import h7_run
    from verify_h6 import rows_from_replay

    torch.set_num_threads(2)
    h6_run.configure()
    with ZipFile(runs/"TAN-h6-40.zip") as z:
        labels = json.loads(z.read(ds+"/labels.json"))
        inputs = ref.arrays(z.read(ds+"/replay.npz"))
    anon = ref.anonymize(labels, ref.Scorer(labels, 4))
    check(all(np.array_equal(data[k], v) for k, v in anon.items()), "misaligned h6diag")
    n = data["lengths"]
    starts = n.cumsum()-n
    edges = inputs["edges"]
    check(np.array_equal(edges.astype(np.int8), edges), "edge overflow")
    stats = dict(checkpoints={}, inputs="H6 validation replay", torch=str(torch.__version__))
    prefix, name = (("artifacts", "TAN-h5-musique.zip") if ds == "musique"
                    else ("hotpot", "TAN-h6-40.zip"))
    stats["weights"] = name
    shape = (len(ref.SEEDS), len(edges))
    base = np.empty(shape, np.float32)
    bounded = np.empty((*shape, edges.shape[1]), np.float32)
    scores = np.empty((2, *shape), np.float32)
    with ZipFile(runs/name) as z, torch.inference_mode():
        if ds == "musique":
            check(labels == json.loads(z.read("labels.json")), "H5 label mismatch")
            emb = ref.arrays(z.read("embeddings.npz"))
            check(np.array_equal(emb["ids"], inputs["ids"]), "H5 vector order")
            err = float(np.abs(emb["vectors"]-inputs["vectors"]).max())
            check(err < 1e-4, "H5 embedding drift")
            stats["max_h5_h6_embedding_error"] = err
            del emb
        val = h5_run.batches(ds, rows_from_replay(labels, inputs), "cpu", False)
        del inputs, labels
        model = h5_model.Ranker(384, "learned1").eval()
        for s, seed in enumerate(ref.SEEDS):
            stem = f"{prefix}/learned1-{seed}"
            raw = z.read(stem+".safetensors")
            model.load_state_dict(load(raw))
            stats["checkpoints"][str(seed)] = hashlib.sha256(raw).hexdigest()
            old = ref.arrays(z.read(stem+".npz"))
            check(np.array_equal(old["scores"], data["learned1"][s])
                  and np.array_equal(old["edges"], edges)
                  and np.array_equal(old["lengths"], n), "archived scores or graph mismatch")
            seen = np.zeros(len(n), int)
            for ids, args, *_ in val:
                out = model(*args)
                mask, idx = args[3], args[-2].clamp_min(0)
                live, logits = out["live"], out["edge_logits"]
                pooled = h7_run.pool_incoming(logits, idx, live)
                weights = h5_model.masked_prob(pooled, live)
                tied, _ = h5_model.transfer(out["base"], mask, idx, weights, 1)
                batch, col = np.nonzero(mask.numpy())
                dest = starts[np.asarray(ids)[batch]] + col
                check(np.array_equal(args[-2][mask].numpy(), edges[dest])
                      and np.array_equal(live[mask].numpy(), edges[dest] >= 0), "batch graph")
                np.add.at(seen, ids, 1)
                base[s, dest] = out["base"][mask].numpy()
                bounded[s, dest] = logits.masked_fill(~live, 0.)[mask].numpy()
                scores[0, s, dest] = out["logits"][mask].numpy()
                scores[1, s, dest] = tied[mask].numpy()
            check(np.all(seen == 1), "incomplete validation pass")
    np.savez_compressed(path, base=base, bounded=bounded, edges=edges.astype(np.int8))
    return stats, scores


def reversal_counts(dest, live, bounded):
    """Unordered source pairs crossed with unordered common destination pairs.

    Orient each comparison by increasing destination index, independent of
    edge slot. A near tie on either row excludes that comparison.
    """
    i, j = np.triu_indices(dest.shape[1], 1)
    both = live[:, i] & live[:, j]
    a, b = dest[:, i][both], dest[:, j][both]
    check(np.all(a != b), "duplicate edge")
    key = np.minimum(a, b)*len(dest) + np.maximum(a, b)
    _, idx, count = np.unique(key, return_inverse=True, return_counts=True)
    diff = (bounded[:, i]-bounded[:, j])[both]*np.sign(b-a)
    pos = np.bincount(idx[diff > EPS], minlength=len(count))
    neg = np.bincount(idx[diff < -EPS], minlength=len(count))
    valid = pos + neg
    return dict(opposite=int(pos @ neg), comparable=int(valid @ (valid-1)//2),
                all_pairs=int(count @ (count-1)//2))


def intervene(n, edges, base, bounded):
    """Compute both one-step transfers independently in NumPy float64."""
    starts = n.cumsum()-n
    owner = np.repeat(np.arange(len(n)), n)
    live = edges >= 0
    dest = starts[owner, None] + np.maximum(0, edges)
    check(np.all((edges >= -1) & (edges < n[owner, None]))
          and not np.any(live & (dest == np.arange(len(base))[:, None])), "invalid edge")
    flat = dest[live]
    mass = np.exp(base-np.maximum.reduceat(base, starts)[owner])
    mass /= np.add.reduceat(mass, starts)[owner]
    total = np.bincount(flat, weights=bounded[live], minlength=len(base))
    mean = total / np.maximum(1, np.bincount(flat, minlength=len(base)))

    def step(logits):
        weights = np.exp(np.where(live, logits, -np.inf))
        weights /= np.maximum(1e-12, weights.sum(1, keepdims=True))
        incoming = np.bincount(flat, weights=(mass[:, None]*weights)[live], minlength=len(base))
        incoming += mass * ~live.any(axis=1)
        check(np.max(np.abs(np.add.reduceat(incoming, starts)-1)) < 1e-10, "lost mass")
        return base + np.log1p(n[owner]*incoming)

    return step(bounded), step(mean[dest]), reversal_counts(dest, live, bounded)


def selected(scorer, scores):
    """Compare unordered top-four sets using the reference tie rule."""
    sets = np.full((len(scorer.n), 4), -1, dtype=int)
    for which, tie, ids in scorer.buckets:
        rank = np.argsort(-scores[ids], axis=1, kind="stable")[:, :4]
        sets[which, :rank.shape[1]] = np.sort(tie[rank], axis=1)
    return sets


def analyze(data, path, torch_scores=None):
    scorer, _ = ref.reconstruct(data, 4)
    check(scorer.eligible.all(), "missing complete reference")
    with np.load(path, allow_pickle=False) as f:
        base, bounded, edges = f["base"], f["bounded"], f["edges"]
    check(base.shape == data["learned1"].shape == (len(ref.SEEDS), int(scorer.n.sum()))
          and bounded.shape == (*base.shape, 6) and edges.shape == bounded.shape[1:]
          and edges.dtype == np.int8 and np.isfinite(base).all()
          and np.max(np.abs(bounded)) <= 3., "invalid frozen inputs")
    dscores, rows, errors = [], {}, {}
    for s, seed in enumerate(ref.SEEDS):
        intact, pooled, counts = intervene(scorer.n, edges, base[s].astype(float), bounded[s].astype(float))
        old = data["learned1"][s]
        a, b, c = [scorer(x)[:, 0] for x in (intact, pooled, old)]
        dscores.append(a-b)
        sa, sb, sc = [selected(scorer, x) for x in (intact, pooled, old)]
        drift = float(np.max(np.abs(intact-old)))
        check(drift < 2e-3, "score drift from archive")
        rows[str(seed)] = dict(intact=float(a.mean()), pooled=float(b.mean()), archived=float(c.mean()),
            delta=float((a-b).mean()), changed_sets=int(np.any(sa != sb, axis=1).sum()),
            archived_max_abs_error=drift, archived_set_changes=int(np.any(sa != sc, axis=1).sum()),
            archived_complete_changes=int((a != c).sum()), reversals=counts)
        if torch_scores is not None:
            errors[str(seed)] = {}
            for name, calc, orig in zip(("intact", "pooled"), (intact, pooled), torch_scores[:, s]):
                err = float(np.max(np.abs(calc-orig)))
                check(err < 2e-5, "Torch cross-check failed")
                errors[str(seed)][name] = dict(max_abs_error=err,
                    changed_sets=int(np.any(selected(scorer, calc) != selected(scorer, orig), axis=1).sum()),
                    changed_complete=int((scorer(calc)[:, 0] != scorer(orig)[:, 0]).sum()))
    delta = np.stack(dscores)
    ci = ref.intervals(delta[:, :, None], data["cluster"])[:, 0]
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("intact", "pooled", "archived")}
    totals = {k: sum(r["reversals"][k] for r in rows.values()) for k in counts}
    totals["percent"] = 100*totals["opposite"]/totals["comparable"]
    return dict(questions=len(scorer.n), clusters=len(np.unique(data["cluster"])), **mean,
                delta=float(delta.mean()), ci95=ci.tolist(), intact_only=int((delta > 0).sum()),
                pooled_only=int((delta < 0).sum()), reversals=totals, seeds=rows), errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, help="regenerate from verified H5 and H6 archives")
    ap.add_argument("--frozen", type=Path, default=ROOT/"h7diag"/"frozen")
    ap.add_argument("--reference", type=Path, default=ROOT/"h6diag")
    args = ap.parse_args()
    report_path = args.frozen/"report.json"
    if args.runs:
        for name, expected in ARCHIVES.items():
            check(sha(args.runs/name) == expected, "archive checksum "+name)
        args.frozen.mkdir(parents=True, exist_ok=True)
        audit = {}
    else:
        prior = json.loads(report_path.read_text(encoding="utf8"))
        audit = prior["extraction"]
    report = dict(archives=ARCHIVES, extraction=audit, datasets={},
        analysis="Exploratory Complete@4 points, intact minus frozen pooled. No refitting.",
        method="Mean bounded incoming logits over live edges per target, then source-row softmax. "
               "Fixed weights, graph, base scores and initial mass. Dead rows retain mass.",
        interval=dict(method="Paired percentile bootstrap, independently resampling clusters and fitted seeds",
                      draws=ref.REPEATS, rng_seed=ref.RNG_SEED),
        reversals="Compare two sources on a common pair of targets. Count unordered source and target "
                  f"pairs per question and seed. Exclude |logit gap| <= {EPS} in either row. "
                  "Pooled odds are tied across sources by construction. Counts are dependent.",
        caveat="Pooling after training can shift calibration and concentration as well as source preferences. "
               "This tests sensitivity of fitted checkpoints, not an isolated causal effect or a new evaluation split.")
    for ds in ("musique", "hotpot"):
        path = args.frozen/(ds+".npz")
        reference = args.reference/(ds+".npz")
        with np.load(reference, allow_pickle=False) as z:
            data = {k: z[k] for k in ("lengths", "gold", "owners", "refs", "cluster", "singleton", "seeds", "learned1")}
        scores = None
        if args.runs:
            audit[ds], scores = recover(ds, data, args.runs, path)
        result, errors = analyze(data, path, scores)
        if args.runs:
            audit[ds]["torch_comparison"] = errors
        result.update(frozen_sha256=sha(path), reference_sha256=sha(reference))
        report["datasets"][ds] = result
        print(ds, {k: v for k, v in result.items() if k != "seeds"}, flush=True)
    if args.runs:
        ref.write(report_path, report)
    else:
        check(report == prior, "replay disagrees with saved report")
        print("Verified both frozen interventions.")


if __name__ == "__main__":
    main()
