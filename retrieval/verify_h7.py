"""Replay the 25 H7 validation fits on CPU, including every four-set search.

python retrieval/verify_h7.py --archive runs/TAN-h7-25.zip --runs runs \
    --out runs/h7-audit.json --threads 2

Use the original H5 MuSiQue and H6 archives. No downloads, training, raw
questions, pickle deserialization or execution of archived code are needed.
Timing checks concern the recorded measurements only.
"""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import load

import analyze_h7 as study
import h7_run as run
import h7_joint as joint
import verify_h6 as old
from verify_h6 import require, compare, sha, arrays


H6 = "da38d9adfaaddbba0b749ba1c563e1ac96a946f59f965330fa8f581bd7a61144"


def manifest(z):
    meta, fits = study.validate(z)
    require(set(meta["source"]) == set(run.SOURCE), "training source inventory")
    old.sources({k: meta["source"][k] for k in old.h6.SOURCE}, old.h6.SOURCE)
    for path in (Path(run.__file__), Path(joint.__file__)):
        require(meta["source"][path.name] == sha(path.read_bytes().replace(b"\r\n", b"\n")),
                "training code differs for "+path.name)
    calls = meta["calls"]
    require(calls and meta["torch"] and meta["numpy"], "missing runtime log")
    for c in calls:
        require("nvidia" in c["hardware"].lower() and math.isfinite(c["seconds"])
                and c["seconds"] > 0 and c["remaining_blocks"] >= 0
                and (not c["jobs"] or c["remaining_blocks"] == 0), "GPU call metadata")
    jobs = [tuple(t) for c in calls for t in c["jobs"]]
    require(len(jobs) == len(fits) and set(jobs) == set(fits), "allocation job log")
    return meta


def compare_inputs(a, ref):
    """All graph inputs must be identical. Permit only small encoder drift."""
    require(a.keys() == ref.keys(), "replay fields")
    for k in a:
        require(a[k].dtype == ref[k].dtype, "replay dtype "+k)
        if k != "vectors":
            require(np.array_equal(a[k], ref[k]), "H6 input mismatch "+k)
    return compare(a["vectors"], ref["vectors"], "H6 embeddings", 5e-4)


def dataset(z, reference, ds, info):
    baseline = json.loads(reference.read("manifest.json"))["datasets"][ds]["info"]
    raw = z.read(ds+"/labels.json")
    valid = info["validation"]
    require(info == baseline and raw == reference.read(ds+"/labels.json")
            and sha(raw) == valid["labels_sha256"], ds+" population or labels")
    a = arrays(z.read(ds+"/replay.npz"))
    err = compare_inputs(a, arrays(reference.read(ds+"/replay.npz")))
    labels = json.loads(raw)
    rows = old.rows_from_replay(labels, a)
    require(len(rows) == valid["questions"] and int(a["lengths"].sum()) == valid["candidates"],
            ds+" validation counts")
    report = dict(questions=len(rows), candidates=valid["candidates"], labels_sha256=sha(raw),
                  input_sha256=valid["input_sha256"], graph_sha256=sha(a["edges"].astype("<i4").tobytes()),
                  identical_labels=True, identical_graph=True, max_embedding_error=err)
    return rows, study.Scorer(labels, 4), report


def pooled_odds(dest, live, weights):
    """Check shared destination preferences independently of row normalization.

    Two sources with both j and k live must give the same log[P(j)/P(k)].
    Global destination indices keep questions separate. Sort each pair by
    destination ID so reversed edge slots count as the same comparison.
    """
    a, b = np.triu_indices(dest.shape[1], 1)
    use = live[:, a] & live[:, b]
    left, right = dest[:, a][use], dest[:, b][use]
    key = np.minimum(left, right)*len(dest) + np.maximum(left, right)
    logp = np.log(np.where(live, weights, 1.).astype(np.float64))
    odds = (logp[:, a]-logp[:, b])[use]*np.sign(right-left)
    _, group, count = np.unique(key, return_inverse=True, return_counts=True)
    lo, hi = np.full(len(count), np.inf), np.full(len(count), -np.inf)
    np.minimum.at(lo, group, odds)
    np.maximum.at(hi, group, odds)
    gap = float((hi-lo).max(initial=0.))
    require(gap < 2e-5, "source-dependent pooled odds")
    return dict(shared_destination_pairs=int((count > 1).sum()), max_log_odds_gap=gap)


@torch.inference_mode()
def independent_pool(model, val, out):
    """Rebuild sender features on live edges only, then pool in NumPy float64."""
    n, edges, prob = out["lengths"], out["edges"], out["weights"]
    start = n.cumsum()-n
    live = edges >= 0
    dest = np.where(live, np.repeat(start, n)[:, None]+edges, 0)
    report = pooled_odds(dest, live, prob)
    bounded = np.full(edges.shape, np.nan)
    for ids, inputs, *_ in val:
        x, q, p, mask, topic, targets, attrs = inputs
        read = model.reader(x, q, p, mask, topic)
        pair, base = read["pair_logits"], read["logits"]
        rel = (base-base.amax(1, keepdim=True)).clamp(-8., 0.)/4.
        b, i, k = (targets >= 0).nonzero(as_tuple=True)
        j = targets[b, i, k]
        directional = torch.stack((pair[b, i, j]/4., pair[b, j, i]/4., rel[b, i], rel[b, j]), -1)
        features = torch.cat((attrs[b, i, k], x[b, i], x[b, j], directional), -1)
        raw = model.sender(features).squeeze(-1).double().numpy()
        bounded[start[np.asarray(ids)[b.numpy()]]+i.numpy(), k.numpy()] = 3.*np.tanh(raw/3.)
    counts = np.bincount(dest[live], minlength=len(edges))
    sums = np.bincount(dest[live], weights=bounded[live], minlength=len(edges))
    mean = sums/np.maximum(counts, 1)
    expected = np.where(live, np.exp(mean[dest]), 0.)
    expected /= expected.sum(1, keepdims=True)
    report["routing_error"] = compare(prob, expected, "pooled routing", 5e-5)
    return report


def rank_changes(scorer, saved, cpu):
    before, _ = study.h6.ranks_and_finish(scorer, saved)
    after, _ = study.h6.ranks_and_finish(scorer, cpu)
    starts = scorer.n.cumsum()-scorer.n
    return dict(rank_orders_changed=int(np.logical_or.reduceat(before != after, starts).sum()),
                selected_sets_changed=int(np.logical_or.reduceat((before <= 4) != (after <= 4),
                                                                  starts).sum()))


@torch.inference_mode()
def replay(z, r, rows, val, scorer, h5):
    ds, mode, seed = r["dataset"], r["mode"], r["seed"]
    name = f"{ds}/{mode}-{seed}"
    is_joint = mode in study.JOINT
    model = (joint.SetScorer(384, mode) if is_joint else run.ranker(384, mode)).eval()
    require(r["parameters"] == sum(p.numel() for p in model.parameters()) == (27649 if is_joint else 29505)
            and all(math.isfinite(t) and t > 0 for t in r["losses"]+[r["fit_seconds"], r["eval_seconds"]]),
            name+" training record")
    old.check_benchmark(r["benchmark"], val)
    weights, pred = z.read(name+".safetensors"), z.read(name+".npz")
    require(sha(weights) == r["weights_sha256"] and sha(pred) == r["predictions_sha256"],
            name+" artifact digest")
    model.load_state_dict(load(weights), strict=True)
    require(all(torch.isfinite(v).all() for v in model.parameters()), name+" checkpoint")
    out = arrays(pred)
    n = scorer.n
    fields = {"scores", "lengths"} | ({"singletons"} if is_joint else {"edges", "weights", "base"})
    require(set(out) == fields and np.array_equal(n, out["lengths"]) and out["lengths"].dtype == np.int64
            and out["scores"].shape == (int(n.sum()),) and out["scores"].dtype == np.float32,
            name+" prediction alignment")
    report = dict(dataset=ds, mode=mode, seed=seed, parameters=r["parameters"],
                  validation_questions=len(n), weights_sha256=sha(weights), predictions_sha256=sha(pred))
    if is_joint:
        residual = mode == "tanjoint"
        require(out["singletons"].shape == out["scores"].shape
                and r["listwise_warmup_epochs"] == 1 and r["budget"] == 4
                and r["margin"] == .5 and r["adjacent"] == .2 and r["lr"] == .002
                and r["features"] == 12 and not r["encoder_trainable"] and r["token_limit"] == 256
                and r["score_scale"] == .5 and r["tan1_residual"] is residual
                and r["benchmark"]["includes_tan1"] is residual
                and r["frozen_ranker_parameters"] == (29505 if residual else 0)
                and r["valid_sets"] == sum(math.comb(int(i), 4) for i in n), name+" joint configuration")
        tan = h5.read(f"artifacts/learned1-{seed}.safetensors") if residual else None
        if residual:
            require(sha(tan) == r["tan1_sha256"] == study.TAN1[seed], name+" TAN-1 identity")
        backbone, digest = joint._backbone(mode, 384, tan, "cpu")
        require(digest == r.get("tan1_sha256"), name+" frozen checkpoint")
        # The same inputs as joint.replay, with explicit checks for flips
        # between the archived winner and a nearly tied CPU winner.
        prepared = [(ids, joint._inputs(inputs, backbone)) for ids, inputs, *_ in val]
        report.update(old.joint_replay(model, rows, prepared, out, sample=0))
        report.update(tan1_sha256=digest, valid_sets=r["valid_sets"])
    else:
        require(r["sender_delta_l2"] > 0 and math.isfinite(r["sender_delta_l2"]), name+" sender")
        cpu = run.evaluate(model, val, rows)
        require(np.array_equal(cpu["edges"], out["edges"]), name+" transfer graph")
        report["replay_errors"] = {k: compare(cpu[k], out[k], name+" "+k)
                                   for k in ("base", "weights", "scores")}
        report.update(rank_changes(scorer, out["scores"], cpu["scores"]))
        # H6's learned1 path checks mass conservation and the one-step
        # update only. Independently check the pooled routing rule above.
        routing = "learned1" if mode == "pooled" else mode
        report.update(old.independent_transfer(model, routing, out, rows))
        if mode == "pooled":
            report.update(independent_pool(model, val, out))
    return report


def verify(archive, runs):
    run.configure()
    prev, frozen = runs/"TAN-h6-40.zip", runs/"TAN-h5-musique.zip"
    require(study._digest(prev) == H6, "H6 archive checksum")
    require(study._digest(frozen) == old.H5["musique"], "H5 archive checksum")
    results, datasets = [], {}
    with ZipFile(archive) as z, ZipFile(prev) as h6, ZipFile(frozen) as h5:
        meta = manifest(z)
        for ds in study.ARMS:
            rows, scorer, datasets[ds] = dataset(z, h6, ds, meta["datasets"][ds]["info"])
            val = run.prev.batches(ds, rows, "cpu", False)
            for r in meta["fits"]:
                if r["dataset"] == ds:
                    results.append(replay(z, r, rows, val, scorer, h5))
                    print(f"{len(results)}/{len(study.JOBS)}", ds, r["mode"], r["seed"], "verified", flush=True)
            del rows, val
    return dict(archive_sha256=study._digest(archive), source=meta["source"], datasets=datasets,
                h6_sha256=H6, h5_musique_sha256=old.H5["musique"], completed=len(results),
                complete_grid=len(results) == len(study.JOBS), joint_sampling="all",
                hardware=sorted({c["hardware"] for c in meta["calls"]}), calls=len(meta["calls"]),
                measured_seconds=sum(c["seconds"] for c in meta["calls"]),
                versions={k: meta[k] for k in ("torch", "numpy")}, fits=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = verify(args.archive, args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    print(f"Verified {report['completed']} checkpoints on all validation rows.")
