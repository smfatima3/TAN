"""Replay each trained weighted-pooling checkpoint on the full validation split.

python retrieval/verify_h8.py --archive runs/TAN-h8-10.zip --out h8diag/audit.json --threads 2

The reference directory is the extracted supplement root, containing h7diag/.
Pass --previous runs/TAN-h7-25.zip for additional exact validation input checks.
No downloaded weights, raw passages or archived Python code are executed.
GPU hardware and elapsed times are taken from the recorded run metadata.
"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from safetensors.torch import load
import torch

import analyze_h7 as study
import h5_model
import h8_run as run
import verify_h6 as old
from verify_h6 import arrays, compare, require, sha
from verify_h7 import compare_inputs, pooled_odds, rank_changes


ANCHORS = {
    "provenance.json": "96667aed65136d7c35ca97268bb987d13386b81a48e39d81ad069b865b541b45",
    "audit.json": "d5803278b52b658d4056e28e4d4207673212a491d8b7b675bbb9041379260dcd",
}
JOBS = {(ds, "weighted", seed) for ds in ("musique", "hotpot") for seed in study.SEEDS}


def reference_files(root):
    records = {}
    for name, digest in ANCHORS.items():
        raw = (root/"h7diag"/name).read_bytes().replace(b"\r\n", b"\n")
        require(sha(raw) == digest, "H7 anchor mismatch "+name)
        records[name] = json.loads(raw)
    return records["provenance.json"], records["audit.json"]


def manifest(z, original):
    meta = json.loads(z.read("manifest.json"))
    require(set(meta["source"]) == set(run.SOURCE)
            and "h8_run.py" in meta["source"], "H8 source inventory")
    old.sources(meta["source"], run.SOURCE)
    for name, digest in original["source"].items():
        require(meta["source"].get(name) == digest, "H7 training code changed: "+name)
    require(meta["seeds"] == list(study.SEEDS) and meta["encoder"] == study.ENCODER
            and meta["encoder_revision"] == study.REVISION and meta["token_limit"] == 256
            and meta["lr"] == .002 and set(meta["datasets"]) == {"musique", "hotpot"},
            "encoder, optimizer, seeds or datasets")
    jobs = [(r["dataset"], r["mode"], r["seed"]) for r in meta["fits"]]
    require(len(jobs) == len(JOBS) and set(jobs) == JOBS
            and jobs == list(map(tuple, meta["schedule"])), "incomplete or duplicated H8 schedule")
    expected = {"manifest.json"} | {f"{ds}/{name}" for ds in meta["datasets"]
                                    for name in ("labels.json", "replay.npz")}
    expected.update(f"{ds}/{mode}-{seed}.{ext}" for ds, mode, seed in jobs
                    for ext in ("npz", "safetensors"))
    require(study._members(z) == expected, "unexpected archive entries")
    require(meta["calls"] and meta["torch"] and meta["numpy"], "missing runtime log")
    for c in meta["calls"]:
        require("nvidia" in c["hardware"].lower() and math.isfinite(c["seconds"])
                and c["seconds"] > 0 and c["remaining_blocks"] >= 0
                and (not c["jobs"] or c["remaining_blocks"] == 0), "invalid logged GPU allocation")
    require([tuple(t) for c in meta["calls"] for t in c["jobs"]] == jobs, "allocation log mismatch")
    for r in meta["fits"]:
        train = original["datasets"][r["dataset"]]["info"]["train"]
        require(r["train_queries"] == train["questions"] and r["epochs"] == len(r["losses"]) == 6
                and all(math.isfinite(v) and v > 0 for v in r["losses"] +
                        [r["sender_delta_l2"], r["fit_seconds"], r["eval_seconds"]]),
                "invalid training record")
    return meta


def dataset(z, ds, record, reference, original, audit, previous):
    prior = original["datasets"][ds]
    info = record["info"]
    require(record["budget"] == 4 and info == prior["info"], ds+" train or validation data changed")
    raw = z.read(ds+"/labels.json")
    require(sha(raw) == info["validation"]["labels_sha256"], ds+" ordered labels")
    labels = json.loads(raw)
    scorer = study.Scorer(labels, 4)
    a = arrays(z.read(ds+"/replay.npz"))
    rows = old.rows_from_replay(labels, a)
    graph = sha(a["edges"].astype("<i4").tobytes())
    require(graph == audit["datasets"][ds]["graph_sha256"] and scorer.eligible.all()
            and len(rows) == info["validation"]["questions"]
            and int(scorer.n.sum()) == info["validation"]["candidates"], ds+" graph or size mismatch")
    anchor = reference/"h7diag"/(ds+".npz")
    require(study._digest(anchor) == prior["anonymous_sha256"], ds+" anchor scores")
    with np.load(anchor, allow_pickle=False) as ref:
        for k, x in study.h6.anonymize(labels, scorer).items():
            require(np.array_equal(x, ref[k]), ds+" reference mismatch "+k)
    drift = None
    if previous is not None:
        require(previous.read(ds+"/labels.json") == raw, ds+" H7 labels")
        drift = compare_inputs(a, arrays(previous.read(ds+"/replay.npz")))
    report = dict(questions=len(rows), candidates=int(scorer.n.sum()), graph_sha256=graph,
                  labels_sha256=sha(raw), input_sha256=info["validation"]["input_sha256"],
                  h7_anonymous_sha256=prior["anonymous_sha256"], max_embedding_error=drift)
    return rows, scorer, report


def gradient_paths(model, inputs):
    """Check the live implementation on a validation batch, without updating it."""
    p = model(*(x[:16] for x in inputs))
    aux = p["edge_logits"][p["live"]].square().sum()
    reader = tuple(model.reader.parameters())
    grad = torch.autograd.grad(aux, (*reader, *model.sender.parameters()),
                               allow_unused=True, retain_graph=True)
    require(all(g is None or (g == 0).all() for g in grad[:len(reader)]),
            "edge supervision leaks into the reader")
    active = [g for g in grad[len(reader):] if g is not None]
    require(all(torch.isfinite(g).all() for g in active) and any(g.any() for g in active),
            "sender gradients absent or nonfinite")
    # The transfer increment alone should still differentiate through the base
    # softmax even though the separate pooling weights are detached.
    update = (p["logits"]-p["base"])[:, 0].sum()
    mass_grad, = torch.autograd.grad(update, p["base"])
    require(torch.isfinite(mass_grad).all() and mass_grad.any(), "source mass gradient absent")


@torch.inference_mode()
def independent_pool(model, val, out):
    """Recover unpooled logits via the original ranker and recompute in float64."""
    n, edges, prob = out["lengths"], out["edges"], out["weights"]
    starts = n.cumsum()-n
    live = edges >= 0
    dest = np.where(live, np.repeat(starts, n)[:, None]+edges, 0)
    report = pooled_odds(dest, live, prob)
    direct = h5_model.Ranker(384, "learned1").eval()
    direct.load_state_dict(model.state_dict(), strict=True)
    raw, shared = (np.full(edges.shape, np.nan) for _ in range(2))
    base = np.full(len(edges), np.nan)
    for ids, inputs, *_ in val:
        original = direct(*inputs)
        weighted = model(*inputs)
        b, i = inputs[3].nonzero(as_tuple=True)
        flat = starts[np.asarray(ids)[b.numpy()]]+i.numpy()
        raw[flat] = original["edge_logits"][b, i].numpy()
        base[flat] = original["base"][b, i].numpy()
        shared[flat] = weighted["edge_logits"][b, i].numpy()
        require(torch.equal(original["live"], weighted["live"]), "link mask changed")
    compare(base, out["base"], "unpooled reader")
    require((np.abs(raw[live]) <= 3.).all(), "unbounded sender scores")
    pi = np.exp(base-np.repeat(np.maximum.reduceat(base, starts), n))
    pi /= np.repeat(np.add.reduceat(pi, starts), n)
    mass = np.broadcast_to(pi[:, None], edges.shape)[live]
    num = np.bincount(dest[live], mass*raw[live], minlength=len(edges))
    den = np.bincount(dest[live], mass, minlength=len(edges))
    require((den[dest[live]] > 0).all(), "incoming edge lost its source mass")
    mean = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    report["shared_logit_error"] = compare(shared[live], mean[dest[live]], "weighted logits", 5e-5)
    expected = np.where(live, np.exp(mean[dest]), 0.)
    expected /= expected.sum(1, keepdims=True)
    report["routing_error"] = compare(prob, expected, "weighted routing", 5e-5)
    return report


def replay(z, r, rows, val, scorer):
    ds, mode, seed = r["dataset"], r["mode"], r["seed"]
    name = f"{ds}/{mode}-{seed}"
    model = run.Weighted(384).eval()
    require(r["parameters"] == sum(p.numel() for p in model.parameters()) == 29505,
            name+" parameter count")
    old.check_benchmark(r["benchmark"], val)
    weights, predictions = z.read(name+".safetensors"), z.read(name+".npz")
    require(sha(weights) == r["weights_sha256"] and sha(predictions) == r["predictions_sha256"],
            name+" artifact digest")
    model.load_state_dict(load(weights), strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), name+" nonfinite model")
    out = arrays(predictions)
    cpu = old.h6.evaluate(model, val, rows)
    require(out.keys() == cpu.keys() and all(cpu[k].dtype == out[k].dtype for k in out)
            and np.array_equal(out["lengths"], scorer.n)
            and np.array_equal(out["edges"], cpu["edges"]), name+" prediction alignment")
    report = dict(dataset=ds, mode=mode, seed=seed, parameters=r["parameters"],
                  validation_questions=len(scorer.n), weights_sha256=sha(weights),
                  predictions_sha256=sha(predictions))
    report["replay_errors"] = {k: compare(cpu[k], out[k], name+" "+k)
                               for k in ("base", "weights", "scores")}
    report.update(rank_changes(scorer, out["scores"], cpu["scores"]))
    saved, repeated = (scorer(p["scores"])[:, 0] for p in (out, cpu))
    report.update(complete_changes=int((saved != repeated).sum()),
                  complete_saved=float(saved.mean()), complete_cpu=float(repeated.mean()))
    # The H6 learned1 branch audits one-step transfer given an arbitrary
    # transition matrix. The independent check below verifies that matrix.
    report.update(old.independent_transfer(model, "learned1", out, rows))
    report.update(independent_pool(model, val, out))
    gradient_paths(model, val[0][1])
    report["gradient_paths_checked"] = True
    return report


def verify(archive, reference, previous=None):
    run.configure()
    original, audit = reference_files(reference)
    if previous:
        require(study._digest(previous) == original["archive_sha256"], "wrong private H7 archive")
    datasets, fits = {}, []
    with ZipFile(archive) as z, (ZipFile(previous) if previous else nullcontext()) as old_zip:
        meta = manifest(z, original)
        for ds, record in meta["datasets"].items():
            rows, scorer, datasets[ds] = dataset(z, ds, record, reference, original, audit, old_zip)
            batches = old.h6.prev.batches(ds, rows, "cpu", False)
            for r in meta["fits"]:
                if r["dataset"] == ds:
                    fit = replay(z, r, rows, batches, scorer)
                    fits.append(fit)
                    print(f"{len(fits)}/{len(JOBS)}", ds, r["seed"], "verified",
                          "completion changes", fit["complete_changes"], flush=True)
            del rows, batches
    return dict(archive_sha256=study._digest(archive), source=meta["source"], datasets=datasets,
                h7_reference=ANCHORS, compared_h7_tensors=bool(previous), completed=len(fits),
                complete_grid=len(fits) == len(JOBS), calls=len(meta["calls"]),
                hardware=sorted({c["hardware"] for c in meta["calls"]}),
                measured_seconds=sum(c["seconds"] for c in meta["calls"]),
                versions={k: meta[k] for k in ("torch", "numpy")}, fits=fits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = verify(args.archive, args.reference, args.previous)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    print(f"Verified {report['completed']} weighted checkpoints.",
          sum(f["validation_questions"] for f in report["fits"]), "validation question-model pairs.",
          sum(f["complete_changes"] for f in report["fits"]), "completion changes.")
