"""Independent propagation checks and CPU checkpoint replay for H5.

Use a freshly prepared cache from h5_run.py --prepare-only. All model weights
are loaded using safetensors. No archived Python is executed.
"""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import itertools
import json
import math
import zipfile

import numpy as np
from safetensors.torch import load
import torch

import h5_data as data
import h5_run as run
from h5_model import MODES, Ranker
from analyze_h4 import _require as check, _sha, _members


def forward_reference(flat, edges, probs, lengths):
    """Float64 sparse walk over explicit pairs of successive edge slots.

    This uses a six-by-six expansion per intermediate edge, independent of
    the model's dense reverse-edge subtraction and autograd implementation.
    """
    total = len(flat)
    sizes = np.repeat(lengths, lengths)
    begin = lengths.cumsum()-lengths
    offsets = np.repeat(begin, lengths)
    live = edges >= 0
    check(edges.shape == probs.shape == (total, 6), "shape")
    check((edges >= -1).all() and (edges < sizes[:, None]).all(), "edge range")
    check((live.sum(1) == np.minimum(sizes-1, 6)).all(), "missing edge")
    idx = np.where(live, edges+offsets[:, None], 0)
    source = np.arange(total)[:, None]
    check(not (live & (idx == source)).any(), "self edge")
    ordered = np.sort(edges, 1)
    check(not ((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)).any(), "duplicate")
    check(np.isfinite(probs).all() and np.all(probs[~live] == 0.) and
          np.all(probs[live] > 0.), "transition support")
    degree = live.sum(1, keepdims=True)
    check(np.allclose(probs.sum(1), live.any(1), rtol=0., atol=1e-6), "normalization")
    base = flat.astype(np.float64)
    seed = np.exp(base-np.repeat(np.maximum.reduceat(base, begin), lengths))
    seed /= np.repeat(np.add.reduceat(seed, begin), lengths)
    result = {}
    mass_error = 0.
    for method, t in (("equal", live/np.maximum(1, degree)), ("learned", probs.astype(np.float64))):
        flow = seed[:, None]*t
        done = seed * ~live.any(1)
        visits = []
        for depth in range(3):
            marginal = np.bincount(idx.ravel(), flow.ravel(), minlength=total) + done
            visits.append(marginal)
            mass_error = max(mass_error, float(np.abs(np.add.reduceat(marginal, begin)-1.).max()))
            if depth == 2:
                break
            nxt = np.zeros_like(flow)
            for slot in range(6):
                mid = idx[:, slot]
                allowed = t[mid]*(idx[mid] != source)
                denom = allowed.sum(1)
                stopped = denom == 0.
                done += np.bincount(mid, flow[:, slot]*stopped, minlength=total)
                np.add.at(nxt, mid, allowed*(flow[:, slot]/np.where(stopped, 1., denom))[:, None])
            flow = nxt
        result[method+"1"] = base+np.log1p(sizes*visits[0])
        result[method+"3"] = base+np.log1p(sizes*(.5*visits[0]+.3*visits[1]+.2*visits[2]))
    check(mass_error < 2e-6, "lost probability mass")
    return result, mass_error


def embedding_check(cache, folder, raw):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        ids, vec = z["ids"], z["vectors"]
    with np.load(folder/"validation.npz", allow_pickle=False) as val:
        unique = np.unique(np.concatenate([val["pi"], val["qi"]]))
    check(np.array_equal(ids, unique) and vec.shape == (len(ids), 384), "embedding alignment")
    check(np.isfinite(vec).all() and np.allclose(np.linalg.norm(vec, axis=1), 1., atol=.001),
          "invalid embeddings")
    order = np.load(folder/"order.npy")
    table = np.zeros((len(order), 384), np.float32)
    table[ids] = vec
    # Re-encode a fixed sample across several length buckets.
    positions = np.flatnonzero(np.isin(order, unique))
    sample = positions[np.linspace(0, len(positions)-1, 16, dtype=int)]
    tokens = np.zeros((len(sample), 256), dtype=np.int64)
    for j, pos in enumerate(sample):
        block, i = divmod(int(pos), data.BLOCK)
        t = np.load(folder/f"tokens-{block*data.BLOCK}.npy", mmap_mode="r")[i]
        tokens[j, :len(t)] = t
    with torch.inference_mode():
        net = data.MiniLM(cache/"model.safetensors").eval()
        expected = net(torch.from_numpy(tokens)).numpy()
    minimum = float(np.einsum("ij,ij->i", expected, table[order[sample]]).min())
    check(minimum > .999, "encoder sample mismatch")
    return table, minimum


def verify(path, ds, work):
    folder = work/ds
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        check(meta["dataset"] == ds and meta["budget"] == run.br.BUDGET[ds], "dataset")
        check(meta["seeds"] == list(run.br.SEEDS) and meta["modes"] == list(MODES), "grid order")
        jobs = set(itertools.product(MODES, run.br.SEEDS))
        check(len(meta["fits"]) == 20 and {(r["mode"], r["seed"]) for r in meta["fits"]} == jobs,
              "fit grid")
        check(meta["source"] == {name:data.sha(Path(__file__).with_name(name)) for name in run.SOURCE},
              "source hashes")
        check(meta["data"] == data.read(folder/"ready.json"), "training or validation data changed")
        check(meta["encoder_revision"] == data.ctx.REVISION and meta["token_limit"] == 256,
              "encoder")
        check(meta["data_revision"] == (data.data.REVISION if ds == "qasper" else data.mu.REVISION),
              "data revision")
        check(meta["weights"] == [.5, .3, .2] and meta["gain"] == 1. and
              meta["lr"] == .002 and meta["batch_size"] == run.br.BATCH[ds] and
              meta["edge_weight"] == meta["pair_weight"] == .25 and
              meta["set_weight"] == meta["diversity_weight"] == .15 and
              meta["four_support_weight"] == (.15 if ds == "musique" else 0.), "settings")
        check(z.read("labels.json") == (folder/"validation.json").read_bytes() and
              _sha(z.read("labels.json")) == data.EXPECTED[ds][-1], "labels")
        members = {"manifest.json", "labels.json", "embeddings.npz"}
        members.update(f"artifacts/{m}-{s}.{ext}" for m, s in jobs for ext in ("npz","safetensors"))
        check(_members(z) == members, "unexpected ZIP contents")
        emb = z.read("embeddings.npz")
        check(_sha(emb) == meta["embeddings_sha256"], "embedding digest")
        vec, cosine = embedding_check(work/"raw", folder, emb)
        rows = data.load(folder, "validation", vec)
        val = run.batches(ds, rows, "cpu", False)
        fixed = np.concatenate([r["edges"] for r in rows])
        length = np.asarray([r["n"] for r in rows])
        maximum = dict(mass=0., propagation=0., replay=0.)
        learned_counts = {}
        for record in meta["fits"]:
            m, seed = record["mode"], record["seed"]
            name = f"{m}-{seed}"
            model = Ranker(384, m)
            check(record["parameters"] == sum(p.numel() for p in model.parameters()) and
                  record["epochs"] == len(record["losses"]) == 6 and
                  all(math.isfinite(x) for x in record["losses"]) and
                  math.isfinite(record["sender_delta_l2"]) and record["sender_delta_l2"] > 0, "fit")
            source = z.read("artifacts/"+name+".safetensors")
            blob = z.read("artifacts/"+name+".npz")
            check(_sha(source) == record["weights_sha256"] and
                  _sha(blob) == record["predictions_sha256"], "prediction or checkpoint digest")
            model.load_state_dict(load(source), strict=True)
            check(all(torch.isfinite(p).all() for p in model.parameters()), "invalid parameter")
            with np.load(BytesIO(blob), allow_pickle=False) as arrays:
                actual = {k:arrays[k] for k in arrays.files}
            check(np.array_equal(fixed, actual["edges"]) and
                  np.array_equal(length, actual["lengths"]), "graph mismatch")
            check(np.array_equal(actual[m], actual["scores"]), "active score mismatch")
            predicted, mass = forward_reference(actual["base"], fixed, actual["weights"], length)
            maximum["mass"] = max(maximum["mass"], mass)
            for key, expected in predicted.items():
                err = float(np.abs(actual[key]-expected).max())
                check(err < 5e-5, "propagation mismatch " + name + " " + key)
                maximum["propagation"] = max(maximum["propagation"], err)
            cpu = run.evaluate(model.eval(), val, rows)
            for key in ("base", "weights", *MODES):
                err = float(np.abs(actual[key]-cpu[key]).max())
                check(err < 2e-3, f"checkpoint mismatch {name} {key} {err}")
                maximum["replay"] = max(maximum["replay"], err)
            if m == "learned3":
                uniform = (fixed >= 0)/np.maximum(1, (fixed >= 0).sum(1, keepdims=True))
                moved = (np.abs(actual["weights"]-uniform).max(1) > .001)
                check(moved.any(), "sender degenerated to uniform")
                learned_counts[str(seed)] = int(moved.sum())
            print(ds, name, "verified", flush=True)
    return dict(dataset=ds, sha256=data.sha(path), manifest=meta, verified_checkpoints=20,
                edges_sha256=hashlib.sha256(fixed.astype("<i4").tobytes()).hexdigest(),
                maximum_error=maximum, minimum_encoder_cosine=cosine, encoder_samples=16,
                nonuniform_rows=learned_counts, candidates=int(length.sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    reports = [verify(args.runs/f"TAN-h5-{d}.zip", d, args.work) for d in data.DATASETS]
    calls = reports[0]["manifest"]["gpu_calls"]
    check(calls == reports[1]["manifest"]["gpu_calls"], "allocation disagreement")
    check([tuple(j) for c in calls for j in c["jobs"]] == run.JOBS, "incomplete call log")
    result = dict(datasets=reports, calls=len(calls), seconds=sum(x["seconds"] for x in calls))
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    print("Verified both archives", result["calls"], result["seconds"])
