"""Check an H6 ZeroGPU export against the local source and both H5 releases.

python retrieval/verify_h6.py --archive runs/TAN-h6-40.zip --runs runs --out audit.json

The default replays every H6 checkpoint on every validation example using CPU.
--joint-sample N only shortens the expensive joint search, never the digest or
alignment checks. No archived code, pickle, downloads, or training are used.
Hardware and timing checks validate recorded measurements, not the GPU itself.
"""
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
from zipfile import ZipFile

import numpy as np
from safetensors.torch import load
import torch

import h6_run as h6


SEEDS = [42, 73, 101, 151, 211]
BUDGETS = {"musique": 4, "qasper": 3, "hotpot": 4}
MODES = {"musique": ("destination", "lexical"), "qasper": ("destination", "lexical"),
         "hotpot": ("learned1", "equal1", "destination")}
JOBS = [(d, m, s) for d in MODES for s in SEEDS for m in MODES[d]]
JOBS += [("musique", "setce", s) for s in SEEDS]
PARAMETERS = {"learned1": 29505, "equal1": 29505, "destination": 29509,
              "lexical": 29505, "setce": 27649}
H5 = {"musique": "33acb19a83b835a99b7275d1e07b33df33fa56ca745560adde1d7e4cd6af7d6d",
      "qasper": "90b26c3e0cc86d04464d01a7d1ea03d3456d2d828bfbc3d457d741b151693134"}
# Independently computed from the pinned raw titles, sentences and support annotations.
HOTPOT = {
    "validation": (7405, 73700, "c996c39156bb277344737494f8037e4152f52c9bd6a80147cf190db4c8fb7331",
                   "4c53dd1833ff505ba984e65eba431f5d3d605c7133b368331896c49f5d43470f"),
    "train": (20000, 199648, "b241298eca9045612ab37eedb7c4ed550f7097e39064bc1d22b27faee59b3855",
              "112081e3f74d56ffa03b6a5573abd70794e1a82236b69e36dbafe2631399a6d7"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def arrays(raw):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate NPZ member")
        out = {k: z[k] for k in z.files}
    require(all(np.isfinite(a).all() for a in out.values()), "nonfinite NPZ field")
    return out


def compare(x, y, name, tol=2e-3):
    require(x.shape == y.shape, name + " shape")
    err = float(np.abs(x-y).max())
    require(err < tol, f"{name} error {err} exceeds {tol}")
    return err


def sources(record, paths):
    expected = {p: sha(Path(__file__).with_name(p).read_bytes().replace(b"\r\n", b"\n"))
                for p in paths}
    require(record == expected, "source mismatch " + str(sorted(
        k for k in set(expected) | set(record) if expected.get(k) != record.get(k))))


def manifest(z, partial=False):
    m = json.loads(z.read("manifest.json"))
    sources(m["source"], h6.SOURCE)
    require(m["encoder"] == h6.data.ctx.ENCODER and m["encoder_revision"] == h6.data.ctx.REVISION
            and m["token_limit"] == 256 and m["lr"] == .002, "encoder or learning rate")
    require({d: e["budget"] for d, e in m["datasets"].items()} == BUDGETS, "dataset budget")
    require(m["seeds"] == SEEDS and list(map(tuple, m["schedule"])) == JOBS, "schedule")
    jobs = [(r["dataset"], r["mode"], r["seed"]) for r in m["fits"]]
    require(jobs and jobs == JOBS[:len(jobs)] and (partial or jobs == JOBS), "incomplete fit grid")
    expected = {"manifest.json"} | {f"{d}/{n}" for d in MODES for n in ("labels.json", "replay.npz")}
    expected.update(f"{d}/{mode}-{s}.{ext}" for d, mode, s in jobs for ext in ("safetensors", "npz"))
    require(len(z.namelist()) == len(expected) and set(z.namelist()) == expected, "ZIP members")
    calls = m["calls"]
    require(calls and m["torch"] and m["numpy"], "missing runtime log")
    for call in calls:
        require("nvidia" in call["hardware"].lower() and math.isfinite(call["seconds"])
                and call["seconds"] > 0 and call["remaining_blocks"] >= 0
                and (not call["jobs"] or call["remaining_blocks"] == 0), "GPU call metadata")
    require([tuple(j) for call in calls for j in call["jobs"]] == jobs, "allocation job log")
    return m


def check_benchmark(b, val):
    mask = val[0][1][3][:32]
    times = b["samples_ms"]
    require(b["device"].startswith("cuda") and b["queries"] == len(mask)
            and b["padded_width"] == mask.shape[1] and b["candidates"] == int(mask.sum())
            and b["warmup"] == 3 and b["repeats"] == len(times) == 10
            and all(math.isfinite(t) and t > 0 for t in times)
            and math.isclose(b["median_ms"], statistics.median(times), rel_tol=1e-10)
            and isinstance(b["peak_extra_bytes"], int) and b["peak_extra_bytes"] > 0,
            "invalid GPU timing or memory metadata")


def rows_from_replay(labels, a):
    """Rebuild H5 scalar and edge features directly from the sparse embedding index."""
    ids, vec = a["ids"], a["vectors"]
    n = np.asarray([r["n"] for r in labels])
    total = int(n.sum())
    require(np.array_equal(a["lengths"], n) and n.min() >= 2
            and a["pi"].shape == (total,) and a["qi"].shape == n.shape
            and a["base"].shape == (total, 10) and a["edges"].shape == (total, 6)
            and a["attributes"].shape == (total, 6, 12), "invalid replay dimensions")
    require(np.array_equal(ids, np.unique(np.r_[a["pi"], a["qi"]])) and ids.min() >= 0
            and vec.shape == (len(ids), 384) and vec.dtype == np.float32
            and np.allclose(np.linalg.norm(vec, axis=1), 1., atol=.001), "embedding index")
    require(len({r["qid"] for r in labels}) == len(labels), "duplicate validation IDs")
    require(np.isin(a["y"], [0, 1]).all() and a["y"].shape == (total,), "invalid labels")
    rows = []
    pi, qi = np.searchsorted(ids, a["pi"]), np.searchsorted(ids, a["qi"])
    for i, (r, start) in enumerate(zip(labels, n.cumsum()-n)):
        sl = slice(start, start+r["n"])
        y, edges = a["y"][sl], a["edges"][sl]
        require(np.flatnonzero(y).tolist() == r["gold"] and r["gold"]
                and sorted(r["order"]) == list(range(len(y))), "label or order mismatch")
        p, q = vec[pi[sl]], vec[qi[i]]
        cos = p @ q
        x = np.column_stack((a["base"][sl], cos, cos-cos.mean()))
        f = a["attributes"][sl].copy()
        f[..., 11] = np.where(edges >= 0, np.einsum("id,ijd->ij", p, p[edges.clip(min=0)]), 0.)
        rows.append(dict(r, p=p, q=q, x=x, attributes=f, edges=edges, topic=a["topic"][sl], y=y))
    return rows


def original(path, ds, info, raw_labels, a):
    """Check every prior prediction's order and graph, plus TAN-1 checkpoint identities."""
    require(h6.data.sha(path) == H5[ds], ds + " H5 archive checksum")
    with ZipFile(path) as z:
        m = json.loads(z.read("manifest.json"))
        sources(m["source"], h6.prev.SOURCE)
        require(m["dataset"] == ds and m["budget"] == BUDGETS[ds] and m["data"] == info
                and m["encoder_revision"] == h6.data.ctx.REVISION
                and m["token_limit"] == 256 and z.read("labels.json") == raw_labels,
                ds + " H5 population or encoding changed")
        emb = z.read("embeddings.npz")
        require(sha(emb) == m["embeddings_sha256"], "H5 embedding checksum")
        ref = arrays(emb)
        require(np.array_equal(a["ids"], ref["ids"]), "H5 vector IDs changed")
        err = compare(a["vectors"], ref["vectors"], "H5 embeddings", 5e-4)
        checksums = {}
        for r in m["fits"]:
            name = "artifacts/{}-{}".format(r["mode"], r["seed"])
            p = z.read(name+".npz")
            require(sha(p) == r["predictions_sha256"]
                    and sha(z.read(name+".safetensors")) == r["weights_sha256"], name + " H5 checksum")
            with np.load(BytesIO(p), allow_pickle=False) as npz:
                require(np.array_equal(a["lengths"], npz["lengths"])
                        and np.array_equal(a["edges"], npz["edges"])
                        and np.array_equal(npz["scores"], npz[r["mode"]]), name + " H5 graph or order")
            if r["mode"] == "learned1":
                checksums[r["seed"]] = r["weights_sha256"]
        require(len(m["fits"]) == 20 and sorted(checksums) == SEEDS, "H5 grid")
    return checksums, dict(archive_sha256=H5[ds], aligned_predictions=20,
                           max_embedding_error=err, identical_labels=True, identical_graph=True)


def independent_transfer(model, mode, out, rows):
    """Recompute P and one-step incoming mass without the production transfer code."""
    n, edges, prob = out["lengths"], out["edges"], out["weights"]
    base = out["base"].astype(np.float64)
    start = n.cumsum()-n
    offset, size = np.repeat(start, n), np.repeat(n, n)
    live = edges >= 0
    require(prob.shape == edges.shape == (len(size), 6)
            and (edges >= -1).all() and (edges < size[:, None]).all()
            and (live.sum(1) == np.minimum(size-1, 6)).all(), "invalid graph degree")
    dest = np.where(live, offset[:, None]+edges, 0)
    sorted_edges = np.sort(edges, axis=1)
    require(not ((dest == np.arange(len(size))[:, None]) & live).any()
            and not ((np.diff(sorted_edges, axis=1) == 0) & (sorted_edges[:, 1:] >= 0)).any(),
            "self or duplicate edge")
    require((prob[~live] == 0.).all() and (prob[live] > 0.).all()
            and np.allclose(prob.sum(1), 1., rtol=0., atol=1e-6), "invalid routing probabilities")
    result = {}
    if mode != "learned1":
        if mode == "lexical":
            attrs = np.concatenate([r["attributes"][:, :, :7] for r in rows])
            logits = attrs @ np.array([2., 2., 1., 1., 1., 1., .25])
        elif mode == "destination":
            x = np.concatenate([r["x"] for r in rows])
            relative = np.clip(base-np.repeat(np.maximum.reduceat(base, start), n), -8., 0.)/4.
            # A single utility per destination, before row-specific normalization.
            inputs = torch.from_numpy(np.column_stack((x, relative)).astype(np.float32))
            v = model.sender(inputs).squeeze(1).double().numpy()
            logits = (3.*np.tanh(v/3.))[dest]
        else:
            require(mode == "equal1", "unsupported routing")
            logits = np.zeros_like(prob, np.float64)
        expected = np.where(live, np.exp(logits), 0.)
        expected /= expected.sum(1, keepdims=True)
        result["routing_error"] = compare(prob, expected, mode+" routing", 5e-5)
    seed = np.exp(base-np.repeat(np.maximum.reduceat(base, start), n))
    seed /= np.repeat(np.add.reduceat(seed, start), n)
    mass = np.bincount(dest.ravel(), (prob * seed[:, None]).ravel(), minlength=len(size))
    result["mass_error"] = compare(np.add.reduceat(mass, start), np.ones(len(n)), "mass", 2e-6)
    result["transfer_error"] = compare(out["scores"], base+np.log1p(size*mass), "transfer", 5e-5)
    return result


def joint_replay(model, rows, val, out, sample):
    """Replay all singletons, with optional sampling only for the exhaustive search."""
    n = out["lengths"]
    start = n.cumsum()-n
    k = 4
    indices = np.linspace(0, len(n)-1, min(len(n), sample or len(n)), dtype=int)
    selected = set(indices.tolist())
    singleton_error = gap = 0.
    orders_changed = sets_changed = 0
    for ids, inputs, *_ in val:
        x, q, p, mask = inputs[:4]
        singleton = model(x, q, p, mask)[0].numpy()
        active = [j for j, i in enumerate(ids) if i in selected]
        if active:
            ranks = h6.joint.search(model, *(t[active] for t in inputs[:4]))[0].numpy()
            slot = {j: ix for ix, j in enumerate(active)}
        for j, i in enumerate(ids):
            sl = slice(start[i], start[i]+n[i])
            scores, logits = out["scores"][sl], out["singletons"][sl]
            require(np.array_equal(np.sort(-scores), np.arange(n[i])), "invalid joint ranks")
            orig = np.argsort(-scores)
            for block in (orig[:k], orig[k:]):
                require(np.array_equal(block, block[np.lexsort((block, -logits[block]))]),
                        "incorrect within-set ordering")
            err = compare(logits, singleton[j, :n[i]], "singleton replay")
            singleton_error = max(err, singleton_error)
            if i not in selected:
                continue
            replay = np.argsort(-ranks[slot[j], :n[i]])
            if np.array_equal(orig, replay):
                continue
            orders_changed += 1
            if set(orig[:k]) == set(replay[:k]):
                continue
            # GPU/CPU floating point may flip an almost tied selection. Measure
            # both sets under the same CPU model and expose every change.
            sets_changed += 1
            cache = model(*(t[j:j+1] for t in inputs[:4]))
            pair = torch.from_numpy(np.sort([orig[:k], replay[:k]], axis=1))[None]
            score = model.score(cache, pair)[0]
            diff = float((score[1]-score[0]).abs())
            require(diff < 2e-4, f"joint winner mismatch on question {i}, gap {diff}")
            gap = max(gap, diff)
    return dict(questions_searched=len(indices), max_singleton_error=singleton_error,
                rank_orders_changed=orders_changed, selected_sets_changed=sets_changed,
                max_changed_set_score_gap=gap)


@torch.inference_mode()
def replay(z, r, rows, val, checksums, sample):
    ds, mode, s = r["dataset"], r["mode"], r["seed"]
    name = f"{ds}/{mode}-{s}"
    model = h6.joint.SetScorer(384) if mode == "setce" else h6.ranker(384, mode)
    model.eval()
    require(r["parameters"] == PARAMETERS[mode] == sum(p.numel() for p in model.parameters())
            and r["epochs"] == len(r["losses"]) == 6
            and all(math.isfinite(t) and t > 0 for t in r["losses"] + [r["fit_seconds"], r["eval_seconds"]]),
            name+" training record")
    check_benchmark(r["benchmark"], val)
    if ds == "musique" and mode == "destination":
        require(r["tan1_sha256"] == checksums[s], "TAN-1 timing checkpoint")
        check_benchmark(r["tan1_benchmark"], val)
    weights, blob = z.read(name+".safetensors"), z.read(name+".npz")
    require(r["weights_sha256"] == sha(weights) and r["predictions_sha256"] == sha(blob),
            name+" artifact digest")
    model.load_state_dict(load(weights), strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), name+" checkpoint")
    out = arrays(blob)
    n = np.array([row["n"] for row in rows])
    require(np.array_equal(n, out["lengths"]) and out["scores"].shape == (int(n.sum()),),
            name+" prediction alignment")
    report = dict(dataset=ds, mode=mode, seed=s, parameters=r["parameters"],
                  validation_questions=len(n), weights_sha256=sha(weights), predictions_sha256=sha(blob))
    if mode == "setce":
        require(r["listwise_warmup_epochs"] == 1 and r["budget"] == 4
                and r["margin"] == .5 and r["adjacent"] == .2 and r["lr"] == .002
                and r["features"] == 12 and not r["encoder_trainable"] and r["token_limit"] == 256
                and r["valid_sets"] == sum(math.comb(int(i), 4) for i in n), "joint configuration")
        report.update(joint_replay(model, rows, val, out, sample))
    else:
        require(r["sender_delta_l2"] > 0 and math.isfinite(r["sender_delta_l2"]), name+" sender")
        cpu = h6.evaluate(model, val, rows)
        require(np.array_equal(cpu["edges"], out["edges"]), name+" reader graph")
        report.update(independent_transfer(model, mode, out, rows))
        report["replay_errors"] = {k: compare(cpu[k], out[k], name+" "+k)
                                   for k in ("base", "weights", "scores")}
    return report


def verify(archive, runs, sample=0, partial=False):
    require(sample >= 0, "joint sample must be nonnegative")
    h6.configure()
    with ZipFile(archive) as z:
        m = manifest(z, partial)
        reports = []
        datasets = {}
        for ds in MODES:
            info = m["datasets"][ds]["info"]
            valid = info["validation"]
            labels_raw = z.read(ds+"/labels.json")
            raw = z.read(ds+"/replay.npz")
            a = arrays(raw)
            del raw
            labels = json.loads(labels_raw)
            require(valid["labels_sha256"] == sha(labels_raw)
                    and valid["questions"] == len(labels)
                    and valid["candidates"] == int(a["lengths"].sum()), ds+" dataset accounting")
            if ds == "hotpot":
                for split, identity in HOTPOT.items():
                    keys = ("questions", "candidates", "input_sha256", "labels_sha256")
                    require(tuple(info[split][k] for k in keys) == identity, "HotpotQA digest "+split)
                require(info["files"] == h6.hot.FILES and info["revision"] == h6.hot.REVISION
                        and info["sampling_salt"] == h6.hot.SALT and info["train"]["questions"] == 20000
                        and valid["questions"] == 7405 and valid["source_rows"] == 7405
                        and valid["clusters"] == len({r["cluster"] for r in labels})
                        and all(len(r["gold"]) == 2 and r["groups"] == [r["gold"]] for r in labels),
                        "HotpotQA population")
                checksums, summary = {}, {}
            else:
                checksums, summary = original(runs/f"TAN-h5-{ds}.zip", ds, info, labels_raw, a)
            rows = rows_from_replay(labels, a)
            datasets[ds] = dict(questions=len(rows), candidates=int(a["lengths"].sum()),
                                labels_sha256=sha(labels_raw), input_sha256=valid["input_sha256"],
                                graph_sha256=sha(a["edges"].astype("<i4").tobytes()), **summary)
            del a
            val = h6.prev.batches(ds, rows, "cpu", False)
            for fit in m["fits"]:
                if fit["dataset"] != ds:
                    continue
                require(fit["train_queries"] == info["train"]["questions"], "training count")
                rep = replay(z, fit, rows, val, checksums, sample)
                reports.append(rep)
                print(f"{len(reports)}/{len(m['fits'])}", ds, fit["mode"], fit["seed"],
                      "verified", flush=True)
            del rows, val
    return dict(archive_sha256=h6.data.sha(archive), source=m["source"], datasets=datasets,
                completed=len(reports), complete_grid=len(reports) == 40, joint_sample=sample or None,
                joint_sampling="equally spaced indices from first through last" if sample else "all",
                hardware=sorted({c["hardware"] for c in m["calls"]}), calls=len(m["calls"]),
                measured_seconds=sum(c["seconds"] for c in m["calls"]),
                versions={k: m[k] for k in ("torch", "numpy")}, fits=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="H6 archive file")
    parser.add_argument("--runs", type=Path, required=True, help="folder containing both H5 archives")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--joint-sample", type=int, default=0, help="0 = full search, default")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--allow-partial", action="store_true", help="accept a strict schedule prefix")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = verify(args.archive, args.runs, args.joint_sample, args.allow_partial)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    print("Verified", report["completed"], "checkpoints, joint sample:", args.joint_sample or "all")
