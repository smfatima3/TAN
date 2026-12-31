"""H11 global and question-level temperature controls for the H10 ranker.

Use one fresh work directory per benchmark. Use the original H10 data and encoders.
All GPU stages resume only at complete model or encoding block boundaries.
"""
import argparse
import json
import math
from pathlib import Path
import random
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from safetensors.torch import save_file

import h3_run as br
import h5_run as prev
import h5_data as data
import h9_run as old
import h9_encoder as enc
import h11_model as model


ARMS = ("global", "question")
ENCODERS = ("mini", "bge")
JOBS = [(e, a, s) for e in ENCODERS for s in br.SEEDS for a in ARMS]
SOURCE = old.SOURCE + ("h10_model.py", "h10_run.py", "h10_data.py", "h10_reader.py", "h11_model.py", "h11_run.py")


EXPECTED = {
    "wiki": {
        "train": {
            "questions": 10000,
            "candidates": 100000,
            "types": {
                "comparison": 8864,
                "compositional": 1060,
                "inference": 76
            },
            "ids_sha256": "893f869df5e070a742eb83bd8274c137ee8631a8548549be2b6f6e47b294014b"
        },
        "test": {
            "questions": 2500,
            "candidates": 25000,
            "types": {
                "comparison": 713,
                "inference": 390,
                "compositional": 1397
            },
            "ids_sha256": "d0e4e11e35e37c9810fe3a874ef07de227aa85cb1c68c1b65d463433a13944a1"
        },
        "train_graph": {
            "questions": 10000,
            "candidates": 100000,
            "input_sha256": "5ec9f40b71e1c362d92bd178d22f31880724a5153e1f43f658d035467db8f525"
        },
        "holdout_graph": {
            "questions": 2500,
            "candidates": 25000,
            "input_sha256": "548295465cc3ae2ae42153400425b2982653d6d4af4edab4725f0354d766e85a"
        }
    },
    "hotpot": {
        "train": {
            "questions": 20000,
            "candidates": 199648,
            "trivial_at_four": 19,
            "input_sha256": "b241298eca9045612ab37eedb7c4ed550f7097e39064bc1d22b27faee59b3855",
            "labels_sha256": "112081e3f74d56ffa03b6a5573abd70794e1a82236b69e36dbafe2631399a6d7",
            "clusters": 19999
        },
        "holdout": {
            "questions": 10000,
            "candidates": 99776,
            "trivial_at_four": 11,
            "input_sha256": "a5a23e043c9881611dc45861cadcf226ea969c93f4563f0a64ad565d9032bc6b",
            "labels_sha256": "3a5c4a6408f87f1044952fc5a6bbe558631507e4a9829b14184d14cfb8bf4fad",
            "clusters": 10000
        }
    }
}


def configure():
    old.configure()
    # Use the H9 BGE implementation, without the unrelated MS MARCO branch.
    enc.MODELS = {"bge": enc.MODELS["bge"]}


def prepare(root, ds):
    """H10 preprocessing, including a check on the archived split and inputs."""
    import h10_run
    configure()
    h10_run.prepare(root, ds)
    ready = data.read(root/"ready.json")
    if ready["jobs"] not in (list(map(list, JOBS)), list(map(list, h10_run.JOBS))):
        raise ValueError("Unexpected prior study")
    if (root/"checkpoints").exists():
        prior = {p.stem for p in (root/"checkpoints").glob("*")}
        if prior - {old.name(*job) for job in JOBS}:
            raise ValueError("Use an empty H11 working directory")
    actual = {name:data.sha(Path(__file__).with_name(name)) for name in SOURCE}
    if ready["source"] != {k:actual[k] for k in ready["source"]}:
        raise ValueError("Run source changed")
    split = data.read(root/"split.json")
    for key, value in EXPECTED[ds].items():
        if split.get(key) != value:
            raise ValueError("Mismatched H10 data or ordering in "+key)
    ready.update(source=actual, jobs=JOBS, protocol="H11")
    br.write_json(root/"ready.json", ready)


def fit_one(batches, arm, seed, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = model.ranker(384, arm).to(device)
    initial = [p.detach().clone() for p in net.sender.parameters()]
    opt = torch.optim.AdamW(net.parameters(), lr=br.LR, weight_decay=.01,
                            fused=True if str(device).startswith("cuda") else None)
    history = []
    path = []
    for _ in range(br.EPOCHS):
        total = torch.zeros((), device=device)
        count = 0
        for ids, inputs, y, aux, groups, edge_aux in rng.sample(batches, len(batches)):
            opt.zero_grad(set_to_none=True)
            value = prev.loss("hotpot", net(*inputs), y, aux, groups, edge_aux)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            total += value.detach()*len(ids)
            count += len(ids)
        history.append(float(total)/count)
        with torch.no_grad():
            if arm == "global":
                path.append(float(torch.exp(math.log(4.)*torch.tanh(net.log_scale))))
            else:
                path.append([float(net.temp_head.bias), float(net.temp_head.weight.norm())])
    change = float(sum((p.detach()-v).square().sum() for p, v in zip(net.sender.parameters(), initial)).sqrt())
    if not np.isfinite(history).all() or not math.isfinite(change) or change <= 0:
        raise ValueError("Invalid training")
    head = net.log_scale if arm == "global" else net.temp_head.weight
    if not head.detach().abs().sum().item() > 0:
        raise ValueError("Untrained temperature")
    net.epoch_head = path
    return net.eval(), history, change


def pending(root):
    return [j for j in JOBS if not (root/"checkpoints"/(old.name(*j)+".json")).exists()]


def train(root, job, train_batches, val, device):
    e, arm, seed = job
    dest = root/"checkpoints"/old.name(*job)
    start = time.monotonic()
    net, history, change = fit_one(train_batches, arm, seed, device)
    stop = time.monotonic()
    with torch.inference_mode():
        log_t = []
        for _, inputs, *_ in train_batches:
            tau = net(*inputs)["temperature"]
            mask = inputs[3]
            log_t.append(tau.double().log().sum(1) / mask.sum(1))
        gmean = float(torch.cat(log_t).mean().exp())
    scores = old.predict(net, val, data.read(root/"ready.json")["questions"])
    save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},
              str(dest.with_suffix(".safetensors")))
    np.save(dest.with_suffix(".npy"), scores)
    br.write_json(dest.with_suffix(".json"), dict(encoder=e, arm=arm, seed=seed,
        train_geometric_tau=gmean, epoch_head=net.epoch_head,
        losses=history, sender_change=change, parameters=sum(p.numel() for p in net.parameters()),
        training_seconds=stop-start, eval_save_seconds=time.monotonic()-stop,
        checkpoint=data.sha(dest.with_suffix(".safetensors")), scores=data.sha(dest.with_suffix(".npy"))))


def run_slice(root, device, seconds=90, qa=False):
    configure()
    start = time.monotonic()
    if data.read(root/"ready.json").get("protocol") != "H11":
        raise ValueError("Incomplete H11 preparation")
    deadline = start + seconds
    done = []
    if qa:
        import h10_reader as reader
        if pending(root) or not (root/"packed.json").exists():
            raise ValueError("Prepare reader first")
        if reader.encode(root, device, deadline):
            done.append("reader")
    else:
        if not (root/"mini.npy").exists():
            data.encode(root, device, deadline)
            if all(p.exists() for _, p in data.blocks(root)):
                np.save(root/"mini.npy", data.vector_table(root/"mini"))
        if time.monotonic() < deadline and enc.encode(root, device, deadline):
            current = None
            for job in pending(root):
                if time.monotonic() > deadline-9:
                    break
                if job[0] != current:
                    current = job[0]
                    v = np.load(root/(current+".npy"))
                    train_batches = prev.batches("hotpot", data.load(root, "train", v), device, True)
                    val = prev.batches("hotpot", data.load(root, "holdout", v), device, False)
                    del v
                if time.monotonic() > deadline-8:
                    break
                train(root, job, train_batches, val, device)
                done.append(old.name(*job))
                print("Saved", done[-1], flush=True)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return dict(device=torch.cuda.get_device_name() if str(device).startswith("cuda") else "cpu",
                seconds=time.monotonic()-start, completed=done, reader=qa)


def retrieve(root):
    if pending(root):
        raise ValueError("Missing trained models")
    with np.load(root/"targets.npz") as arrays:
        scores = dict(arrays)
    scores["seeds"] = np.array(br.SEEDS)
    for e in ENCODERS:
        for a in ARMS:
            scores[e+"_"+a] = np.stack([np.load(root/"checkpoints"/(old.name(e, a, s)+".npy"))
                                         for s in br.SEEDS])
    return scores


def reader_indices(scores, labels):
    """Convert label-blind content-hash ordering back to original paragraph offsets."""
    live = np.arange(10) < scores["lengths"][:, None]
    order = np.full(live.shape, -1, int)
    for i, row in enumerate(labels):
        if sorted(row["order"]) != list(range(int(live[i].sum()))):
            raise ValueError("Bad permutation")
        order[i, :len(row["order"])] = row["order"]
    arms = [scores[e+"_"+a][i] for e in ENCODERS for i in range(len(br.SEEDS)) for a in ARMS]
    # Last arm is diagnostic only. Gold passages are in content-hash order.
    table = np.stack([*arms, scores["trees"], scores["y"].astype(float)])
    idx = np.argsort(-np.where(live, table, -np.inf), axis=2, kind="stable")[..., :2]
    out = np.take_along_axis(order[None], idx, axis=2)
    if np.any(out < 0) or not np.take_along_axis(scores["y"], idx[-1], axis=1).all():
        raise ValueError("Reader ordering or gold error")
    return out


def pack(root):
    import h10_reader as reader
    if (root/"packed.json").exists():
        return
    start = time.monotonic()
    pairs = reader_indices(retrieve(root), data.read(root/"holdout.json"))
    reader.prepare(root)
    reader.pack(root, data.read(root/"qa-input.json"), pairs)
    br.write_json(root/"packed.json", dict(seconds=time.monotonic()-start,
                  shape=list(pairs.shape), unique=sum(len(np.unique(t, axis=0)) for t in pairs.transpose(1,0,2))))


REUSE = {
    "wiki": {
        "vectors.npz": "4cf16fe47bf0ba1943f0a92a9e7002110a10457de4d4d53959bc5b157f96b465"
    },
    "hotpot": {
        "vectors.npz": "1f92d591f9ae786c117010d437cd45760300e7dbdcea497a087bf22f4c8f948e"
    }
}


def export(root, folder, partial=False, compact=False):
    scores = retrieve(root)
    files = ["scores.npz", "calls.json", "split.json", "encoders.json",
             "ready.json", "holdout.npz", "holdout.json"]
    if not partial:
        import h10_reader as reader
        if reader.remaining(root):
            raise ValueError("Incomplete reader evaluation")
        scores["qa"] = reader.score(root)
        with np.load(root/"reader.npz") as info:
            scores["yesno"] = info["yesno"].astype(bool)
        if scores["qa"].shape != (len(JOBS)+2, len(scores["y"]), 2):
            raise ValueError("Invalid reader layout")
        files.extend(["reader.npz", "reader.json", "packed.json"])
    np.savez_compressed(root/"scores.npz", **scores)
    folder.mkdir(exist_ok=True, parents=True)
    ds = data.read(root/"ready.json")["dataset"]
    out = folder/("TAN-h11-"+ds+("-retrieval" if partial else "")+".zip")
    with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=2) as z:
        for f in files:
            z.write(root/f, f)
        for f in sorted((root/"checkpoints").glob("*")):
            if f.suffix in (".safetensors", ".json", ".npy"):
                z.write(f, "checkpoints/"+f.name)
        # Compact numeric vectors. No raw text or training-only vectors.
        with np.load(root/"holdout.npz") as val:
            ids = np.unique(np.r_[val["qi"], val["pi"]])
        np.savez(root/"vectors.npz", ids=ids, **{k:np.load(root/(k+".npy"), mmap_mode="r")[ids] for k in ENCODERS})
        # Omit a byte-identical copy in the compact private Space export.
        # Rehydrate from the H10 export only after verifying the digest.
        ref = REUSE[ds]
        for f in ("vectors.npz",):
            if not compact or data.sha(root/f) != ref[f]:
                z.write(root/f, f)
            else:
                z.writestr("reuse.json", json.dumps({f:ref[f]}))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--dataset", choices=("wiki", "hotpot"), required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.work/args.dataset
    prepare(root, args.dataset)
    while pending(root):
        prev.record(root, run_slice(root, args.device, 36000))
    pack(root)
    import h10_reader as reader
    while reader.remaining(root):
        prev.record(root, run_slice(root, args.device, 36000, True))
    print(export(root, args.work/"exports"))
