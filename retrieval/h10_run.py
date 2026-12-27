"""Order-constrained routing, disjoint evidence pools and frozen-reader utility.

Use one fresh work directory per benchmark. See results/retrieval/strength.
All GPU stages resume only at complete model or encoding block boundaries.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from safetensors.torch import save_file

import h3_run as br
import h5_run as prev
import h5_data as data
import h6_hotpot as hp
import h9_run as old
import h9_data as sample
import h9_encoder as enc
import h10_model as model
import contextual as ctx
import tree_control as tree


ARMS = ("tan", "weighted", "temperature")
ENCODERS = ("mini", "bge")
JOBS = [(e, a, s) for e in ENCODERS for s in br.SEEDS for a in ARMS]
SOURCE = old.SOURCE + ("h10_model.py", "h10_run.py", "h10_data.py", "h10_reader.py")


def configure():
    old.configure()
    # Use the H9 BGE implementation, without the unrelated MS MARCO branch.
    enc.MODELS = {"bge": enc.MODELS["bge"]}


def canonical(item):
    return dict(id=item["_id"], question=item["question"],
                context=dict(title=[t for t, _ in item["context"]],
                             sentences=[s for _, s in item["context"]]),
                supporting_facts=dict(title=[t for t, _ in item["supporting_facts"]]))


def wiki(root):
    import h10_data
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    train, test, info = h10_data.load(root/"raw")
    index, groups, features = {}, {}, {}
    for split, rows in (("train", train), ("holdout", test)):
        group, fields = [], []
        digest = hashlib.sha256()
        for i, item in enumerate(rows):
            ex = canonical(item)
            row = hp.row_for(ex, i, lambda t: index.setdefault(t, len(index)))
            titles, bodies, passages = sample.aligned(ex, row, index)
            fields.append(tree.features(ex["question"], titles, bodies))
            digest.update(json.dumps([ex["question"], passages], ensure_ascii=False).encode()+b"\n")
            group.append(row)
        groups[split] = group
        features[split] = np.concatenate(fields)
        info[split+"_graph"] = dict(questions=len(group), candidates=len(features[split]),
                                    input_sha256=digest.hexdigest())
    with threadpool_limits(limits=1):
        clf = HistGradientBoostingClassifier(**sample.TREE_OPTIONS)
        clf.fit(features["train"], np.concatenate([r["y"] for r in groups["train"]]).astype(bool))
        logits = clf.decision_function(features["holdout"])
    rows = groups["holdout"]
    clean, info["holdout_vs_train"] = sample.overlap(rows, {i for r in groups["train"] for i in r["pi"]})
    lengths = np.array([len(r["pi"]) for r in rows], dtype=int)
    mask = np.arange(10) < lengths[:, None]
    cluster = np.unique([r["cluster"] for r in rows], return_inverse=True)[1].reshape(-1)
    trees = np.zeros(mask.shape)
    y = np.zeros_like(mask)
    y[mask] = np.concatenate([r["y"] for r in rows])
    trees[mask] = logits
    if not clean.all() or not np.isfinite(logits).all() or not np.all(y.sum(1) == 2):
        raise ValueError("Unexpected repeat, tree or support labels")
    np.savez_compressed(root/"targets.npz", lengths=lengths, y=y, cluster=cluster, clean=clean, trees=trees)
    br.write_json(root/"split.json", info)
    return list(index), groups, test


def hotpot(root):
    import pyarrow.parquet as pq
    texts, groups = sample.prepare(root)
    selected = {r["qid"] for r in groups["holdout"]}
    answers = {}
    for name in hp.FILES:
        if not name.startswith("train-"):
            continue
        for b in pq.ParquetFile(root/"raw"/name).iter_batches(batch_size=1024, columns=["id", "answer"]):
            for item in b.to_pylist():
                if item["id"] in selected:
                    answers[item["id"]] = item["answer"]
    test = []
    for item in hp.stream(root/"raw", "train", selected):
        if item["id"] != groups["holdout"][len(test)]["qid"]:
            raise ValueError("Holdout order changed")
        c = item["context"]
        test.append(dict(_id=item["id"], question=item["question"], answer=answers[item["id"]],
                         context=list(zip(c["title"], c["sentences"]))))
    return texts, groups, test


def mini_inputs(root, texts):
    from huggingface_hub import hf_hub_download
    folder = root/"mini"
    folder.mkdir(exist_ok=True)
    for name in ("model.safetensors", "tokenizer.json"):
        dst = root/"raw"/name
        shutil.copyfile(hf_hub_download(ctx.ENCODER, name, revision=ctx.REVISION), dst)
        if data.sha(dst) != ctx.WEIGHTS[name]:
            raise ValueError("MiniLM mismatch")
    tok = data.tokenizers.Tokenizer.from_file(str(root/"raw/tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    ids = [np.asarray(t.ids, np.int32) for i in range(0, len(texts), 512)
           for t in tok.encode_batch(texts[i:i+512])]
    order = np.argsort([len(x) for x in ids], kind="stable")
    np.save(folder/"order.npy", order)
    for off in range(0, len(ids), data.BLOCK):
        block = [ids[j] for j in order[off:off+data.BLOCK]]
        x = np.zeros((len(block), len(block[-1])), np.int32)
        for j, tokens in enumerate(block):
            x[j, :len(tokens)] = tokens
        np.save(folder/f"tokens-{off}.npy", x)
    br.write_json(folder/"ready.json", dict(texts=len(texts)))


def prepare(root, ds):
    configure()
    root.mkdir(exist_ok=True, parents=True)
    (root/"checkpoints").mkdir(exist_ok=True)
    (root/"raw").mkdir(exist_ok=True)
    if (root/"ready.json").exists():
        if data.read(root/"ready.json")["dataset"] != ds:
            raise ValueError("Wrong work folder")
        return
    start = time.monotonic()
    texts, groups, test = {"hotpot": hotpot, "wiki": wiki}[ds](root)
    if len(test) != len(groups["holdout"]) or not len(test):
        raise ValueError("Missing test questions")
    for r, x in zip(groups["holdout"], test):
        if x["_id"] != r["qid"] or x["question"] != texts[r["qi"]]:
            raise ValueError("Reader input mismatch")
        for i, raw in enumerate(r["order"]):
            t, ss = x["context"][raw]
            if (t+"\n"+" ".join(s.strip() for s in ss).strip()).strip() != texts[r["pi"][i]]:
                raise ValueError("Reader context mismatch")
    br.write_json(root/"qa-input.json", test)
    old.save_rows(root, groups)
    mini_inputs(root, texts)
    enc.prepare(root, texts, groups)
    br.write_json(root/"ready.json", dict(dataset=ds, questions=len(test), train=len(groups["train"]),
                  cpu_seconds=time.monotonic()-start, mini=ctx.ENCODER, revision=ctx.REVISION,
                  source={name:data.sha(Path(__file__).with_name(name)) for name in SOURCE},
                  torch=str(torch.__version__), seeds=br.SEEDS, jobs=JOBS))


def fit_one(batches, arm, seed, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = model.ranker(384, arm).to(device)
    initial = [p.detach().clone() for p in net.sender.parameters()]
    opt = torch.optim.AdamW(net.parameters(), lr=br.LR, weight_decay=.01,
                            fused=True if str(device).startswith("cuda") else None)
    history = []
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
    change = float(sum((p.detach()-v).square().sum() for p, v in zip(net.sender.parameters(), initial)).sqrt())
    if not np.isfinite(history).all() or not math.isfinite(change) or change <= 0:
        raise ValueError("Invalid training")
    if arm == "temperature" and not net.temp_head.weight.detach().abs().sum().item() > 0:
        raise ValueError("Untrained temperature")
    return net.eval(), history, change


def pending(root):
    return [j for j in JOBS if not (root/"checkpoints"/(old.name(*j)+".json")).exists()]


def train(root, job, train_batches, val, device):
    e, arm, seed = job
    dest = root/"checkpoints"/old.name(*job)
    start = time.monotonic()
    net, history, change = fit_one(train_batches, arm, seed, device)
    stop = time.monotonic()
    scores = old.predict(net, val, data.read(root/"ready.json")["questions"])
    save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},
              str(dest.with_suffix(".safetensors")))
    np.save(dest.with_suffix(".npy"), scores)
    br.write_json(dest.with_suffix(".json"), dict(encoder=e, arm=arm, seed=seed,
        losses=history, sender_change=change, parameters=sum(p.numel() for p in net.parameters()),
        training_seconds=stop-start, eval_save_seconds=time.monotonic()-stop,
        checkpoint=data.sha(dest.with_suffix(".safetensors")), scores=data.sha(dest.with_suffix(".npy"))))


def run_slice(root, device, seconds=90, qa=False):
    configure()
    start = time.monotonic()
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


def export(root, folder, partial=False):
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
    out = folder/("TAN-h10-"+ds+("-retrieval" if partial else "")+".zip")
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
        z.write(root/"vectors.npz", "vectors.npz")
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
