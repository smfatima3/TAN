"""Matched transfer controls and an out-of-development benchmark. Run with --work DIR."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file, load_file

import h3_run as br
import h5_data as data
import h5_model as h5
import h5_run as prev
import h6_hotpot as hot
import h6_setce as joint

ARMS = {"musique": ("destination", "lexical", "setce"),
        "qasper": ("destination", "lexical"),
        "hotpot": ("learned1", "equal1", "destination")}
JOBS = [(d, m, s) for d in ARMS for s in br.SEEDS for m in ARMS[d] if m != "setce"]
JOBS += [("musique", "setce", s) for s in br.SEEDS]
SOURCE = prev.SOURCE + ("h4_paraset.py", "h6_hotpot.py", "h6_setce.py", "h6_run.py")


def configure():
    br.BATCH["hotpot"], br.BUDGET["hotpot"] = 256, 4
    data.DATASETS = tuple(ARMS)


def affinity(f):
    """The unmodified lexical affinity used to build the graph, temperature one."""
    return 2*(f[..., 0]+f[..., 1])+f[..., 2]+f[..., 3]+f[..., 4]+f[..., 5]+.25*f[..., 6]


class Control(h5.Ranker):
    """One-step controls. Destination scores are shared across all incoming edges."""
    def __init__(self, dim, mode):
        if mode not in ("destination", "lexical"):
            raise ValueError(mode)
        super().__init__(dim, "learned1")
        self.variant = mode
        if mode == "destination":
            # 1,860 parameters vs 1,856. Same initialization of the reader.
            self.sender = nn.Sequential(nn.Linear(13, 57), nn.GELU(), nn.Linear(57, 18),
                                        nn.GELU(), nn.Linear(18, 1, bias=False))

    def forward(self, x, q, p, mask, topic, destinations, attributes):
        read = self.reader(x, q, p, mask, topic)
        base = read["logits"]
        b, n = mask.shape
        idx = destinations.clamp(0, n-1)
        batch = torch.arange(b, device=x.device)[:, None, None]
        live = ((destinations >= 0) & (destinations < n) & mask[..., None] & mask[batch, idx]
                & (idx != torch.arange(n, device=x.device)[None, :, None]))
        rel = (base.detach()-base.detach().amax(1, keepdim=True)).clamp(-8., 0.)/4.
        if self.variant == "destination":
            score = self.sender(torch.cat((x, rel[..., None]), -1)).squeeze(-1)
            raw = score[batch, idx]
        else:
            # Like Equal-1, retain the detached auxiliary head during training only.
            pair = read["pair_logits"].detach()
            dirs = torch.stack((pair.gather(2, idx)/4., pair.transpose(1, 2).gather(2, idx)/4.,
                                rel[..., None].expand_as(idx), rel[batch, idx]), -1)
            features = torch.cat((attributes, x[:, :, None].expand(-1, -1, h5.WIDTH, -1),
                                  x[batch, idx], dirs), -1)
            raw = self.sender(features.masked_fill(~live[..., None], 0.)).squeeze(-1)
        edge = 3.*torch.tanh(raw.float()/3.)
        weights = h5.masked_prob(edge if self.variant == "destination" else affinity(attributes), live)
        logits, _ = h5.transfer(base, mask, idx, weights, 1)
        return dict(logits=logits, base=base, weights=weights, live=live, edge_logits=edge,
                    pair_logits=read["pair_logits"], diversity=read["diversity"],
                    read_edges=read["idx"].masked_fill(~read["live"], -1))


def ranker(dim, mode):
    return h5.Ranker(dim, mode) if mode in ("learned1", "equal1") else Control(dim, mode)


def train_one(ds, train, dim, mode, seed, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ranker(dim, mode).to(device)
    initial = [p.detach().clone() for p in model.sender.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=br.LR, weight_decay=.01,
                            fused=True if str(device).startswith("cuda") else None)
    history = []
    for _ in range(br.EPOCHS):
        total = torch.zeros((), device=device)
        count = 0
        for ids, inputs, y, aux, groups, edge_aux in rng.sample(train, len(train)):
            opt.zero_grad(set_to_none=True)
            value = prev.loss(ds, model(*inputs), y, aux, groups, edge_aux)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += value.detach()*len(ids)
            count += len(ids)
        history.append(float(total)/count)
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite loss")
    change = float(sum((p.detach()-v).square().sum() for p, v in
                       zip(model.sender.parameters(), initial)).sqrt())
    if not math.isfinite(change) or change <= 0:
        raise ValueError("No valid sender update")
    return model.eval(), history, change


@torch.inference_mode()
def evaluate(model, val, rows):
    lengths = np.array([len(r["p"]) for r in rows], np.int64)
    offsets = lengths.cumsum()-lengths
    out = {k: np.full(lengths.sum(), np.nan, np.float32) for k in ("scores", "base")}
    out["edges"] = np.full((lengths.sum(), 6), -1, np.int32)
    out["weights"] = np.full_like(out["edges"], np.nan, dtype=np.float32)
    seen = set()
    for ids, inputs, *_ in val:
        pred = model(*inputs)
        if not torch.equal(pred["read_edges"], inputs[-2][..., :3]):
            raise ValueError("Graph and reader disagree")
        pred["scores"], pred["edges"] = pred["logits"], inputs[-2]
        if model.variant == "equal1":
            pred["weights"] = pred["live"].float()/pred["live"].sum(-1, keepdim=True).clamp_min(1)
        for k in out:
            arr = pred[k].cpu().numpy()
            for j, i in enumerate(ids):
                out[k][offsets[i]:offsets[i]+lengths[i]] = arr[j, :lengths[i]]
        if seen.intersection(ids):
            raise ValueError("Duplicate questions")
        seen.update(ids)
    if len(seen) != len(rows) or any(not np.isfinite(a).all() for a in out.values()):
        raise ValueError("Incomplete evaluation")
    return dict(**out, lengths=lengths)


@torch.inference_mode()
def benchmark(model, val):
    inputs = tuple(v[:32] for v in val[0][1])
    device = inputs[0].device
    gpu = device.type == "cuda"
    def infer():
        model(*inputs)["logits"].argsort(dim=1, descending=True, stable=True)
    for _ in range(3):
        infer()
    if gpu:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(10):
        t = time.perf_counter()
        infer()
        if gpu:
            torch.cuda.synchronize(device)
        samples.append(1000*(time.perf_counter()-t))
    return dict(queries=len(inputs[0]), warmup=3, repeats=10, median_ms=statistics.median(samples),
                samples_ms=samples, candidates=int(inputs[3].sum()), padded_width=inputs[3].shape[1],
                peak_extra_bytes=torch.cuda.max_memory_allocated(device)-baseline if gpu else None,
                device=str(device))


def fit(root, ds, mode, seed, train, val, rows, device):
    if mode == "setce":
        return joint.fit(root, ds, mode, seed, train, val, rows, device)
    path = prev.prefix(root, ds, mode, seed)
    path.parent.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    dim = rows[0]["p"].shape[-1]
    model, history, delta = train_one(ds, train, dim, mode, seed, device)
    trained = time.monotonic()
    pred = evaluate(model, val, rows)
    scored = time.monotonic()
    stats = dict(mode=mode, seed=seed, epochs=br.EPOCHS, losses=history, sender_delta_l2=delta,
                 parameters=sum(p.numel() for p in model.parameters()),
                 train_queries=sum(len(b[0]) for b in train), benchmark=benchmark(model, val),
                 fit_seconds=trained-start, eval_seconds=scored-trained)
    ref = Path(__file__).with_name(f"tan1-{seed}.safetensors")
    if mode == "destination" and ds == "musique" and ref.is_file():
        previous = ranker(dim, "learned1").eval()
        previous.load_state_dict(load_file(str(ref)), strict=True)
        stats.update(tan1_benchmark=benchmark(previous.to(device), val), tan1_sha256=data.sha(ref))
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
              str(path.with_suffix(".safetensors")))
    np.savez_compressed(path.with_suffix(".npz"), **pred)
    stats.update(weights_sha256=data.sha(path.with_suffix(".safetensors")),
                 predictions_sha256=data.sha(path.with_suffix(".npz")))
    br.write_json(path.with_suffix(".json"), stats)
    return stats


def prepare(root):
    configure()
    data.obtain(root/"raw")
    for ds in ARMS:
        info = (hot.prepare(root/"raw", root/ds) if ds == "hotpot"
                else data.prepare(root/"raw", root/ds, ds))
        print(ds, info, flush=True)


def pending(root):
    return [j for j in JOBS if not prev.prefix(root, *j).with_suffix(".json").is_file()]


def run_slice(root, device, seconds=91):
    configure()
    start = time.monotonic()
    deadline = start+seconds
    if prev.remaining_blocks(root):
        data.encode(root, device, deadline)
    done = []
    current = None
    for ds, mode, seed in pending(root):
        if time.monotonic() >= deadline or prev.remaining_blocks(root):
            break
        if current != ds:
            folder = root/ds
            vecs = data.vector_table(folder)
            train = prev.batches(ds, data.load(folder, "train", vecs), device, True)
            rows = data.load(folder, "validation", vecs)
            val = prev.batches(ds, rows, device, False)
            current = ds
            del vecs
        if time.monotonic() >= deadline-(10 if mode == "setce" else 0):
            break
        fit(root, ds, mode, seed, train, val, rows, device)
        done.append([ds, mode, seed])
        print("Saved", done[-1], flush=True)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return dict(hardware=torch.cuda.get_device_name() if str(device).startswith("cuda") else "cpu",
                jobs=done, remaining_blocks=prev.remaining_blocks(root), seconds=time.monotonic()-start)


def export(root, destination):
    configure()
    completed = [job for job in JOBS if job not in pending(root)]
    if not completed:
        raise ValueError("No completed fits")
    dest = destination/f"TAN-h6-{len(completed)}.zip"
    meta = dict(source={name:data.sha(Path(__file__).with_name(name)) for name in SOURCE},
                calls=data.read(root/"calls.json") if (root/"calls.json").exists() else [],
                seeds=br.SEEDS, schedule=JOBS, torch=str(torch.__version__), numpy=np.__version__,
                encoder=data.ctx.ENCODER, encoder_revision=data.ctx.REVISION,
                token_limit=256, lr=br.LR, datasets={}, fits=[])
    with ZipFile(dest.with_suffix(".part"), "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for ds in ARMS:
            folder = root/ds
            meta["datasets"][ds] = dict(info=data.read(folder/"ready.json"), budget=br.BUDGET[ds])
            z.write(folder/"validation.json", ds+"/labels.json")
            # Save the exact validation inputs for offline replay without raw text or a GPU.
            with np.load(folder/"validation.npz", allow_pickle=False) as v:
                ids = np.unique(np.concatenate([v["qi"], v["pi"]]))
                np.savez_compressed(folder/"replay.npz", ids=ids,
                                    vectors=data.vector_table(folder)[ids], **dict(v))
            z.write(folder/"replay.npz", ds+"/replay.npz")
        for ds, mode, seed in completed:
            path = prev.prefix(root, ds, mode, seed)
            stats = data.read(path.with_suffix(".json"))
            meta["fits"].append(dict(dataset=ds, **stats))
            for ext in (".npz", ".safetensors"):
                f = path.with_suffix(ext)
                z.write(f, ds+"/"+f.name)
        z.writestr("manifest.json", json.dumps(meta, indent=2, allow_nan=False))
    dest.with_suffix(".part").replace(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.work)
    while pending(args.work):
        prev.record(args.work, run_slice(args.work, "cuda"))
    print(export(args.work, args.work))
