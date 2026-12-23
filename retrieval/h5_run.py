"""Factorial H5 training and export. Run from retrieval/ with --work PATH."""
import argparse
import json
import math
from pathlib import Path
import random
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

import h3_run as br
import h5_data as data
from h5_model import Ranker, MODES, GAIN, WIDTH, DEPTH_WEIGHTS

EDGE_WEIGHT = .25
COVERAGE_WEIGHT = .15
SOURCE = tuple(f for f in br.FILES if f not in ("app.py", "requirements.txt")) + (
    "h5_model.py", "h5_data.py", "h5_links.py", "h5_run.py")
JOBS = [(ds, m, s) for s in br.SEEDS for ds in data.DATASETS for m in MODES]


def batches(ds, rows, device, training):
    raw = br.training_batches(ds, rows, device) if training else br.make_batches(rows, device, br.BATCH[ds])
    result = []
    for ids, inputs, y, aux, *meta in raw:
        def pad(key, fill):
            return torch.nn.utils.rnn.pad_sequence(
                [torch.as_tensor(rows[i][key]) for i in ids], batch_first=True,
                padding_value=fill).to(device)
        edges, attributes = pad("edges", -1), pad("attributes", 0.)
        edge_aux = None
        if aux is not None and training:
            src, target, eligible = aux
            slots = edges[src[:, 0], src[:, 1]]
            allowed = (slots >= 0) & eligible.gather(1, slots.clamp_min(0))
            truth = target.gather(1, slots.clamp_min(0)).masked_fill(~allowed, 0.)
            mass = truth.sum(1, keepdim=True)
            edge_aux = src, truth/mass.clamp_min(1e-7), allowed, (mass > 0).sum().clamp_min(1)
        result.append((ids, (*inputs, edges, attributes), y, aux, meta[0] if meta else None, edge_aux))
    return result


def loss(ds, pred, y, aux, groups, edge_aux):
    """Fixed H3 losses plus within-graph partner labels and full-set supervision."""
    logits = pred["logits"]
    rank = -((F.log_softmax(logits, -1)*y).sum(-1) / y.sum(-1)).mean()
    if aux is not None:
        src, target, eligible = aux
        pair = pred["pair_logits"][src[:, 0], src[:, 1]]
        ll = F.log_softmax(pair.masked_fill(~eligible, -1e8), -1)
        rank = rank - br.PAIR_WEIGHT * (ll*target).sum(1).mean()
        src, truth, allowed, count = edge_aux
        scores = pred["edge_logits"][src[:, 0], src[:, 1]]
        ll = F.log_softmax(scores.masked_fill(~allowed, -1e8), -1)
        rank = rank - EDGE_WEIGHT * (ll*truth).sum()/count
    set_loss = br.v2_sets.set_loss if ds == "qasper" else br.h3_sets.set_loss
    rank = rank + br.DIVERSITY_WEIGHT*pred["diversity"] + br.SET_WEIGHT*set_loss(logits, groups)
    if ds == "musique":
        # Four support slots leave no slack. Use only the binary training
        # targets, never the number of decomposition steps or answer strings.
        weakest = logits.masked_fill(y == 0, torch.inf).amin(1)
        hardest = logits.masked_fill(y > 0, -1e8).amax(1)
        margin = F.softplus(.5 + hardest - weakest)
        full = (y.sum(1) == br.BUDGET[ds]).float()
        rank = rank + COVERAGE_WEIGHT * (full * margin).sum()/full.sum().clamp_min(1.)
    return rank


def train_one(ds, train, dim, mode, seed, device, epochs=br.EPOCHS):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Ranker(dim, mode).to(device)
    initial = [p.detach().clone() for p in model.sender.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=br.LR, weight_decay=.01,
                            fused=True if str(device).startswith("cuda") else None)
    history = []
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        count = 0
        for ids, inputs, y, aux, groups, edge_aux in rng.sample(train, len(train)):
            opt.zero_grad(set_to_none=True)
            value = loss(ds, model(*inputs), y, aux, groups, edge_aux)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += value.detach()*len(ids)
            count += len(ids)
        history.append(float(total)/count)
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite loss")
    delta = sum((w.detach()-old).square().sum() for w, old in zip(model.sender.parameters(), initial))
    change = float(delta.sqrt())
    if not math.isfinite(change) or change <= 0:
        raise ValueError("No valid sender update")
    return model.eval(), history, change


@torch.inference_mode()
def evaluate(model, val, rows):
    lengths = np.asarray([len(r["y"]) for r in rows], dtype=np.int64)
    offsets = lengths.cumsum()-lengths
    total = lengths.sum()
    result = {k:np.empty(total, np.float32) for k in ("base", *MODES)}
    result["edges"] = np.empty((total, WIDTH), np.int32)
    result["weights"] = np.empty((total, WIDTH), np.float32)
    assigned = np.zeros(len(lengths), np.int32)
    for ids, inputs, *_ in val:
        pred = model(*inputs, diagnostics=True)
        pred["edges"] = inputs[-2]
        if not torch.equal(pred["read_edges"], pred["edges"][..., :3]):
            raise ValueError("Transfer graph lost the fixed reader prefix")
        arrays = {k:pred[k].cpu().numpy() for k in result}
        for j, i in enumerate(ids):
            assigned[i] += 1
            n, start = lengths[i], offsets[i]
            for k, arr in arrays.items():
                result[k][start:start+n] = arr[j, :n]
    if not (assigned == 1).all() or not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Invalid validation pass")
    return dict(**result, lengths=lengths, scores=result[model.variant])


def prefix(root, ds, mode, seed):
    return root/ds/"fits"/f"{mode}-{seed}"


def pending(root):
    return [(d, m, s) for d, m, s in JOBS if not prefix(root, d, m, s).with_suffix(".json").is_file()]


def fit(root, ds, mode, seed, train, val, rows, device):
    target = prefix(root, ds, mode, seed)
    target.parent.mkdir(exist_ok=True)
    start = time.monotonic()
    model, hist, change = train_one(ds, train, rows[0]["p"].shape[1], mode, seed, device)
    trained = time.monotonic()
    result = evaluate(model, val, rows)
    scored = time.monotonic()
    save_file({k:v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(target.with_suffix(".safetensors")))
    np.savez_compressed(target.with_suffix(".npz"), **result)
    stats = dict(mode=mode, seed=seed, epochs=br.EPOCHS, losses=hist,
                 parameters=sum(p.numel() for p in model.parameters()),
                 sender_delta_l2=change, fit_seconds=trained-start, eval_seconds=scored-trained,
                 weights_sha256=data.sha(target.with_suffix(".safetensors")),
                 predictions_sha256=data.sha(target.with_suffix(".npz")))
    br.write_json(target.with_suffix(".json"), stats)
    print("Saved", ds, mode, seed, round(time.monotonic()-start, 2), flush=True)


def ready(root):
    return all((root/ds/"ready.json").is_file() for ds in data.DATASETS)


def remaining_blocks(root):
    return sum(not p.exists() for _, p in data.blocks(root))


def prepare(root):
    data.obtain(root/"raw")
    for ds in data.DATASETS:
        print(ds, data.prepare(root/"raw", root/ds, ds), flush=True)


def run_slice(root, device, seconds=93):
    """One GPU allocation. The data and the order are already prepared."""
    start = time.monotonic()
    deadline = start+seconds
    if remaining_blocks(root):
        data.encode(root, device, deadline)
    cache = {}
    done = []
    for ds, mode, seed in pending(root):
        if time.monotonic() >= deadline or remaining_blocks(root):
            break
        if ds not in cache:
            folder = root/ds
            vec = data.vector_table(folder)
            train = batches(ds, data.load(folder, "train", vec), device, True)
            rows = data.load(folder, "validation", vec)
            val = batches(ds, rows, device, False)
            cache[ds] = train, val, rows
            del vec
        if time.monotonic() >= deadline:
            break
        fit(root, ds, mode, seed, *cache[ds], device)
        done.append([ds, mode, seed])
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return dict(hardware=torch.cuda.get_device_name() if str(device).startswith("cuda") else "cpu",
                jobs=done, remaining_blocks=remaining_blocks(root), seconds=time.monotonic()-start)


def record(root, call):
    path = root/"calls.json"
    calls = data.read(path) if path.is_file() else []
    br.write_json(path, calls+[call])


def export(root, ds, destination):
    folder = root/ds
    fits = [data.read(prefix(root, d, m, s).with_suffix(".json")) for d, m, s in JOBS if d == ds]
    # Include only validation embeddings for independent offline replay.
    with np.load(folder/"validation.npz", allow_pickle=False) as values:
        ids = np.unique(np.concatenate([values["qi"], values["pi"]]))
    vec = data.vector_table(folder)[ids]
    np.savez_compressed(folder/"embeddings.npz", ids=ids, vectors=vec)
    info = dict(dataset=ds, budget=br.BUDGET[ds], modes=MODES, seeds=br.SEEDS, fits=fits,
                data=data.read(folder/"ready.json"), encoder=data.ctx.ENCODER,
                encoder_revision=data.ctx.REVISION, token_limit=256,
                data_revision=data.data.REVISION if ds == "qasper" else data.mu.REVISION,
                source={name:data.sha(Path(__file__).with_name(name)) for name in SOURCE},
                gpu_calls=data.read(root/"calls.json"), torch=str(torch.__version__), numpy=np.__version__,
                weights=DEPTH_WEIGHTS, gain=GAIN, batch_size=br.BATCH[ds], lr=br.LR,
                pair_weight=br.PAIR_WEIGHT, diversity_weight=br.DIVERSITY_WEIGHT,
                set_weight=br.SET_WEIGHT, edge_weight=EDGE_WEIGHT,
                four_support_weight=COVERAGE_WEIGHT if ds == "musique" else 0.,
                embeddings_sha256=data.sha(folder/"embeddings.npz"))
    dest = destination/f"TAN-h5-{ds}.zip"
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("manifest.json", json.dumps(info, indent=2, allow_nan=False))
        z.write(folder/"validation.json", "labels.json")
        z.write(folder/"embeddings.npz", "embeddings.npz")
        for r in fits:
            for ext in (".npz", ".safetensors"):
                path = prefix(root, ds, r["mode"], r["seed"]).with_suffix(ext)
                z.write(path, "artifacts/"+path.name)
    return dest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    root = args.work.resolve()
    torch.set_num_threads(1)
    prepare(root)
    if args.prepare_only:
        return
    while pending(root):
        stat = run_slice(root, "cuda")
        record(root, stat)
        print(stat, flush=True)
    for ds in data.DATASETS:
        print(export(root, ds, root))


if __name__ == "__main__":
    main()
