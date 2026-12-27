"""Train a shared destination scorer weighted by detached source relevance.

The original reader, training batches, partner loss and differentiable starting
mass follow H7. The ablation changes how bounded incoming logits are combined.
Run python retrieval/h8_run.py --work runs/h8 with a fresh work directory.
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
import h5_data as data
import h5_model as h5
import h5_run as prev
import h6_hotpot as hot
import h7_run as prior

ARMS = {"hotpot": ("weighted",), "musique": ("weighted",)}
JOBS = [(d, "weighted", seed) for d in ARMS for seed in br.SEEDS]
SOURCE = prior.SOURCE + ("h8_run.py",)
evaluate = prior.evaluate
benchmark = prior.benchmark


def configure():
    br.BATCH["hotpot"], br.BUDGET["hotpot"] = 256, 4
    data.DATASETS = tuple(ARMS)


def pool_incoming(edge, idx, live, mass):
    """For each destination, average bounded incoming scores with source mass.

    idx contains legal gather indices even for slots marked invalid by live.
    Pool weights are detached. The transfer step separately uses the reader's
    original scores with gradients. Empty destinations contribute no logit.
    """
    dest = idx.flatten(1)
    w = mass.detach().unsqueeze(-1).expand_as(edge).masked_fill(~live, 0.)
    den = edge.new_zeros(edge.shape[:2]).scatter_add(1, dest, w.flatten(1))
    num = edge.new_zeros(edge.shape[:2]).scatter_add(
        1, dest, (w * edge.masked_fill(~live, 0.)).flatten(1))
    mean = num / torch.where(den > 0, den, torch.ones_like(den))
    return mean.gather(1, dest).view_as(edge).masked_fill(~live, 0.)


class Weighted(h5.Ranker):
    """Shared incoming logits used in both the edge objective and the ranking."""
    def __init__(self, dim):
        super().__init__(dim, "learned1")
        self.variant = "weighted"

    def forward(self, x, q, p, mask, topic, destinations, attributes):
        b, n = mask.shape
        if destinations.shape != (b, n, h5.WIDTH) or attributes.shape != (b, n, h5.WIDTH, h5.EDGE_CHANNELS):
            raise ValueError("Unexpected transfer graph shape")
        read = self.reader(x, q, p, mask, topic)
        base = read["logits"]
        idx = destinations.clamp(0, n-1)
        batch = torch.arange(b, device=mask.device)[:, None, None]
        live = ((destinations >= 0) & (destinations < n) & mask[..., None] & mask[batch, idx]
                & (idx != torch.arange(n, device=idx.device)[None, :, None]))
        nodes = x.masked_fill(~mask[..., None], 0.)
        # Stop the edge supervision from nudging the shared reader. Ranking
        # gradients still reach the reader directly and through seed mass.
        pair = read["pair_logits"].detach()
        rel = (base.detach() - base.detach().amax(1, keepdim=True)).clamp(-8., 0.) / 4.
        directional = torch.stack((pair.gather(2, idx) / 4.,
                                   pair.transpose(1, 2).gather(2, idx) / 4.,
                                   rel[..., None].expand_as(idx), rel[batch, idx]), -1)
        features = torch.cat((attributes, nodes[:, :, None].expand(-1, -1, h5.WIDTH, -1),
                              nodes[batch, idx], directional), dim=-1)
        raw = self.sender(features.masked_fill(~live[..., None], 0.)).squeeze(-1).float()
        edge = 3. * torch.tanh(raw / 3.)
        mass = h5.masked_prob(base.detach(), mask)
        shared = pool_incoming(edge, idx, live, mass)
        weights = h5.masked_prob(shared, live)
        logits, _ = h5.transfer(base, mask, idx, weights, 1)
        return dict(logits=logits, base=base, weights=weights, live=live, edge_logits=shared, bounded=edge,
                    pair_logits=read["pair_logits"], diversity=read["diversity"],
                    read_edges=read["idx"].masked_fill(~read["live"], -1))


def ranker(dim, mode):
    if mode == "weighted":
        return Weighted(dim)
    raise ValueError(mode)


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


def fit(root, ds, mode, seed, train, val, rows, device):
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
        if time.monotonic() >= deadline:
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
    dest = destination/f"TAN-h8-{len(completed)}.zip"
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
