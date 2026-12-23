"""Train and evaluate paired bridge controls on QASPER development data."""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
import bridge_model
from bridge_report import summarize, PILOT

MODES = bridge_model.MODES
CONFIRM = (151, 211)
EPOCHS = 6
PAIR_WEIGHT = 0.25
LR = 0.002


def make_batches(rows, device="cpu", batch=32):
    """Bucket by document length. Keep pair supervision sparse until needed."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["y"]))
    batches = []
    for start in range(0, len(order), batch):
        ids = order[start:start+batch]
        r = [rows[i] for i in ids]
        def pad(k, val=0):
            return torch.nn.utils.rnn.pad_sequence(
                [torch.as_tensor(z[k]) for z in r], batch_first=True, padding_value=val).to(device)
        x, y, topic = pad("x").float(), pad("y").float(), pad("topic", -1).long()
        q = torch.from_numpy(np.stack([z["q"] for z in r])).float().to(device)
        p = pad("p").float()
        mask = torch.arange(y.size(1), device=device)[None] < torch.tensor(
            [len(z["y"]) for z in r], device=device)[:, None]
        # For one anchor, alternative valid partners all get positive mass.
        # Other gold paragraphs are excluded from the negative pool.
        links = collections.defaultdict(set)
        for j, z in enumerate(r):
            for g in z["groups"]:
                for i in g:
                    links[j, i].update(t for t in g if t != i)
        aux = None
        if links:
            src = torch.tensor(list(links), device=device, dtype=torch.long)
            target = torch.zeros(len(links), y.size(1))
            for j, values in enumerate(links.values()):
                target[j, list(values)] = 1. / len(values)
            target = target.to(device)
            eligible = (mask & (y == 0))[src[:, 0]] | (target > 0)
            aux = src, target, eligible
        batches.append((ids, (x, q, p, mask, topic), y, aux))
    return batches


def train_one(batches, dim, mode, seed, epochs=EPOCHS, device="cpu"):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = bridge_model.BridgeRanker(dim, mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01,
                            fused=True if str(device).startswith("cuda") else None)
    history = []
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        count = 0
        for ids, inputs, y, aux in rng.sample(batches, len(batches)):
            opt.zero_grad(set_to_none=True)
            pred = model(*inputs)
            loss = -((F.log_softmax(pred["logits"], -1)*y).sum(-1) / y.sum(-1)).mean()
            if aux is not None:
                src, targets, eligible = aux
                logits = pred["pair_logits"][src[:, 0], src[:, 1]]
                ll = F.log_softmax(logits.masked_fill(~eligible, -1e8), -1)
                loss = loss - PAIR_WEIGHT * (ll*targets).sum(1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += loss.detach()*len(ids)
            count += len(ids)
        history.append(float(total)/count)
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite loss")
    return model.eval(), history


def score_row(row, scores, edges, seed, mode, qid):
    """Use the same permutation as the lexical study to break ranking ties."""
    n = len(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction")
    perm = np.random.default_rng(42).permutation(n)
    order = perm[np.argsort(-scores[perm], kind="stable")][:10].tolist()
    top = set(order[:3])
    gold = set(np.flatnonzero(row["y"]).tolist())
    tp = len(top & gold)
    discounts = 1 / np.log2(np.arange(2, len(order)+2))
    ndcg = sum(w for w, i in zip(discounts, order) if i in gold) / discounts[:len(gold)].sum()
    groups = [list(map(int,g)) for g in row["groups"]]
    anchors = sorted({i for g in groups for i in g})
    neighbors = [[i, edges[i]] for i in anchors]
    complete = edge = None
    if groups:
        complete = int(any(set(g) <= top for g in groups))
        edge = float(np.mean([sum(bool((set(g)-{a}).intersection(edges[a]))
                                  for a in g) / len(g) for g in groups]))
    return dict(mode=mode, seed=seed, qid=qid, pid=int(row["pid"]), n=n,
                f1=2*tp/(len(top)+len(gold)), recall=tp/len(gold),
                ndcg=float(np.clip(ndcg, 0, 1)), complete=complete,
                singleton=bool(row["singleton"]), edge=edge,
                gold=sorted(gold), groups=groups, order=order, neighbors=neighbors)


@torch.inference_mode()
def evaluate(model, batches, rows, seed, override=None, details=None):
    records = []
    for ids, inputs, _, _ in batches:
        z = model(*inputs, override=override)
        scores = z["logits"].cpu().numpy()
        links = z["idx"].masked_fill(~z["live"], -1).cpu().numpy()
        for j, qid in enumerate(ids):
            row = rows[qid]
            n = len(row["y"])
            anchors = {a for group in row["groups"] for a in group}
            edges = {a: links[j,a][links[j,a]>=0].tolist() for a in anchors}
            r = score_row(row, scores[j,:n], edges, seed, override or model.mode, qid)
            if details is not None:
                details[qid] = (scores[j,:n].copy(), links[j,:n].astype(np.int32))
            records.append(r)
    return sorted(records, key=lambda r:r["qid"])


def write_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def fit_and_store(mode, seed, train, val, rows, out, device, epochs=EPOCHS):
    base = Path(out) / f"{mode}-{seed}"
    start = time.monotonic()
    model, losses = train_one(train, rows[0]["p"].shape[-1], mode, seed, epochs, device)
    detail = {}
    records = evaluate(model, val, rows, seed, details=detail)
    secs = time.monotonic()-start
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
              str(base.with_suffix(".safetensors")))
    np.savez_compressed(base.with_suffix(".npz"),
                        scores=np.concatenate([detail[i][0] for i in range(len(rows))]),
                        edges=np.concatenate([detail[i][1] for i in range(len(rows))]),
                        lengths=np.array([x["n"] for x in records]))
    meta = dict(mode=mode, seed=seed, epochs=epochs, losses=losses, seconds=secs,
                parameters=sum(p.numel() for p in model.parameters()),
                device=torch.cuda.get_device_name() if str(device).startswith("cuda") else "cpu")
    write_json(base.with_suffix(".json"), dict(meta=meta, records=records))
    print("Finished", mode, seed, round(secs, 2), "s", flush=True)


def export(out, info, seeds):
    out = Path(out)
    all_records, fits, artifacts = [], [], []
    for seed in seeds:
        for mode in MODES:
            path = out/f"{mode}-{seed}.json"
            payload = json.loads(path.read_text(encoding="utf8"))
            fits.append(payload["meta"])
            all_records.extend(payload["records"])
            artifacts.extend([path.with_suffix(s) for s in (".npz", ".safetensors")])
    report = summarize(all_records)
    files = ["bridge_run.py", "bridge_model.py", "bridge_data.py", "bridge_report.py",
             "data.py", "contextual.py", "app.py", "bridge_encoder.py", "requirements.txt",
             "bridge_replay.py"]
    source = {n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
              for n in files if Path(__file__).with_name(n).exists()}
    meta = dict(**info, fits=fits, source=source, pytorch=str(torch.__version__),
                numpy=np.__version__, learning_rate=LR, auxiliary_weight=PAIR_WEIGHT,
                rank_loss="union cross entropy", pair_loss="within-reference cross entropy",
                batch_size=32, optimizer="AdamW", weight_decay=.01, clip=1.)
    dest = out / f"TAN-bridge-{len(fits)}-fits.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr("summary.json", json.dumps(report, indent=2, allow_nan=False))
        z.writestr("manifest.json", json.dumps(meta, indent=2, allow_nan=False))
        z.writestr("records.jsonl", "".join(json.dumps(r, allow_nan=False)+"\n" for r in all_records))
        for f in artifacts:
            z.write(f,"artifacts/"+f.name)
    return report, dest
