"""Train and evaluate paired bridge controls with fixed budgets on QASPER and MuSiQue-Ans."""
import hashlib
import json
import math
from pathlib import Path
import random
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from bridge_run import make_batches, write_json
from h3_model import Ranker, MODES, GAIN
import v2_sets
import h3_sets

SEEDS = (42, 73, 101, 151, 211)
BATCH = {"qasper": 32, "musique": 256}
BUDGET = {"qasper": 3, "musique": 4}
TASKS = [(m,s) for s in SEEDS for m in MODES]
FILES = ["bridge_run.py", "bridge_model.py", "bridge_data.py", "bridge_report.py",
         "data.py", "contextual.py", "app.py", "bridge_encoder.py", "requirements.txt",
         "v2_model.py", "v2_sets.py", "h3_musique.py", "h3_sets.py", "h3_model.py", "h3_run.py"]
DIVERSITY_WEIGHT = SET_WEIGHT = 0.15
EPOCHS = 6
PAIR_WEIGHT = 0.25
LR = 0.002


def training_batches(dataset, rows, device="cpu"):
    prepare = (v2_sets if dataset=="qasper" else h3_sets).prepare_sets
    return [(ids, inputs, y, aux, prepare([rows[i] for i in ids],device))
            for ids, inputs, y, aux in make_batches(rows,device,BATCH[dataset])]


def train_one(dataset, batches, dim, mode, seed, epochs=EPOCHS, device="cpu"):
    set_loss = (v2_sets if dataset=="qasper" else h3_sets).set_loss
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Ranker(dim, mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01,
                            fused=True if str(device).startswith("cuda") else None)
    history = []
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        count = 0
        for ids, inputs, y, aux, groups in rng.sample(batches, len(batches)):
            opt.zero_grad(set_to_none=True)
            pred = model(*inputs)
            loss = -((F.log_softmax(pred["logits"], -1)*y).sum(-1) / y.sum(-1)).mean()
            if aux is not None:
                src, targets, eligible = aux
                logits = pred["pair_logits"][src[:, 0], src[:, 1]]
                ll = F.log_softmax(logits.masked_fill(~eligible, -1e8), -1)
                loss = loss - PAIR_WEIGHT * (ll*targets).sum(1).mean()
            loss = loss + DIVERSITY_WEIGHT*pred["diversity"] + SET_WEIGHT*set_loss(pred["logits"],groups)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += loss.detach()*len(ids)
            count += len(ids)
        history.append(float(total)/count)
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite loss")
    return model.eval(), history


def labels(rows):
    return [dict(pid=int(r["pid"]), n=len(r["y"]), gold=np.flatnonzero(r["y"]).tolist(),
                 groups=r["groups"], singleton=bool(r["singleton"]), cluster=str(r.get("cluster",r["pid"])),
                 hops=int(r.get("hops",0)), qid=str(r.get("qid",i)), order=r.get("order",list(range(len(r["y"])))))
            for i,r in enumerate(rows)]


@torch.inference_mode()
def evaluate(model, val, rows):
    lengths = np.array([len(r["y"]) for r in rows],dtype=np.int64)
    offsets = np.cumsum(lengths)-lengths
    total = lengths.sum()
    fields = ["scores"]
    if model.variant=="hybrid":
        fields += ["scores_uniform","scores_base"]
    result = {k:np.empty(total,dtype=np.float32) for k in fields}
    result["edges"] = np.empty((total,3),dtype=np.int32)
    for ids, inputs, _, _ in val:
        pred = model(*inputs)
        raw = {k:pred["logits" if k=="scores" else k].cpu().numpy() for k in fields}
        raw["edges"] = pred["idx"].masked_fill(~pred["live"],-1).int().cpu().numpy()
        for j,i in enumerate(ids):
            start,n = offsets[i],lengths[i]
            for k,arr in raw.items():
                result[k][start:start+n] = arr[j,:n]
    if not all(np.isfinite(result[k]).all() for k in fields):
        raise ValueError("Nonfinite predictions")
    return dict(**result,lengths=lengths)


def fit_and_store(dataset, mode, seed, train, val, rows, out, device, epochs=EPOCHS):
    base = Path(out) / f"{mode}-{seed}"
    start = time.monotonic()
    model, history = train_one(dataset,train,rows[0]["p"].shape[-1],mode,seed,epochs,device)
    detail = evaluate(model,val,rows)
    seconds = time.monotonic()-start
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
              str(base.with_suffix(".safetensors")))
    np.savez_compressed(base.with_suffix(".npz"),**detail)
    write_json(base.with_suffix(".json"),dict(mode=mode,seed=seed,epochs=epochs,
               parameters=sum(p.numel() for p in model.parameters()),losses=history,seconds=seconds))
    print("Finished",dataset,mode,seed,round(seconds,2),flush=True)


def pending(out):
    return [(m,s) for m,s in TASKS if not (out/f"{m}-{s}.json").exists()]


def export(dataset,out,info):
    source = {n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in FILES}
    fits = [json.loads((out/f"{m}-{s}.json").read_bytes()) for m,s in TASKS]
    meta = dict(**info, dataset=dataset, fits=fits, source=source, pytorch=str(torch.__version__),
                numpy=np.__version__, learning_rate=LR, auxiliary_weight=PAIR_WEIGHT, gain=GAIN,
                set_objective="unordered fixed-budget reference coverage NLL",set_weight=SET_WEIGHT,
                diversity_weight=DIVERSITY_WEIGHT,diversity_temperature=0.5,
                rank_loss="union cross entropy",pair_loss="within-reference cross entropy",
                batch_size=BATCH[dataset],budget=BUDGET[dataset],seeds=SEEDS,modes=MODES,
                optimizer="AdamW", weight_decay=.01, clip=1.)
    dest = out / f"TAN-h3-{dataset}.zip"
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr("manifest.json",json.dumps(meta,indent=2,allow_nan=False))
        z.write(out/"labels.json","labels.json")
        for m,s in TASKS:
            for suffix in ("npz","safetensors"):
                name = f"{m}-{s}.{suffix}"
                z.write(out/name,"artifacts/"+name)
    return dest
