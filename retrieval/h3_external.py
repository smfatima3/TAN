"""Four pinned external checkpoints. Scores only, no training or cutoff tuning."""
import hashlib
import json
from pathlib import Path
import time
import zipfile
import numpy as np
import torch
import tokenizers
import h3_recent
import h3_ultra
import h3_candidates as pool
import h3_run as br
import h3_musique as mu
import data

NAMES = ("ettin","bekko","granite_r2","ultrabert")
BLOCK = 2048
SOURCES = br.FILES + ["models.json","h3_recent.py","h3_ultra.py","h3_candidates.py","h3_external.py"]
REGISTRY = json.loads(Path(__file__).with_name("models.json").read_text())
MODELS = dict(h3_recent.MODELS)
raw = REGISTRY["ultrabert"]
MODELS["ultrabert"] = {**raw,"files":{k:raw["files"][k] for k in ("config.json","tokenizer.json","model.safetensors")}}
MODULE = {n:(h3_ultra if n=="ultrabert" else h3_recent) for n in NAMES}


def prepare(cache, obtain):
    cache.mkdir(exist_ok=True, parents=True)
    if (cache/"prepared.json").exists():
        return
    obtain("allenai/qasper",data.REVISION,"qasper/validation/0000.parquet",
           cache/"qasper-validation.parquet",data.MANIFEST["validation"][1],"dataset")
    dev = "musique_ans_v1.0_dev.jsonl"
    obtain(mu.REPO, mu.REVISION, dev, cache/dev, mu.FILES[dev], "dataset")
    groups = pool.pools(cache, cache)
    info = dict(datasets=pool.digests(groups), models=MODELS, preparation={})
    for name in NAMES:
        root = cache/name
        root.mkdir(exist_ok=True)
        spec = MODELS[name]
        start = time.monotonic()
        for path,sha in spec["files"].items():
            (root/path).parent.mkdir(parents=True, exist_ok=True)
            obtain(spec["repo"],spec["revision"],path,root/path,sha)
        prompt = h3_ultra.PROMPT if name=="ultrabert" else ""
        items, index = pool.inputs(groups,name,prompt)
        ids,clipped = MODULE[name].tokenize(name,root,items)
        order = np.argsort(list(map(len,ids)),kind="stable")
        np.savez(root/"index.npz",order=order,**index)
        for pos in range(0,len(order),BLOCK):
            batch = [ids[i] for i in order[pos:pos+BLOCK]]
            x = np.zeros((len(batch),len(batch[-1])),dtype=np.int32)
            lens = np.array(list(map(len,batch)),dtype=np.int32)
            for j,t in enumerate(batch):
                x[j,:len(t)] = t
            np.savez(root/f"input-{pos}.npz",tokens=x,lengths=lens)
        info["preparation"][name] = dict(unique_inputs=len(items),clipped=int(clipped),
                      limit=512 if name=="ettin" else 256,seconds=time.monotonic()-start,
                      prompt=prompt,precision="float32")
        print(name,"prepared",len(order),flush=True)
        del items,ids
    br.write_json(cache/"prepared.json",info)


def targets(cache):
    info = json.loads((cache/"prepared.json").read_bytes())
    for name in NAMES:
        for i in range(0,info["preparation"][name]["unique_inputs"],BLOCK):
            yield name,i,cache/name/f"vec-{i}.npy"


@torch.inference_mode()
def infer(cache,device="cuda",stop=82):
    start = time.monotonic()
    current = None
    times = {}
    for name,i,path in targets(cache):
        if path.exists():
            continue
        root = cache/name
        begin = time.monotonic()
        if name!=current:
            net = MODULE[name].Native(name,root).float().to(device).eval()
            current = name
        with np.load(root/f"input-{i}.npz",allow_pickle=False) as a:
            toks,lens = a["tokens"],a["lengths"]
        batch = 48 if name in ("ettin","ultrabert") else 96
        rows = []
        for j in range(0,len(toks),batch):
            length = lens[j:j+batch]
            width = length[-1]
            x = torch.from_numpy(toks[j:j+batch,:width].copy()).long().to(device)
            live = torch.arange(width,device=device)[None,:] < torch.tensor(length,device=device)[:,None]
            x = x.masked_fill(~live,net.pad_id)
            z = net(x) if name=="ultrabert" else net(x,live)
            rows.append(z.float().cpu().numpy())
        v = np.concatenate(rows)
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite "+name+" score")
        tmp = path.with_suffix(".part.npy")
        np.save(tmp,v)
        tmp.replace(path)
        times[name] = times.get(name,0.) + time.monotonic()-begin
        if time.monotonic()-start>stop:
            break
    return dict(seconds=time.monotonic()-start,hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                seconds_per_encoder=times)


def export(cache,out):
    info = json.loads((cache/"prepared.json").read_bytes())
    info.update(gpu_calls=json.loads((out/"calls.json").read_bytes()),
                source={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in SOURCES},
                torch=str(torch.__version__),tokenizers=tokenizers.__version__,numpy=np.__version__,
                qasper_revision=data.REVISION,musique_revision=mu.REVISION)
    scores = {}
    for name in NAMES:
        vecs = np.concatenate([np.load(path) for model,i,path in targets(cache) if name==model])
        with np.load(cache/name/"index.npz",allow_pickle=False) as idx:
            ordered = np.empty_like(vecs)
            ordered[idx["order"]] = vecs
            for ds,arr in pool.scores(name,ordered,idx).items():
                if arr.shape!=(info["datasets"][ds]["candidates"],) or not np.isfinite(arr).all():
                    raise ValueError(name+" alignment")
                scores[ds+"_"+name] = arr
    np.savez(out/"scores.npz",**scores)
    path = out/"TAN-h3-external.zip"
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json",json.dumps(info,indent=2,allow_nan=False))
        z.write(out/"scores.npz","scores.npz")
    return str(path)
