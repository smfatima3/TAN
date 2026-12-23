"""Reproduce frozen controls on a CUDA runtime, independently of H3 training."""
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile
import numpy as np
import torch
from huggingface_hub import hf_hub_download
import h3_external as ext
from analyze_h3 import Scorer, FIELDS


def obtain(repo,rev,name,target,digest,kind="model"):
    if not target.exists():
        src=hf_hub_download(repo_id=repo,filename=name,revision=rev,repo_type=kind)
        shutil.copyfile(src,target)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
        raise ValueError("Invalid digest "+name)


if __name__=="__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime")
    cache,out=Path("external-cache"),Path("external-runs")
    out.mkdir(exist_ok=True)
    ext.prepare(cache,obtain)
    path=out/"calls.json"
    while any(not f.exists() for _,_,f in ext.targets(cache)):
        calls=json.loads(path.read_bytes()) if path.exists() else []
        calls.append(ext.infer(cache))
        ext.br.write_json(path,calls)
        print("Remaining blocks",sum(not f.exists() for _,_,f in ext.targets(cache)),flush=True)
    archive=ext.export(cache,out)
    groups=ext.pool.pools(cache,cache)
    with ZipFile(archive) as z:
        info=json.loads(z.read("manifest.json"))
        if info["datasets"]!=ext.pool.digests(groups):
            raise ValueError("Input order changed")
    summary={}
    with np.load(out/"scores.npz",allow_pickle=False) as arrays:
        for ds,rows in groups.items():
            score=Scorer(ext.br.labels([r[3] for r in rows]),ext.br.BUDGET[ds])
            preds={name:arrays[ds+"_"+name] for name in ext.NAMES}
            preds["bm25"]=np.concatenate([r[2] for r in rows])
            summary[ds]={name:dict(zip(FIELDS,np.nanmean(score(arr),axis=0).tolist()))
                         for name,arr in preds.items()}
    ext.br.write_json(out/"means.json",summary)
    print(json.dumps(summary,indent=2))
