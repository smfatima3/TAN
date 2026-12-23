"""Verify matched validation inputs and rescore external retrieval baselines."""
from io import BytesIO
import json
from pathlib import Path
import argparse
import hashlib
from zipfile import ZipFile

import numpy as np
import h3_external as ext
from analyze_h3 import FIELDS, SEEDS, Scorer, intervals


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(archive,source,qcache,mcache,runs):
    groups = ext.pool.pools(qcache,mcache)
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest["source"]!={n:digest(source/n) for n in ext.SOURCES}:
            raise ValueError("External source mismatch")
        if manifest["models"]!=ext.MODELS or manifest["datasets"]!=ext.pool.digests(groups):
            raise ValueError("Mismatch in model revisions, inputs or labels")
        with np.load(BytesIO(z.read("scores.npz")), allow_pickle=False) as a:
            raw = {k:a[k] for k in a.files}
    out = dict(archive_sha256=digest(archive),manifest=manifest,results={})
    for ds,rows in groups.items():
        with ZipFile(runs/f"TAN-h3-{ds}.zip") as z:
            labels = z.read("labels.json")
            if hashlib.sha256(labels).hexdigest()!=manifest["datasets"][ds]["labels_sha256"]:
                raise ValueError("H3 outcome order mismatch")
            labels = json.loads(labels)
            clusters = np.array([r["cluster"] for r in labels])
            scorer = Scorer(labels,3 if ds=="qasper" else 4)
            fitted = []
            for seed in SEEDS:
                with np.load(BytesIO(z.read(f"artifacts/hybrid-{seed}.npz")),allow_pickle=False) as a:
                    fitted.append(scorer(a["scores"]))
        preds = {name:raw[ds+"_"+name] for name in ext.NAMES}
        preds["bm25"] = np.concatenate([r[2] for r in rows])
        vals = np.stack([scorer(arr) for arr in preds.values()])
        delta = np.stack(fitted)[:,:,None,:]-vals.transpose(1,0,2)[None,:,:,:]
        metrics = {name:dict(zip(FIELDS,np.nanmean(val,axis=0).tolist())) for name,val in zip(preds,vals)}
        contrasts = {name:{} for name in preds}
        for use,cols in [(scorer.eligible,[0,4]),(np.ones(len(labels),bool),[1,2,3])]:
            d = delta[:,use][:,:,:,cols]
            lo,hi = intervals(d,clusters[use])
            means = d.mean(axis=(0,1))
            for i,name in enumerate(preds):
                for j,col in enumerate(cols):
                    contrasts[name][FIELDS[col]]=dict(points=means[i,j],low=lo[i,j],high=hi[i,j])
        out["results"][ds]=dict(means=metrics,contrasts=contrasts,run_sha256=digest(runs/f"TAN-h3-{ds}.zip"))
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","source","qcache","mcache","runs","out"):
        cli.add_argument("--"+arg,type=Path,required=True)
    opts=vars(cli.parse_args())
    dest=opts.pop("out")
    result=analyze(**opts)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    for ds,obj in result["results"].items():
        print(ds,{k:round(v["complete"],2) for k,v in obj["means"].items()})
