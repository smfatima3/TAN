"""Supplemental paired runs for seeds 73, 101, 151 and 211.

The initial export has seed 42 for CAGE and SetCE, and all five standalone
ParaSet fits. Refit ParaSet to regenerate its proposal sets and compare
replayed ranks with the originals. Keep original standalone scores.
"""
import argparse
from pathlib import Path
import json
import time
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
import tokenizers
import torch
from safetensors.torch import save_file
import h4_run as h

SEEDS=h.SEEDS[1:]
SOURCES=h.SOURCES+["h4_repeats.py"]


def ce_path(root,ds,seed):
    return root/f"ce-{ds}-{seed}"


def inputs(root):
    if (root/"ready.json").exists():
        return
    raw=h.read(root/"eval.json")
    idx={}
    def intern(t):
        return idx.setdefault(t,len(idx))
    val={ds:[dict(qi=intern(q),pi=[intern(t) for t in paragraphs]) for q,paragraphs in rows]
         for ds,rows in raw.items()}
    n_eval=len(idx)
    train=h.training(root,intern)
    h.write_json(root/"train.json",train)
    h.write_json(root/"val.json",val)
    texts=list(idx)
    totals={}
    for name in ("minilm","contriever"):
        folder=root/name
        h.weights(folder,h.REGISTRY[name])
        if not (folder/"order.npy").is_file():
            if name=="minilm":
                tok=tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
                tok.no_padding()
                tok.enable_truncation(max_length=256)
                ids=[t.ids for i in range(0,len(texts),512) for t in tok.encode_batch(texts[i:i+512])]
                for ds in h.DATASETS:
                    for seed in SEEDS:
                        dest=ce_path(root,ds,seed)
                        if not (dest/"prepared.json").is_file():
                            h.sc.prepare(ds,train[ds],val[ds],ids,dest,seed=seed,limit=None,epochs=1)
                            print("SetCE prepared",ds,seed,flush=True)
                ids=ids[:n_eval]
            else:
                ids=h.dense.tokenize(folder,texts)
            h.blocks(folder,ids)
            del ids
        totals[name]=len(np.load(folder/"order.npy"))
    h.write_json(root/"ready.json",totals)


def pending(root,arm):
    return [(ds,seed,f"{ds}-{arm}-{seed}") for ds in h.DATASETS for seed in SEEDS
            if not h.available(root,f"{ds}-{arm}-{seed}")]


def proposals(root,deadline):
    train,val=h.read(root/"train.json"),h.read(root/"val.json")
    vec=h.vectors(root,"contriever")
    (root/"output").mkdir(exist_ok=True)
    for ds in h.DATASETS:
        if not any(d==ds for d,_,_ in pending(root,"paraset")):
            continue
        for row in train[ds]+val[ds]:
            row.update(q=vec[row["qi"]],p=vec[row["pi"]])
        for d,seed,key in pending(root,"paraset"):
            if ds!=d:
                continue
            model,losses=h.ps.train(ds,train[ds],seed,"cuda",epochs=6)
            ranks,sets=h.ps.predict(model,val[ds],h.BUDGET[ds],return_proposals=True)
            h.sc.attach_proposals(ce_path(root,ds,seed),sets)
            np.save(root/"output"/(key+"-sets.npy"),sets)
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
                      str(root/"output"/(key+".safetensors")))
            h.save_scores(root,key,ranks,dict(method="ParaSet replay",seed=seed,epochs=6,losses=losses,
                    dim=vec.shape[1],parameters=sum(p.numel() for p in model.parameters()),budget=h.BUDGET[ds]))
            print("Replayed",key,flush=True)
            if time.monotonic()>=deadline:
                return


def graphs(root,deadline):
    jobs=h.read(root/"graphs.json")
    val=h.read(root/"val.json")
    vec=h.vectors(root,"minilm")
    for ds in h.DATASETS:
        if not any(d==ds for d,_,_ in pending(root,"cage")):
            continue
        scores=np.concatenate([vec[r["pi"]]@vec[r["qi"]] for r in val[ds]])
        for d,pos,n in jobs:
            if ds!=d:
                continue
            todo=[(seed,root/"graphs"/f"{ds}-{pos}-{seed}.npy") for seed in SEEDS]
            if all(path.is_file() for _,path in todo):
                continue
            with np.load(root/"graphs"/f"{ds}-{pos}.npz",allow_pickle=False) as data:
                a={k:data[k] for k in data.files}
            a["relevance"]=scores[pos:pos+n]
            for seed,path in todo:
                if not path.is_file():
                    result=h.cage.score_batch(a,device="cuda",epochs=50,seed=seed)
                    temp=path.with_suffix(".part.npy")
                    np.save(temp,result)
                    temp.replace(path)
                    if time.monotonic()>=deadline:
                        return
        for seed in SEEDS:
            values=np.concatenate([np.load(root/"graphs"/f"{d}-{pos}-{seed}.npy")
                                   for d,pos,n in jobs if d==ds])
            h.save_scores(root,f"{ds}-cage-{seed}",values,dict(method="CAGE full-pool reconstruction",
                     seed=seed,epochs=50,parse="spaCy en_core_web_lg",coreference="nearest antecedent"))


def next_stage(root):
    if not (root/"ready.json").is_file():
        return "inputs"
    if any(not f.is_file() for _,_,f in h.jobs(root)):
        return "encode"
    if pending(root,"paraset"):
        return "paraset"
    if pending(root,"combined"):
        return "setce"
    if not (root/"graphs.json").is_file():
        return "graphs"
    return "cage" if pending(root,"cage") else "complete"


def gpu(root,stage,seconds=89):
    start=time.monotonic()
    deadline=start+seconds
    if stage=="encode":
        message=h.encode(root,"cuda",seconds)
    elif stage=="paraset":
        proposals(root,deadline)
        message=f"{8-len(pending(root,'paraset'))}/8 proposal fits"
    elif stage=="cage":
        graphs(root,deadline)
        n=len(list((root/"graphs").glob("*.npy")))
        message=f"{n}/{4*len(h.read(root/'graphs.json'))} CAGE batches"
    elif stage=="setce":
        while pending(root,"combined"):
            ds,seed,key=pending(root,"combined")[0]
            folder=ce_path(root,ds,seed)
            st=h.sc.step(folder,root/"minilm/model.safetensors",device="cuda",
                         seconds=max(1.,deadline-time.monotonic()))
            if st["done"]:
                for combined,arm in ((False,"setce"),(True,"combined")):
                    v,meta=h.sc.results(folder,combined=combined)
                    h.save_scores(root,f"{ds}-{arm}-{seed}",v,meta)
            message=(f"{8-len(pending(root,'combined'))}/8 SetCE pairs, {ds} {seed} "
                     f"{st['phase']} {st['progress']}/{st['total']}")
            print(message,flush=True)
            if time.monotonic()>deadline-6:
                break
    else:
        raise ValueError(stage)
    torch.cuda.synchronize()
    return dict(stage=stage,hardware=torch.cuda.get_device_name(),
                seconds=time.monotonic()-start,message=message)


def export(root,dest):
    folder=root/"output"
    records={f.stem:h.read(f) for f in folder.glob("*.json")}
    meta=dict(datasets=h.read(root/"pools.json"),gpu=h.read(root/"calls.json"),models=h.REGISTRY,
              spacy=h.SPACY,records=records,source={n:h.sha(Path(__file__).with_name(n)) for n in SOURCES},
              input_counts=h.read(root/"ready.json"),seeds=list(SEEDS),budget=h.BUDGET,
              training_counts={"qasper":2098,"musique":19938},torch=str(torch.__version__),
              tokenizers=tokenizers.__version__,numpy=np.__version__,
              qasper_revision=h.data.REVISION,musique_revision=h.mu.REVISION,status=next_stage(root))
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
        z.writestr("manifest.json",json.dumps(meta,indent=2,allow_nan=False))
        for f in folder.glob("*.npy"):
            z.write(f,"scores/"+f.name)
    return str(dest)


def run(root):
    torch.set_num_threads(1)
    h.setup(root)
    h.parse(root)
    inputs(root)
    path=root/"calls.json"
    while next_stage(root)!="complete":
        stat=gpu(root,next_stage(root))
        calls=h.read(path) if path.is_file() else []
        h.write_json(path,calls+[stat])
        print(stat,flush=True)
    print(export(root,root/"TAN-h4-repeats.zip"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,required=True)
    run(cli.parse_args().work.resolve())
