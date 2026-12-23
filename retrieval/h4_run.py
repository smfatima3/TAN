"""Matched fixed-pool adaptations of CAGE, BEAR, ParaSet and SetCE.

All GPU stages use atomic checkpoints and take a local workspace path. The
Space and notebook have the same stages. The data loader only uses train
and validation. Evaluation labels are used for hash alignment and scoring.
"""
import hashlib
import json
from pathlib import Path
import shutil
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
import tokenizers

import bridge_data as bd
from bridge_encoder import MiniLM
import contextual as ctx
import data
import h3_candidates as pool
import h3_musique as mu
import h3_recent as recent
from h3_run import BUDGET, SEEDS, write_json
import h4_bear as bear
import h4_bge as dense
import h4_cage as cage
import h4_paraset as ps
import h4_setce as sc

DATASETS = ("qasper", "musique")
BLOCK = 2048
MODEL_ORDER = ("minilm","contriever","ettin","bge")
SPACY_WHEEL = "en_core_web_lg-any-py3-none-any.whl"
SPACY = ("spacy/en_core_web_lg", "557bf758b8b070251eef3a62dd5442e72e72e2ce",
         {SPACY_WHEEL:"ab70aeb6172cde82508f7739f35ebc9918a3d07debeed637403c8f794ba3d3dc"})
REGISTRY = dict(
    minilm=(ctx.ENCODER,ctx.REVISION,{k:ctx.WEIGHTS[k] for k in ("tokenizer.json","model.safetensors")}),
    contriever=(dense.CONTRIEVER_REPO,dense.CONTRIEVER_REVISION,dense.CONTRIEVER_FILES),
    bge=(dense.REPO,dense.REVISION,dense.FILES),
    ettin=tuple(recent.MODELS["ettin"][k] for k in ("repo","revision","files")))
SOURCES = ["h4_run.py","h4_paraset.py","h4_setce.py","h4_bge.py","h4_cage.py","h4_bear.py",
           "h3_run.py","h3_candidates.py","h3_musique.py","h3_recent.py","models.json",
           "bridge_encoder.py","bridge_model.py","bridge_data.py","bridge_report.py","bridge_run.py",
           "contextual.py","data.py","h3_model.py","v2_model.py","v2_sets.py","h3_sets.py"]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(repo, rev, name, dest, digest, kind="model"):
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        src = hf_hub_download(repo_id=repo,revision=rev,filename=name,repo_type=kind)
        tmp = dest.with_suffix(".part")
        shutil.copyfile(src,tmp)
        tmp.replace(dest)
    if sha(dest)!=digest:
        raise ValueError("Digest mismatch "+name)


def weights(folder,spec):
    repo,rev,files=spec
    for name,digest in files.items():
        fetch(repo,rev,name,folder/name,digest)


def validation(root):
    dest = root/"data"
    for split in ("validation",):
        fetch("allenai/qasper",data.REVISION,f"qasper/{split}/0000.parquet",dest/f"qasper-{split}.parquet",
              data.MANIFEST[split][1],"dataset")
    name="musique_ans_v1.0_dev.jsonl"
    fetch(mu.REPO,mu.REVISION,name,dest/name,mu.FILES[name],"dataset")
    return pool.pools(dest,dest)


def setup(root):
    """Materialize the validation order and label digests before any predictions."""
    root.mkdir(exist_ok=True,parents=True)
    if (root/"pools.json").exists():
        return
    groups=validation(root)
    write_json(root/"eval.json",{ds:[[q,ps] for q,ps,_,_ in rows] for ds,rows in groups.items()})
    write_json(root/"pools.json",pool.digests(groups))


def parse(root):
    """CPU-only stage. Use the original spaCy model, retaining every candidate."""
    if (root/"graphs.json").exists():
        return "Graphs ready"
    import spacy
    sub=root/"graphs"
    weights(sub,SPACY)
    with ZipFile(sub/SPACY_WHEEL) as w:
        for n in w.namelist():
            if n.startswith("en_core_web_lg/en_core_web_lg-3.7.1/") and ".." not in Path(n).parts:
                w.extract(n,sub)
    nlp=spacy.load(sub/"en_core_web_lg/en_core_web_lg-3.7.1")
    groups=read(root/"eval.json")
    # All candidates are parsed. Relevance is filled later from the encoder.
    base={ds:np.zeros(sum(len(r[1]) for r in rows),np.float32) for ds,rows in groups.items()}
    meta=[]
    for ds,pos,arr in cage.prepare(groups,base,nlp=nlp,batch_size=64,cache_size=8000):
        np.savez(sub/f"{ds}-{pos}.npz",**arr)
        meta.append([ds,pos,len(arr["relevance"])])
        write_json(root/"parsing.json",meta)
        print("Graph",ds,pos,len(arr["relevance"]),flush=True)
    write_json(root/"graphs.json",meta)
    return f"Parsed {len(meta)} batches with en_core_web_lg"


def training(root,intern):
    cache=root/"data"
    fetch("allenai/qasper",data.REVISION,"qasper/train/0000.parquet",cache/"qasper-train.parquet",
          data.MANIFEST["train"][1],"dataset")
    name="musique_ans_v1.0_train.jsonl"
    fetch(mu.REPO,mu.REVISION,name,cache/name,mu.FILES[name],"dataset")
    rows={ds:[] for ds in DATASETS}
    for _,_,pairs,items in dict(bd.documents(cache))["train"]:
        pi=[intern(p) for _,p in pairs]
        for q,hits,groups,_ in items:
            rows["qasper"].append(dict(qi=intern(q),pi=pi,groups=groups,y=[int(i in hits) for i in range(len(pi))]))
    texts,raw=mu.build(cache)
    for r in raw["train"]:
        rows["musique"].append(dict(qi=intern(texts[r["qi"]]),pi=[intern(texts[i]) for i in r["pi"]],
                                     groups=r["groups"],y=r["y"].tolist()))
    if [len(rows[ds]) for ds in DATASETS]!=[2098,19938]:
        raise ValueError("Training alignment")
    return rows


def blocks(folder,ids):
    order=np.argsort(list(map(len,ids)),kind="stable")
    for i in range(0,len(order),BLOCK):
        block=[ids[j] for j in order[i:i+BLOCK]]
        x=np.zeros((len(block),len(block[-1])),dtype=np.int32)
        for j,line in enumerate(block):
            x[j,:len(line)]=line
        np.savez(folder/f"x-{i}.npz",x=x,lens=np.array(list(map(len,block)),dtype=np.int32))
    np.save(folder/"order.npy",order)
    print("Tokenized",folder.name,len(order),flush=True)


def inputs(root):
    """Pre-tokenize outside GPU allocations. Keep training and inference separate."""
    if (root/"ready.json").exists():
        return
    raw=read(root/"eval.json")
    index={}
    def intern(t):
        return index.setdefault(t,len(index))
    val={ds:[dict(qi=intern(q),pi=[intern(t) for t in ps]) for q,ps in rows] for ds,rows in raw.items()}
    n_eval=len(index)
    train=training(root,intern)
    write_json(root/"train.json",train)
    write_json(root/"val.json",val)
    texts=list(index)
    summary={}
    for name in MODEL_ORDER:
        folder=root/name
        weights(folder,REGISTRY[name])
        if not (folder/"order.npy").exists():
            if name=="minilm":
                tok=tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
                tok.no_padding()
                tok.enable_truncation(max_length=256)
                ids=[x.ids for i in range(0,len(texts),512) for x in tok.encode_batch(texts[i:i+512])]
                for ds in DATASETS:
                    path=root/("ce-"+ds)
                    if not (path/"prepared.json").exists():
                        sc.prepare(ds,train[ds],val[ds],ids,path,seed=42,limit=None,epochs=1)
                ids=ids[:n_eval]
            elif name=="ettin":
                items,lookup=pool.inputs({ds:[(q,ps,None,None) for q,ps in rows] for ds,rows in raw.items()},name,"")
                ids,_=recent.tokenize(name,folder,items)
                np.savez(folder/"lookup.npz",**lookup)
            elif name=="contriever":
                ids=dense.tokenize(folder,texts)
            else:
                units=dict.fromkeys(texts[:n_eval])
                units={t:i for i,t in enumerate(units)}
                sentences={}
                for rows in raw.values():
                    for _,ps in rows:
                        for p in ps:
                            if p not in sentences:
                                sentences[p]=[units.setdefault(s,len(units)) for s in bear.sentences(p)]
                write_json(folder/"sent.json",sentences)
                ids=dense.tokenize(folder,list(units))
            blocks(folder,ids)
            del ids
        summary[name]=len(np.load(folder/"order.npy"))
    write_json(root/"ready.json",summary)


def jobs(root):
    for name,n in read(root/"ready.json").items():
        for i in range(0,n,BLOCK):
            yield name,i,root/name/f"v-{i}.npy"


@torch.inference_mode()
def encode(root,device,seconds):
    deadline=time.monotonic()+seconds
    current=None
    for name,i,path in jobs(root):
        if path.exists():
            continue
        folder=path.parent
        if name!=current:
            if name=="minilm":
                net=MiniLM(folder/"model.safetensors")
                pad=0
            elif name=="ettin":
                net=recent.Native(name,folder)
                pad=net.pad_id
            else:
                net=dense.Native(folder,contriever=name=="contriever")
                pad=net.pad_id
                if device=="cuda":
                    net=net.bfloat16()
            net=net.eval().to(device)
            current=name
        with np.load(folder/f"x-{i}.npz",allow_pickle=False) as a:
            x,lens=a["x"],a["lens"]
        out=[]
        batch=48 if name=="ettin" else 96
        for j in range(0,len(x),batch):
            size=lens[j:j+batch]
            width=int(size[-1])
            ids=torch.from_numpy(x[j:j+batch,:width].copy()).long().to(device)
            live=torch.arange(width,device=device)[None,:] < torch.as_tensor(size,device=device)[:,None]
            ids=ids.masked_fill(~live,pad)
            z=net(ids) if name=="minilm" else net(ids,live)
            out.append(z.float().cpu().numpy())
        vs=np.concatenate(out)
        if not np.isfinite(vs).all():
            raise ValueError(name+" nonfinite embedding")
        temp=path.with_suffix(".part.npy")
        np.save(temp,vs)
        temp.replace(path)
        if time.monotonic()>deadline:
            break
    return f"Encoded {sum(f.exists() for _,_,f in jobs(root))}/{len(list(jobs(root)))} blocks"


def vectors(root,name):
    folder=root/name
    order=np.load(folder/"order.npy")
    buf=None
    for i in range(0,len(order),BLOCK):
        v=np.load(folder/f"v-{i}.npy")
        if buf is None:
            buf=np.empty((len(order),*v.shape[1:]),np.float32)
        buf[order[i:i+len(v)]]=v
    return buf


def save_scores(root,key,scores,meta):
    folder=root/"output"
    folder.mkdir(exist_ok=True)
    if scores.ndim!=1 or not np.isfinite(scores).all():
        raise ValueError(key+" invalid scores")
    path=folder/(key+".npy")
    np.save(path,scores.astype(np.float32))
    write_json(folder/(key+".json"),dict(**meta,count=len(scores),digest=sha(path)))


def available(root,key):
    return (root/"output"/(key+".json")).exists()


def pair_paths(root):
    if available(root,"musique-bear"):
        return
    val=read(root/"val.json")
    raw=read(root/"eval.json")
    sections=bear.qasper_sections(root/"data")
    sent=read(root/"bge/sent.json")
    mini=vectors(root,"minilm")
    bg=vectors(root,"bge")
    with np.load(root/"ettin/lookup.npz",allow_pickle=False) as a:
        pairs=pool.scores("ettin",vectors(root,"ettin"),a)
    for ds in DATASETS:
        offset=0
        base,tree,direct=[],[],[]
        for (q,texts),r in zip(raw[ds],val[ds],strict=True):
            qi,pi=r["qi"],r["pi"]
            base.append(mini[pi]@mini[qi])
            direct.append(bg[pi]@bg[qi])
            tree.append(bear.scores(texts,bg[qi],bg[pi],pairs[ds][offset:offset+len(pi)],
                        dataset=ds,sections=sections[tuple(texts)] if ds=="qasper" else None,
                        sentence_vecs=[bg[sent[t]] for t in texts]))
            offset+=len(pi)
        save_scores(root,ds+"-minilm",np.concatenate(base),dict(method="MiniLM dense"))
        save_scores(root,ds+"-bge",np.concatenate(direct),dict(method="BGE-M3 dense"))
        save_scores(root,ds+"-ettin",pairs[ds],dict(method="Ettin pair scorer"))
        save_scores(root,ds+"-bear",np.concatenate(tree),
                    dict(method="BEAR-inspired retrieval proxy",sections=(ds=="qasper"),
                         sentences=True,exploration="Ettin",summaries="centroids",budget=BUDGET[ds]))


def runs():
    return [(ds,seed,f"{ds}-paraset-{seed}") for seed in SEEDS for ds in DATASETS]


def para(root,device,seconds):
    deadline=time.monotonic()+seconds
    train,val=read(root/"train.json"),read(root/"val.json")
    vec=vectors(root,"contriever")
    for ds in DATASETS:
        base=np.concatenate([vec[r["pi"]]@vec[r["qi"]] for r in val[ds]])
        save_scores(root,ds+"-contriever",base,dict(method="Contriever dot product"))
        if all(available(root,key) for name,_,key in runs() if name==ds):
            continue
        for r in train[ds]+val[ds]:
            r.update(q=vec[r["qi"]],p=vec[r["pi"]])
        for name,seed,key in runs():
            if name!=ds or available(root,key):
                continue
            model,losses=ps.train(ds,train[ds],seed,device,epochs=6)
            ranks,sets=ps.predict(model,val[ds],BUDGET[ds],return_proposals=True)
            if seed==42:
                sc.attach_proposals(root/("ce-"+ds),sets)
                np.save(root/"output"/(key+"-sets.npy"),sets)
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
                      str(root/"output"/(key+".safetensors")))
            save_scores(root,key,ranks,dict(method="ParaSet fixed budget",seed=seed,epochs=6,losses=losses,
                        dim=vec.shape[1],parameters=sum(p.numel() for p in model.parameters()),budget=BUDGET[ds]))
            print("Completed",key,flush=True)
            if time.monotonic()>deadline:
                return
        del train[ds],val[ds]


def graph(root,device,seconds):
    deadline=time.monotonic()+seconds
    jobs=read(root/"graphs.json")
    for ds in DATASETS:
        if available(root,ds+"-cage"):
            continue
        base=np.load(root/"output"/(ds+"-minilm.npy"))
        scores=np.full(len(base),np.nan,dtype=np.float32)
        for d,pos,n in jobs:
            if ds!=d:
                continue
            sub=root/"graphs"/f"{ds}-{pos}.npy"
            if not sub.exists():
                with np.load(sub.with_suffix(".npz"),allow_pickle=False) as data:
                    a={k:data[k] for k in data.files}
                a["relevance"]=base[pos:pos+n]
                result=cage.score_batch(a,device=device,epochs=50,seed=42)
                np.save(sub.with_suffix(".tmp.npy"),result)
                sub.with_suffix(".tmp.npy").replace(sub)
                print("Graph fit",ds,pos,n,flush=True)
            scores[pos:pos+n]=np.load(sub)
            if time.monotonic()>deadline:
                return
        save_scores(root,ds+"-cage",scores,dict(method="CAGE full-pool reconstruction",
                    epochs=50,seed=42,parse="spaCy en_core_web_lg",coreference="nearest antecedent"))


def cross(root,ds,device,seconds):
    folder=root/("ce-"+ds)
    status=sc.step(folder,root/"minilm/model.safetensors",device=device,seconds=seconds)
    if status["done"]:
        for combined,name in [(False,"setce"),(True,"combined")]:
            scores,meta=sc.results(folder,combined=combined)
            save_scores(root,ds+"-"+name,scores,meta)
    return f"{ds} SetCE {status['phase']} {status['progress']}/{status['total']}"


def next_stage(root):
    if not (root/"ready.json").exists():
        return "inputs"
    if any(not dest.exists() for _,_,dest in jobs(root)):
        return "encode"
    if not available(root,"musique-bear"):
        return "retrieval"
    if any(not available(root,key) for _,_,key in runs()):
        return "paraset"
    if (root/"graphs.json").exists() and not available(root,"musique-cage"):
        return "cage"
    for ds in DATASETS:
        if not available(root,ds+"-combined"):
            return ds
    return "complete" if available(root,"musique-cage") else "graphs"


def run_gpu(root,stage,device="cuda",seconds=76):
    start=time.monotonic()
    if stage=="encode":
        message=encode(root,device,seconds)
    elif stage=="paraset":
        para(root,device,seconds)
        message=f"ParaSet {sum(available(root,k) for _,_,k in runs())}/10 fits"
    elif stage=="cage":
        graph(root,device,seconds)
        message=f"CAGE {len(list((root/'graphs').glob('*.npy')))}/{len(read(root/'graphs.json'))} batches"
    elif stage in DATASETS:
        message=cross(root,stage,device,seconds)
    else:
        raise ValueError(stage)
    if device=="cuda":
        torch.cuda.synchronize()
    return dict(stage=stage,hardware=torch.cuda.get_device_name() if device=="cuda" else "cpu",
                seconds=time.monotonic()-start,message=message)


def export(root,dest):
    folder=root/"output"
    records={f.stem:read(f) for f in folder.glob("*.json")}
    meta=dict(datasets=read(root/"pools.json"),gpu=read(root/"calls.json"),models=REGISTRY,spacy=SPACY,
              records=records,source={n:sha(Path(__file__).with_name(n)) for n in SOURCES},
              input_counts=read(root/"ready.json"),seeds=list(SEEDS),budget=BUDGET,
              training_counts={"qasper":2098,"musique":19938},torch=str(torch.__version__),
              tokenizers=tokenizers.__version__,numpy=np.__version__,
              qasper_revision=data.REVISION,musique_revision=mu.REVISION,status=next_stage(root))
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
        z.writestr("manifest.json",json.dumps(meta,indent=2,allow_nan=False))
        for f in folder.glob("*.npy"):
            z.write(f,"scores/"+f.name)
    return str(dest)


def checkpoint_zip(root,dest):
    with ZipFile(dest,"w") as z:
        for f in (root/"output").glob("*.safetensors"):
            z.write(f,f.name)
        for ds in DATASETS:
            f=root/("ce-"+ds)/"setce.safetensors"
            if f.is_file():
                z.write(f,ds+"-setce.safetensors")
    return str(dest)
