"""Private TAN QASPER and MuSiQue-Ans experiment. No test split, arbitrary input or paid backend."""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import spaces
import gradio as gr
import json
import time
import hashlib
import shutil
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import hf_hub_download
import tokenizers
import bridge_data as bd
import h3_run as br
import h3_musique as mu
import data
import contextual as ctx

ROOT = Path("/tmp/tan-h3")
CACHE = ROOT/"cache"
OUT = ROOT/"run"
CACHE.mkdir(exist_ok=True, parents=True)
OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)


def obtain(repo, rev, name, target, digest, kind="model"):
    if not target.is_file():
        src = hf_hub_download(repo_id=repo, filename=name, revision=rev, repo_type=kind)
        shutil.copyfile(src, target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Digest mismatch for "+name)


for name in ["model.safetensors","tokenizer.json"]:
    obtain(ctx.ENCODER,ctx.REVISION,name,CACHE/name,ctx.WEIGHTS[name])
for split in ("train","validation"):
    name = f"qasper-{split}.parquet"
    obtain("allenai/qasper",data.REVISION,f"qasper/{split}/0000.parquet",
           CACHE/name,data.MANIFEST[split][1],"dataset")

from bridge_encoder import MiniLM
encoder = MiniLM(CACHE/"model.safetensors").eval().to("cuda")
tok_config = json.loads((CACHE/"tokenizer.json").read_bytes())
tok_config["padding"] = None
tok_config["truncation"]["max_length"] = 256
configured = CACHE/"configured-tokenizer.json"
configured.write_text(json.dumps(tok_config), encoding="utf8")
tok = tokenizers.Tokenizer.from_file(str(configured))
del tok_config
if len(tok.encode("abc").ids) != 3 or len(tok.encode("abc "*300).ids) != 256:
    raise ValueError("Tokenizer padding or truncation mismatch")
BLOCK = 4096
MEM = {}


def prepare_inputs(dataset, cache):
    if dataset=="qasper":
        docs = dict(bd.documents(CACHE,False))
        texts = [t for block in docs.values() for t in bd.block_texts(block)]
        MEM[dataset] = docs
    else:
        for name, digest in mu.FILES.items():
            obtain(mu.REPO,mu.REVISION,name,CACHE/name,digest,"dataset")
        texts, MEM[dataset] = mu.build(CACHE)
    token_ids = []
    for start in range(0,len(texts),1024):
        token_ids.extend(t.ids for t in tok.encode_batch(texts[start:start+1024]))
    order = np.argsort([len(t) for t in token_ids], kind="stable")
    for offset in range(0,len(order),BLOCK):
        rows = [token_ids[j] for j in order[offset:offset+BLOCK]]
        x = np.zeros((len(rows),len(rows[-1])),dtype=np.int32)
        for j,t in enumerate(rows):
            x[j,:len(t)] = t
        np.save(cache/f"tokens-{offset}.npy",x)
    np.save(cache/"order.npy",order)
    print(dataset,"prepared",len(order),"encoder sequences",flush=True)


@spaces.GPU(duration=120)
def encode_gpu(dataset):
    start = time.monotonic()
    cache = CACHE/dataset
    n = len(np.load(cache/"order.npy"))
    with torch.inference_mode():
        for offset in range(0,n,BLOCK):
            dest = cache/f"vectors-{offset}.npy"
            if dest.exists():
                continue
            tokens = np.load(cache/f"tokens-{offset}.npy")
            out = []
            for i in range(0,len(tokens),128):
                x = tokens[i:i+128]
                ids = torch.from_numpy(x[:,:np.count_nonzero(x[-1])].copy()).long().to("cuda")
                out.append(encoder(ids).cpu().numpy())
            vec = np.concatenate(out)
            if not np.isfinite(vec).all() or not np.allclose(np.linalg.norm(vec,axis=1),1,atol=.001):
                raise ValueError("Invalid MiniLM vectors")
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp,vec)
            tmp.replace(dest)
            print(dataset,"encoded",offset+len(vec),n,flush=True)
            if time.monotonic()-start > 82:
                break
    torch.cuda.synchronize()
    return torch.cuda.get_device_name(), round(time.monotonic()-start,2)


def prepare_cpu(dataset, cache, out):
    order = np.load(cache/"order.npy")
    vectors = np.empty((len(order),384),dtype=np.float32)
    for offset in range(0,len(order),BLOCK):
        vectors[order[offset:offset+BLOCK]] = np.load(cache/f"vectors-{offset}.npy")
    raw = MEM[dataset]
    offset = 0
    for split in ("train","validation"):
        if dataset=="qasper":
            n = len(bd.block_texts(raw[split]))
            rows = list(bd.assemble(raw[split],vectors[offset:offset+n]))
            offset += n
            expected = (2098,439) if split=="train" else (888,217)
            if (len(rows),sum(bool(r["groups"]) for r in rows)) != expected:
                raise ValueError(split+" QASPER counts mismatch")
        else:
            rows = raw[split]
            for r in rows:
                p,q = vectors[r["pi"]],vectors[r["qi"]]
                cos = p @ q
                x = np.column_stack((r["base"],cos,cos-cos.mean())).astype(np.float32)
                r.update(p=p,q=q,x=x)
        lengths = [len(r["y"]) for r in rows]
        meta = [{k:r[k] for k in ("groups","singleton","pid")} for r in rows]
        np.savez(cache/(split+".npz"),lengths=lengths,q=np.stack([r["q"] for r in rows]),
                 **{k:np.concatenate([r[k] for r in rows]) for k in ("x","y","p","topic")})
        br.write_json(cache/(split+".json"),meta)
        if split=="validation":
            br.write_json(out/"labels.json",br.labels(rows))
    if dataset=="qasper" and offset!=len(vectors):
        raise ValueError("Text count mismatch")
    br.write_json(cache/"ready.json",dict(prepared=True))
    del MEM[dataset]


def load(dataset,split):
    cache = CACHE/dataset
    meta = json.loads((cache/(split+".json")).read_bytes())
    with np.load(cache/(split+".npz"),allow_pickle=False) as ar:
        cols = {k:ar[k] for k in ar.files}
    a = 0
    for j,r in enumerate(meta):
        n = cols["lengths"][j]
        r.update(q=cols["q"][j], **{k:cols[k][a:a+n] for k in ("x","y","p","topic")})
        a += n
    return meta


@spaces.GPU(duration=120)
def train_gpu(dataset):
    start = time.monotonic()
    out = OUT/dataset
    train = br.training_batches(dataset,load(dataset,"train"),"cuda")
    rows = load(dataset,"validation")
    val = br.make_batches(rows,"cuda",br.BATCH[dataset])
    for m,s in br.pending(out):
        br.fit_and_store(dataset,m,s,train,val,rows,out,"cuda")
        if time.monotonic()-start > 83:
            break
    torch.cuda.synchronize()
    return torch.cuda.get_device_name(),round(time.monotonic()-start,2)


def note(out,result,stage):
    path = out/"gpu.json"
    info = json.loads(path.read_bytes()) if path.exists() else []
    info.append(dict(stage=stage,hardware=result[0],seconds=result[1]))
    br.write_json(path,info)


def step(dataset):
    try:
        if dataset not in br.BATCH:
            raise ValueError("Unknown dataset")
        cache,out = CACHE/dataset,OUT/dataset
        for folder in (cache,out):
            folder.mkdir(exist_ok=True)
        if not (cache/"ready.json").exists():
            if dataset not in MEM or not (cache/"order.npy").exists():
                prepare_inputs(dataset,cache)
            blocks = list(range(0,len(np.load(cache/"order.npy")),BLOCK))
            if any(not (cache/f"vectors-{i}.npy").exists() for i in blocks):
                note(out,encode_gpu(dataset),"encoder")
                ready = sum((cache/f"vectors-{i}.npy").exists() for i in blocks)
                if ready<len(blocks):
                    return f"{ready}/{len(blocks)} embedding blocks complete. Resume to continue.",None
            prepare_cpu(dataset,cache,out)
        if br.pending(out):
            note(out,train_gpu(dataset),"training")
        left = br.pending(out)
        calls = json.loads((out/"gpu.json").read_bytes())
        if left:
            return f"{len(br.TASKS)-len(left)}/{len(br.TASKS)} fits saved. Resume to continue. GPU seconds {sum(r['seconds'] for r in calls):.1f}",None
        info = dict(data_revision=data.REVISION if dataset=="qasper" else mu.REVISION,
                    data_repo="allenai/qasper" if dataset=="qasper" else mu.REPO,
                    data_sha256={s:data.MANIFEST[s][1] for s in ("train","validation")} if dataset=="qasper" else mu.FILES,
                    encoder=ctx.ENCODER,encoder_revision=ctx.REVISION,token_limit=256,
                    training_questions=len(json.loads((cache/"train.json").read_bytes())),
                    gpu_calls=calls,texts_encoded=len(np.load(cache/"order.npy")),
                    tokenizer_version=tokenizers.__version__,gradio_version=gr.__version__)
        dest = br.export(dataset,out,info)
        return f"Complete. 35/35 fits and ten frozen interventions saved. GPU seconds {sum(r['seconds'] for r in calls):.1f}", str(dest)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"{type(e).__name__}: {str(e)[:420]}",None


import h3_external as ext


@spaces.GPU(duration=120)
def external_gpu():
    return ext.infer(CACHE/"external")


def external_step():
    try:
        cache,out = CACHE/"external", OUT/"external"
        out.mkdir(exist_ok=True)
        ext.prepare(cache,obtain)
        jobs = list(ext.targets(cache))
        path = out/"calls.json"
        if any(not f.exists() for _,_,f in jobs):
            calls = json.loads(path.read_bytes()) if path.exists() else []
            calls.append(external_gpu())
            br.write_json(path,calls)
        done = sum(f.exists() for _,_,f in jobs)
        if done<len(jobs):
            return f"{done}/{len(jobs)} external blocks saved. Resume to continue.",None
        return "Complete. Four frozen checkpoints scored on both validation pools.",ext.export(cache,out)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"{type(e).__name__}: {str(e)[:420]}",None


import h4_run as h4
H4=ROOT/"comparison"
H4.mkdir(exist_ok=True)


def failed():
    import traceback,sys
    traceback.print_exc()
    return str(sys.exc_info()[0].__name__)+" "+str(sys.exc_info()[1])[:360]


def graphs():
    try:
        h4.setup(H4)
        return h4.parse(H4)
    except Exception:
        return failed()


def prepare4():
    try:
        if not (H4/"pools.json").exists():
            return "Start graph parsing first and retry after the validation inputs are ready."
        h4.inputs(H4)
        return "Ready for GPU. Unique inputs "+json.dumps(h4.read(H4/"ready.json"))
    except Exception:
        return failed()


@spaces.GPU(duration=120)
def allocated(stage):
    return h4.run_gpu(H4,stage)


def step4():
    try:
        stage=h4.next_stage(H4)
        details=[]
        if stage=="inputs":
            return "Start input preparation first.",None
        path=H4/"calls.json"
        if stage=="retrieval":
            h4.pair_paths(H4)
            stage=h4.next_stage(H4)
        if stage not in ("complete","graphs"):
            stat=allocated(stage)
            calls=h4.read(path) if path.exists() else []
            calls.append(stat)
            h4.write_json(path,calls)
            details.append(stat["message"])
            print(stat,flush=True)
        if h4.next_stage(H4)=="retrieval":
            h4.pair_paths(H4)
        stage=h4.next_stage(H4)
        sp=h4.read(H4/"parsing.json") if (H4/"parsing.json").exists() else []
        if sp:
            details.append(f"Parsed {len(sp)} graph batches.")
        details.append(f"Next {stage}. GPU seconds {sum(c['seconds'] for c in h4.read(path)):.2f}")
        dest=h4.export(H4,OUT/("TAN-h4-"+stage+".zip")) if (H4/"output").exists() else None
        return " ".join(details),dest
    except Exception:
        return failed(),None


def save4():
    if h4.next_stage(H4)=="complete":
        return h4.checkpoint_zip(H4,OUT/"TAN-h4-weights.zip")
    return None


with gr.Blocks(title="TAN hybrid") as demo:
    gr.Markdown("## Fixed-pool adaptations · QASPER and MuSiQue\nCAGE reconstruction, BEAR retrieval proxy, Contriever ParaSet and MiniLM SetCE. Training and validation only.")
    with gr.Row():
        with gr.Column():
            g4=gr.Button("Parse CAGE graphs")
            sg=gr.Textbox(label="Parsing report",lines=2)
        with gr.Column():
            p4=gr.Button("Prepare model inputs")
            sp=gr.Textbox(label="Inputs report",lines=2)
    b4=gr.Button("Run or resume comparisons",variant="primary")
    sb=gr.Textbox(label="Comparison report",lines=2)
    fb=gr.File(label="Comparison scores and manifest")
    g4.click(graphs,[],sg,concurrency_id="parser",concurrency_limit=1)
    p4.click(prepare4,[],sp,concurrency_id="preprocess",concurrency_limit=1)
    b4.click(step4,[],[sb,fb],concurrency_id="study",concurrency_limit=1)
    ck=gr.Button("Save trained comparison weights")
    fc=gr.File(label="Comparison weights")
    ck.click(save4,[],fc,concurrency_id="study",concurrency_limit=1)
    gr.Markdown("# TAN hybrid evidence retrieval\nDevelopment only. Seven models, five matched seeds per dataset. Each click resumes from disk and requests at most one encoding and one training allocation, each capped at 120 seconds.")
    btn_ext = gr.Button("Run or resume 2026 controls",variant="primary")
    status_ext = gr.Textbox(label="External report",lines=2)
    file_ext = gr.File(label="External scores on both datasets")
    btn_ext.click(external_step,[],[status_ext,file_ext],concurrency_id="study",concurrency_limit=1)
    def register(dataset, name):
        btn = gr.Button(f"Run or resume {name}",variant="primary")
        status = gr.Textbox(label=name+" report",lines=2)
        output = gr.File(label=name+" scores and checkpoints")
        btn.click(lambda: step(dataset),[],[status,output],concurrency_id="study",concurrency_limit=1)
    register("qasper","QASPER")
    register("musique","MuSiQue")
demo.queue().launch(allowed_paths=[str(OUT)],show_error=True)
