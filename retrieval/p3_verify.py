"""Phase 3 offline archive audit. Never extracts or imports checkpoint content.

python retrieval/p3_verify.py TAN-p3-wiki.zip --dataset wiki \
    --output analysis/wiki/verification.json --sha256 DIGEST --require-reader
Pass --gate TAN-p3-gate.zip to bind the final data to the CPU preflight.
Requires NumPy and the matching local study code.
"""
import argparse, ast, hashlib, io, json, math, re, struct
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SEEDS = [42,73,101,151,211]
JOBS = [[a,s] for s in SEEDS for a in ("control","revised")] + [["source",s] for s in SEEDS]
SIZES = {"wiki":(8000,2000,500),"hotpot":(12000,3000,750)}
GROUPS = set("tokens text adapter node reader sender temperature edge partner pair".split())
ALL = GROUPS | {"encoder_embeddings"} | {"encoder_layer_"+str(i) for i in range(12)}
READER = ["control_joint","revised_joint","phase1","source","trees","tree_hybrid"]
SOURCE = {n+".py" for n in """
    analyze_h3 analyze_h4 analyze_h5 analyze_h6 analyze_repeats bridge_data bridge_encoder
    bridge_model bridge_report bridge_run contextual data h10_data h10_model h10_reader
    h10_run h11_model h11_run h3_model h3_musique h3_run h3_sets h4_paraset h5_data
    h5_links h5_model h5_run h6_diagnostics h6_hotpot h6_run h6_setce
    h7_joint h7_run h8_run h9_data h9_encoder h9_finetune h9_run tree_control v2_model
    v2_sets p1_features p1_model p1_pair p2_data p2_net p2_full p3_split p3_data
    p3_loss p3_teacher p3_pilot p3_run app
""".split()}
MB = 1024**2


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def pins(name):
    """Read pinned constants from the local source without running it."""
    tree=ast.parse(Path(__file__).with_name(name+".py").read_bytes())
    out={}
    for t in tree.body:
        if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name):
            try:
                out[t.targets[0].id]=ast.literal_eval(t.value)
            except (TypeError,ValueError):
                pass
    return out


class Archive:
    def __init__(self,z):
        self.z=z
        self.hashes={}
        check(len(set(z.namelist()))==len(z.namelist()),"Duplicate ZIP member")

    def read(self,key,expected=None):
        check(self.z.getinfo(key).file_size<64*MB,"Oversized "+key)
        raw=self.z.read(key)
        self.hashes[key]=hashlib.sha256(raw).hexdigest()
        if expected is not None:
            check(expected==self.hashes[key],"Hash "+key)
        if key.endswith(".json"):
            return json.loads(raw)
        with io.BytesIO(raw) as fp:
            if key.endswith(".npy"):
                return np.load(fp,allow_pickle=False)
            with ZipFile(fp) as nested:
                check(sum(i.file_size for i in nested.infolist())<128*MB and
                      len(set(nested.namelist()))==len(nested.namelist()),"Invalid NPZ "+key)
            fp.seek(0)
            with np.load(fp,allow_pickle=False) as z:
                return dict(z)

    def weight(self,key,params,expected):
        """Stream FP32 safetensors, including the 133 MB encoder payload."""
        h=hashlib.sha256()
        with self.z.open(key) as fp:
            prefix=fp.read(8)
            width,=struct.unpack("<Q",prefix)
            check(0<width<=MB and self.z.getinfo(key).file_size==8+width+params*4,"Size "+key)
            raw=fp.read(width)
            h.update(prefix)
            h.update(raw)
            tensors=json.loads(raw)
            tensors.pop("__metadata__",None)
            at=0
            for t in sorted(tensors.values(),key=lambda x:x["data_offsets"][0]):
                lo,hi=t["data_offsets"]
                check(t["dtype"]=="F32" and lo==at and hi>=lo and
                      hi-lo==4*math.prod(t["shape"]),"Layout "+key)
                at=hi
            check(at==4*params,"Parameter count "+key)
            for chunk in iter(lambda:fp.read(MB),b""):
                h.update(chunk)
                check(np.isfinite(np.frombuffer(chunk,dtype="<f4")).all(),"Nonfinite "+key)
        self.hashes[key]=h.hexdigest()
        check(h.hexdigest()==expected,"Hash "+key)


def sample(types,seed,revised):
    """Independent replay of capped square-root quotas and shuffles."""
    rng=np.random.default_rng(seed)
    if not revised:
        return rng.permutation(len(types))
    labels,counts=np.unique(types,return_counts=True)
    root=np.sqrt(counts)
    delta=.5*(len(types)*root/root.sum()-counts)
    up,down=np.clip(delta,0,4*counts),np.maximum(-delta,0.)
    if down.sum():
        down*=up.sum()/down.sum()
    quotas=counts+up-down
    n=np.floor(quotas).astype(int)
    for i in sorted(range(len(n)),key=lambda j:n[j]-quotas[j])[:len(types)-sum(n)]:
        n[i]+=1
    draws=[]
    for label,goal in zip(labels,n):
        rows=np.flatnonzero(types==label)
        while goal>0:
            draws.append(rng.permutation(rows)[:goal])
            goal-=len(rows)
    return rng.permutation(np.concatenate(draws))


def preflight(a,ds,gate):
    tr,n,v=SIZES[ds]
    ready=a.read("ready.json")
    spec=dict(dataset=ds,protocol="P3",train=tr,questions=n,seeds=SEEDS,jobs=JOBS,
              encoder="bge",warm_epochs=6,warm_batch=256,warm_lr=.002,joint_epochs=1,
              joint_batch=64,transformer_lr=1.e-5,head_lr=2.e-4)
    for k,x in spec.items():
        check(ready[k]==x,"Configuration "+k)
    check(set(ready["source"])==SOURCE,"Source file set")
    for k,d in ready["source"].items():
        check(digest(Path(__file__).with_name(k))==d,"Source file "+k)
    enc=a.read("encoding.json")
    ref=pins("h9_encoder")
    check(enc["pinned"]==list(ref["MODELS"]["bge"]) and enc["query_prefix"]==ref["PREFIX"]
          and (enc["query_limit"],enc["passage_limit"])==(32,96),"BGE inputs")
    split=a.read("split.json")
    info=a.read("pilot.json")
    check(info["split"]==a.hashes["split.json"] and info["valid"]==v and info["train"]==tr-v
          and info["seeds"]==SEEDS[:3],"Pilot split")
    check(set(info["means"])==set(info["by_seed"])=={"control","hard","balanced","distill","revised"},
          "Pilot arms")
    for k,values in info["by_seed"].items():
        x=np.asarray(values)
        check(x.shape==(3,2) and np.isfinite(x).all() and np.allclose(x.mean(0),info["means"][k])
              and (x>=0).all() and (x[:,0]<=100).all(),"Pilot values "+k)
    teacher=a.read("teacher.npz",info["teacher_weights"])
    check(all(np.isfinite(x).all() for x in teacher.values()) and
          int(teacher["tree__width"])==27 and int(teacher["conditional__width"])==63
          and int(teacher["pair__seed"])==42 and teacher["pair__losses"].shape==(10,),
          "Teacher parameters")
    if gate:
        with ZipFile(gate) as z:
            pre=Archive(z)
            report=pre.read("gate.json")
            check(report["passed"] is True and report["reports"][ds]==info,"Pilot decision")
            for name in ("ready.json","split.json","encoding.json","pilot.json"):
                pre.read(ds+"/"+name,a.hashes[name])
    return ready,split


def alignment(ds,split,rows,s):
    tr,n,v=SIZES[ds]
    ref=pins("h10_data" if ds=="wiki" else "h6_hotpot")
    check(split["dataset"]==ds and split["salt"]==pins("p3_split")["SALT"] and
          split["fresh_eligible"]>=n and split["source"]==ref["REPO"] and
          split["revision"]==ref["REVISION"] and split["files"]==ref["FILES"],"Dataset pin")
    old=pins("h11_run")["EXPECTED"][ds]
    keys={"prior_ids","prior_normalized_questions","ids","normalized_questions","normalized_title_body"}
    if ds=="wiki":
        keys.add("normalized_bodies")
        check(all(split["prior_"+k]==old[k] for k in ("train","test")),"Prior 2Wiki cohorts")
        allowed={"comparison","compositional","inference"}
    else:
        check(split["prior_official_dev"]==7405 and split["prior_inputs_sha256"]==
              {k:old[k]["input_sha256"] for k in ("train","holdout")},"Prior HotpotQA cohorts")
        allowed={"bridge","comparison"}
    check(split["overlap"]==dict.fromkeys(keys,0),"Overlap audit")
    t=s["train_types"]
    check(t.shape==(tr,) and s["types"].shape==(n,) and (set(t)|set(s["types"]))<=allowed,
          "Type coverage")
    for key,types in (("train",t),("test",s["types"]),("pilot_fit",t[:-v]),("pilot_valid",t[-v:])):
        stats=split[key]
        check(stats["questions"]==len(types) and stats["types"]==dict(Counter(types.tolist()))
              and 4*len(types)<=stats["candidates"]<=10*len(types),"Partition "+key)
        for field in ("ids_sha256","questions_sha256"):
            check(re.fullmatch("[a-f0-9]{64}",stats[field]),"Malformed split digest")
    check(split["pilot_fit"]["candidates"]+split["pilot_valid"]["candidates"]
          ==split["train"]["candidates"],"Pilot candidate counts")
    ids=[row["qid"] for row in rows]
    check(len(ids)==len(set(ids))==n and len({r["cluster"] for r in rows})==n and
          hashlib.sha256("\n".join(ids).encode()).hexdigest()==split["test"]["ids_sha256"],"Question order")
    check(s["lengths"].shape==(n,) and sum(s["lengths"])==split["test"]["candidates"]
          and s["y"].shape==(n,10) and np.array_equal(s["seeds"],SEEDS),"Score axes")
    order=np.full((n,10),-1,int)
    for i,row in enumerate(rows):
        m=row["n"]
        check(row["pid"]==i and 4<=m<=10 and s["lengths"][i]==m and
              row["gold"]==np.flatnonzero(s["y"][i]).tolist() and len(row["gold"])==2 and
              max(row["gold"])<m and row["groups"]==[row["gold"]] and
              sorted(row["order"])==list(range(m)),"Evidence alignment row "+str(i))
        order[i,:m]=row["order"]
    return order


def reader_alignment(a,s,order):
    reader=a.read("reader.npz")
    info=a.read("reader.json")
    packed=a.read("packed.json")
    ref=pins("h10_reader")
    check(all(info[k]==ref[c] for k,c in (("model","MODEL"),("revision","REVISION"),("sha256","SHA"))),
          "Reader pin")
    pairs=np.concatenate([s[k] for k in READER])
    raw=np.take_along_axis(order[None],pairs,axis=-1)
    check(packed["order"]==READER and packed["shape"]==list(raw.shape)
          and np.array_equal(raw,reader["top2"]) and (raw>=0).all(),"Reader evidence")
    check(info["methods"]==22 and info["questions"]==len(order) and
          np.array_equal(reader["metrics"],s["qa"]) and np.array_equal(reader["yesno"],s["yesno"])
          and np.array_equal(reader["unique_metrics"][reader["index"]],s["qa"]),"Reader alignment")


def check_job(a,s,ds,arm,seed,compact):
    prefix=f"checkpoints/{arm}_{seed}"
    m=a.read(prefix+".json")
    check((m["seed"],m["arm"])==(seed,arm),"Job order "+prefix)
    hashes=m["hashes"]
    i=SEEDS.index(seed)
    if arm=="source":
        check(len(m["loss"])==6 and np.isfinite(m["loss"]).all() and np.isfinite(m["change"])
              and m["change"]>0,"Source fit "+prefix)
        check(np.array_equal(a.read(prefix+".npy",hashes[".npy"]),s["source_scores"][i]),
              "Source scores "+prefix)
        a.weight(prefix+".safetensors",29519,hashes[".safetensors"])
        return m
    tr,n,_=SIZES[ds]
    warm=a.read(prefix+".warm.json")
    check(m["steps"]==math.ceil(tr/64) and m["examples"]==tr and len(warm["loss"])==6
          and np.isfinite(warm["loss"]+[m["joint_loss"]]).all() and m["encoder"]=="bge"
          and m["parameters"]==543803 and m["encoder_parameters"]==33212160,"Joint fit "+prefix)
    for values,keys in ((warm["change"],GROUPS),(m["change"],ALL),(m["first_gradient"],ALL)):
        check(set(values)==keys and all(np.isfinite(x) and x>0 for x in values.values()),
              "Gradient or change "+prefix)
    types=s["train_types"]
    ids=a.read(prefix+".ids.npy")
    check(ids.dtype.kind in "iu" and np.array_equal(ids,sample(types,seed,arm=="revised")),
          "Sampled examples "+prefix)
    visits=np.bincount(ids,minlength=tr)
    check(visits.max()<=5,"Sampling cap "+prefix)
    m["draws"]=dict(distinct=int((visits>0).sum()),maximum=int(visits.max()),
                    types=dict(Counter(types[ids].tolist())))
    m["warm"]=warm
    part=a.read(prefix+".npz",hashes[".npz"])
    check(set(part)=={"first","second","joint","warm","set"} and
          all(np.array_equal(v,s[arm+"_"+k][i]) for k,v in part.items()),"Per-fit scores "+prefix)
    for key in ("first","second"):
        check(part[key].shape==(n,10) and np.isfinite(part[key]).all(),"Logits "+prefix)
    check(np.array_equal(part["joint"],np.column_stack((part["first"].argmax(-1),
          part["second"].argmax(-1)))),"Ordered decision "+prefix)
    for key in ("joint","warm","set"):
        v=part[key]
        check(v.shape==(n,2) and (v>=0).all() and (v<s["lengths"][:,None]).all()
              and (v[:,0]!=v[:,1]).all(),"Invalid pair "+prefix)
    for suffix in (".warm.safetensors",".safetensors",".encoder.safetensors"):
        check(re.fullmatch("[a-f0-9]{64}",hashes[suffix]),"Invalid weight hash")
        if compact and suffix.startswith(".encoder"):
            continue
        a.weight(prefix+suffix,m["encoder_parameters" if suffix.startswith(".encoder") else "parameters"],
                 hashes[suffix])
    check(hashes[".warm.safetensors"]!=hashes[".safetensors"],"Unchanged ranker "+prefix)
    return m


def verify(path,ds,expected=None,require_reader=False,gate=None):
    path=Path(path)
    actual=digest(path)
    if expected:
        check(actual==expected.lower().removeprefix("sha256:"),"Outer SHA-256 mismatch")
    with ZipFile(path) as z:
        a=Archive(z)
        ready,split=preflight(a,ds,gate)
        rows=a.read("holdout.json")
        s=a.read("scores.npz")
        order=alignment(ds,split,rows,s)
        has_reader="qa" in s
        check(has_reader or not require_reader,"Reader missing")
        if has_reader:
            reader_alignment(a,s,order)
        compact=path.name.endswith("-small.zip")
        fits=[check_job(a,s,ds,arm,seed,compact) for arm,seed in JOBS]
        encoders={f["hashes"][".encoder.safetensors"] for f in fits if f["arm"]!="source"}
        check(len(encoders)==10 and len({f["hashes"][".safetensors"] for f in fits})==15,
              "Repeated checkpoint")
        calls=a.read("calls.json")
        check(calls and all(np.isfinite(c["seconds"]) and c["seconds"]>0 for c in calls),
              "Compute record")
        check(set(a.hashes)==set(z.namelist()),"Unexpected archive member")
    return dict(dataset=ds,archive=path.name,sha256=actual,outer_digest_compared=bool(expected),
                verified=True,full_weight_audit=not compact,gate_compared=bool(gate),
                reader_verified=has_reader,source=ready["source"],split=split,
                training=ready,member_sha256=a.hashes,distinct_encoder_digests=len(encoders),
                fits=fits,calls=calls,worker_seconds=sum(c["seconds"] for c in calls),
                scope="Replays sampler indices and checks ordered evidence against the split report. "
                      "Overlap counts, first gradients and parameter changes are recorded by the "
                      "training program. Raw inputs and initial weights are absent from this export.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--dataset",choices=SIZES,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sha256")
    p.add_argument("--gate",type=Path)
    p.add_argument("--require-reader",action="store_true")
    cli=p.parse_args()
    report=verify(cli.archive,cli.dataset,cli.sha256,cli.require_reader,cli.gate)
    cli.output.parent.mkdir(parents=True,exist_ok=True)
    cli.output.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print(cli.dataset,"verified",len(report["fits"]),"jobs, SHA-256",report["sha256"],
          "full weights",report["full_weight_audit"],"reader",report["reader_verified"])
