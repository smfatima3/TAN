"""Frozen HotpotQA holdout protocol. The Space calls each stage explicitly."""
import argparse
from pathlib import Path
import time
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from safetensors.torch import save_file
import h8_run as weighted
import h6_run as tan
import h9_data as sample
import h9_encoder as enc
import h9_finetune as tune
import h5_data as data
import h5_run as prev
import h3_run as br
import contextual as ctx

JOBS = [(e, a, s) for e in ("mini", "bge") for s in br.SEEDS for a in ("tan", "weighted")]
SOURCE = weighted.SOURCE + ("tree_control.py", "analyze_h3.py", "analyze_h4.py",
    "analyze_h5.py", "analyze_h6.py", "analyze_repeats.py", "h6_diagnostics.py",
    "h9_run.py", "h9_data.py", "h9_encoder.py", "h9_finetune.py")


def configure():
    weighted.configure()
    data.DATASETS = ("mini",)


def save_rows(root, groups):
    for split, rows in groups.items():
        br.write_json(root/(split+".json"), br.labels(rows))
        np.savez(root/(split+".npz"), lengths=[len(r["y"]) for r in rows],
                 qi=[r["qi"] for r in rows],
                 **{k:np.concatenate([r[k] for r in rows])
                    for k in ("pi","base","y","topic","edges","attributes")})


def prepare(root):
    from huggingface_hub import hf_hub_download
    configure()
    (root/"checkpoints").mkdir(exist_ok=True, parents=True)
    if (root/"ready.json").exists():
        return
    start = time.monotonic()
    texts, groups = sample.prepare(root)
    save_rows(root, groups)
    enc.prepare(root, texts, groups)
    folder = root/"mini"
    folder.mkdir(exist_ok=True)
    for name in ("model.safetensors", "tokenizer.json"):
        dst = root/"raw"/name
        shutil.copyfile(hf_hub_download(ctx.ENCODER, name, revision=ctx.REVISION), dst)
        if data.sha(dst) != ctx.WEIGHTS[name]:
            raise ValueError("MiniLM mismatch")
    tok = data.tokenizers.Tokenizer.from_file(str(root/"raw/tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    ids = [np.asarray(t.ids, np.int32) for i in range(0, len(texts), 512)
           for t in tok.encode_batch(texts[i:i+512])]
    order = np.argsort([len(x) for x in ids], kind="stable")
    np.save(folder/"order.npy", order)
    for offset in range(0, len(ids), data.BLOCK):
        block = [ids[j] for j in order[offset:offset+data.BLOCK]]
        x = np.zeros((len(block), len(block[-1])), np.int32)
        for j, tokens in enumerate(block):
            x[j, :len(tokens)] = tokens
        np.save(folder/f"tokens-{offset}.npy", x)
    br.write_json(folder/"ready.json", dict(texts=len(texts)))
    br.write_json(root/"ready.json", dict(cpu_seconds=time.monotonic()-start,
                  mini=ctx.ENCODER, revision=ctx.REVISION, weights=ctx.WEIGHTS,
                  source={name:data.sha(Path(__file__).with_name(name)) for name in SOURCE},
                  torch=str(torch.__version__)))


def fit_head(root):
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    if (root/"adapted.npy").exists():
        return
    start = time.monotonic()
    def features(split):
        live = np.arange(10) < np.load(root/f"enc-lengths-{split}.npy")[:, None]
        return np.load(root/f"hidden_{split}.npy")[live].astype(np.float64), live
    with threadpool_limits(limits=1):
        x, _ = features("train")
        y = np.load(root/"train.npz")["y"]
        clf = LogisticRegression(C=1., solver="lbfgs", max_iter=500, random_state=42).fit(x, y)
        del x
        test, live = features("holdout")
        out = np.zeros(live.shape, dtype=np.float64)
        out[live] = clf.decision_function(test)
    np.savez(root/"head.npz", coef=clf.coef_, intercept=clf.intercept_,
             iterations=clf.n_iter_, seconds=time.monotonic()-start)
    np.save(root/"adapted.npy", out)


def name(e, arm, seed):
    return f"{e}_{arm}_{seed}"


def pending(root):
    return [j for j in JOBS if not (root/"checkpoints"/(name(*j)+".json")).exists()]


def remaining(root):
    configure()
    return sum(not f.exists() for _, f in data.blocks(root)) + enc.remaining(root)


@torch.inference_mode()
def predict(model, val, n):
    scores = np.zeros((n,10), np.float32)
    seen = np.zeros(n, int)
    for ids, inputs, *_ in val:
        pred = model(*inputs)
        if not torch.equal(pred["read_edges"], inputs[-2][..., :3]):
            raise ValueError("Graph disagreement")
        a = pred["logits"].masked_fill(~inputs[3], 0.).cpu().numpy()
        scores[ids, :a.shape[1]] = a
        seen[ids] += 1
    if not np.all(seen == 1) or not np.isfinite(scores).all():
        raise ValueError("Incomplete inference")
    return scores


def train(root, job, train, val, device):
    e, arm, seed = job
    dest = root/"checkpoints"/name(*job)
    start = time.monotonic()
    fit, mode = (tan, "learned1") if arm == "tan" else (weighted, "weighted")
    model, history, delta = fit.train_one("hotpot", train, 384, mode, seed, device)
    stop = time.monotonic()
    scores = predict(model, val, sample.N_HOLDOUT)
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
              str(dest.with_suffix(".safetensors")))
    np.save(dest.with_suffix(".npy"), scores)
    br.write_json(dest.with_suffix(".json"), dict(encoder=e, arm=arm, seed=seed,
        losses=history, sender_change=delta, parameters=sum(p.numel() for p in model.parameters()),
        training_seconds=stop-start, eval_save_seconds=time.monotonic()-stop,
        checkpoint=data.sha(dest.with_suffix(".safetensors")), scores=data.sha(dest.with_suffix(".npy"))))


def run_slice(root, device, seconds=90, optional=False):
    configure()
    start = time.monotonic()
    deadline = start + seconds
    done = []
    if optional:
        if pending(root):
            raise ValueError("Complete primary fits before full tuning")
        if tune.run(root, device, deadline):
            done.append("tuned")
    else:
        if not (root/"mini.npy").exists():
            data.encode(root, device, deadline)
            if all(p.exists() for _,p in data.blocks(root)):
                np.save(root/"mini.npy", data.vector_table(root/"mini"))
        if time.monotonic() < deadline and enc.encode(root, device, deadline):
            current = None
            for job in pending(root):
                if time.monotonic() >= deadline-5:
                    break
                if job[0] != current:
                    current = job[0]
                    v = np.load(root/(current+".npy"))
                    train_batches = prev.batches("hotpot", data.load(root, "train", v), device, True)
                    val = prev.batches("hotpot", data.load(root, "holdout", v), device, False)
                    del v
                if time.monotonic() >= deadline-4:
                    break
                train(root, job, train_batches, val, device)
                done.append(name(*job))
                print("Saved", done[-1], flush=True)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return dict(device=torch.cuda.get_device_name() if str(device).startswith("cuda") else "cpu",
                seconds=time.monotonic()-start, completed=done, optional=optional, blocks=remaining(root))


def export(root, folder):
    if pending(root):
        raise ValueError("Incomplete primary comparison")
    fit_head(root)
    scores = dict(np.load(root/"targets.npz"))
    scores.update(seeds=np.array(br.SEEDS), ce=np.load(root/"ce.npy"), adapted=np.load(root/"adapted.npy"))
    for e in ("mini","bge"):
        for a in ("tan","weighted"):
            scores[e+"_"+a] = np.stack([np.load(root/"checkpoints"/(name(e,a,s)+".npy"))
                                         for s in br.SEEDS])
    files = ["scores.npz", "targets.npz", "calls.json", "split.json", "encoders.json",
             "ready.json", "head.npz", "holdout.npz", "holdout.json", "hidden_holdout.npy"]
    if (root/"tuned.json").exists() and (root/"tuned.npy").exists():
        scores["tuned"] = np.load(root/"tuned.npy")
        files.extend(["tuned.safetensors", "tuned.json"])
    np.savez_compressed(root/"scores.npz", **scores)
    folder.mkdir(exist_ok=True, parents=True)
    out = folder/"TAN-h9.zip"
    with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=1) as z:
        for f in files:
            z.write(root/f, f)
        for f in sorted((root/"checkpoints").glob("*")):
            z.write(f, "checkpoints/"+f.name)
        # Include only the held-out input vectors for independent CPU replay.
        h = np.load(root/"holdout.npz")
        keep = np.unique(np.r_[h["qi"], h["pi"]])
        for key in ("mini","bge"):
            v = np.load(root/(key+".npy"))
            clean = np.zeros_like(v)
            clean[keep] = v[keep]
            np.save(root/"replay.npy", clean)
            z.write(root/"replay.npy", key+".npy")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    prepare(args.work)
    while pending(args.work):
        prev.record(args.work, run_slice(args.work, args.device, 36000))
    if args.tune:
        prev.record(args.work, run_slice(args.work, args.device, 36000, True))
    print(export(args.work, args.work/"exports"))
