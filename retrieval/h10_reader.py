"""Frozen extractive QA on ordered pairs. Only reader.npz and reader.json leave the cache."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import string
import time

import numpy as np
import tokenizers
import torch
import torch.nn.functional as F

from bridge_encoder import MiniLM


MODEL = "distilbert/distilbert-base-cased-distilled-squad"
REVISION = "564e9b582944a57a3e586bbb98fd6f0a4118db7f"
SHA = {"model.safetensors": "f198de8ef6e40aeccd6eaa86e34dde73c3bb4bf0e54003cd182a18c29a1811db",
       "tokenizer.json": "a17c4dbf7a87e1789a01d3e17ad6cb6dd716c883d0e82fcd11eb525ece122e3e"}
WIDTH, MAX_SPAN, BLOCK = 384, 30, 512


class Reader(MiniLM):
    """DistilBertForQuestionAnswering in evaluation mode, no model-side code."""

    def norm(self, x, key):
        return F.layer_norm(x, (768,), self.get(key+".weight"), self.get(key+".bias"), 1e-12)

    def forward(self, ids):
        b, n = ids.shape
        live = ids.ge(0)
        emb = "distilbert.embeddings."
        x = F.embedding(ids.clamp_min(0), self.get(emb+"word_embeddings.weight"))
        x = self.norm(x + self.get(emb+"position_embeddings.weight")[:n], emb+"LayerNorm")
        for i in range(6):
            p = f"distilbert.transformer.layer.{i}."
            q, k, v = [self.linear(x, p+"attention."+z+"_lin").view(b,n,12,64).transpose(1,2)
                       for z in "qkv"]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=live[:, None, None, :])
            x = self.norm(x+self.linear(y.transpose(1,2).reshape(b,n,768),
                                        p+"attention.out_lin"), p+"sa_layer_norm")
            ff = F.gelu(self.linear(x, p+"ffn.lin1"))
            x = self.norm(x+self.linear(ff, p+"ffn.lin2"), p+"output_layer_norm")
        return self.linear(x, "qa_outputs").float()


def tokenizer(folder):
    t = tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
    t.no_padding()
    t.enable_truncation(max_length=WIDTH, strategy="only_second")
    return t


def metadata():
    return dict(model=MODEL, revision=REVISION, sha256=SHA, width=WIDTH, max_span=MAX_SPAN,
                metrics=["exact_match", "token_f1"], units="percent",
                input="Question then two title-body passages in retrieval order. Truncate context only.",
                decoding="Highest start + end sum on a context span, then earliest start and end. No abstention.")


def prepare(root):
    folder = Path(root)/"reader"
    folder.mkdir(exist_ok=True, parents=True)
    for name, sha in SHA.items():
        dest = folder/name
        if not dest.is_file():
            from huggingface_hub import hf_hub_download
            shutil.copyfile(hf_hub_download(MODEL, name, revision=REVISION), dest)
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("Unexpected QA reader file "+name)
    probe = tokenizer(folder).encode("Where?", "In Paris.")
    with torch.inference_mode():
        out = Reader(folder/"model.safetensors").eval()(torch.tensor([probe.ids]))
        if out.shape != (1, len(probe.ids), 2) or not torch.isfinite(out).all():
            raise ValueError("Reader smoke check failed")
    return metadata()


def normalize(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def evaluate(pred, ref):
    a, b = normalize(pred), normalize(ref)
    exact = 100. * (a == b)
    if a in {"yes","no","noanswer"} or b in {"yes","no","noanswer"}:
        return exact, exact
    x, y = a.split(), b.split()
    both = sum((Counter(x) & Counter(y)).values())
    return exact, (200. * both / (len(x)+len(y)) if both else 0.)


def passage(pair):
    title, sentences = pair
    body = " ".join(s.strip() for s in sentences)
    return (title.strip()+"\n"+body.strip()).strip()


def pack(root, rows, top2):
    """Deduplicate identical requests within each question. Use raw context indices."""
    folder = Path(root)/"reader"
    top2 = np.asarray(top2)
    if (top2.ndim != 3 or top2.shape[1:] != (len(rows),2) or top2.dtype.kind not in "iu"
            or not top2.size or np.any(top2[...,0] == top2[...,1]) or np.any(top2 < 0)):
        raise ValueError("Expected distinct top-two context indices")
    requests, refs = [], []
    index = np.empty(top2.shape[:2], np.int32)
    for j,row in enumerate(rows):
        passages = [passage(pair) for pair in row["context"]]
        if top2[:,j].max() >= len(passages):
            raise ValueError("Out-of-range passage index")
        unique = {}
        for i,(a,b) in enumerate(top2[:,j]):
            text = passages[a]+"\n\n"+passages[b]
            if text not in unique:
                unique[text] = len(requests)
                requests.append((row["question"], text))
                refs.append(row["answer"])
            index[i,j] = unique[text]
    yesno = np.array([normalize(r["answer"]) in {"yes","no"} for r in rows], bool)
    np.savez(folder/"index.npz", index=index, top2=top2, yesno=yesno)
    tok = tokenizer(folder)
    truncated = 0
    for start in range(0,len(requests),BLOCK):
        pairs = requests[start:start+BLOCK]
        encoded = tok.encode_batch(pairs)
        width = (max(len(e.ids) for e in encoded)+7)//8*8
        ids = np.full((len(pairs),width),-1,np.int32)
        offsets = np.zeros((len(pairs),width,2),np.int32)
        for i,e in enumerate(encoded):
            truncated += bool(e.overflowing)
            ids[i,:len(e.ids)] = e.ids
            for k,(seg,off) in enumerate(zip(e.sequence_ids,e.offsets)):
                if seg == 1:
                    offsets[i,k] = off
            if not offsets[i].any():
                raise ValueError("Empty context after truncation")
        np.savez(folder/f"tokens-{start}.npz", ids=ids, offsets=offsets)
        payload = [(p[1],ans) for p,ans in zip(pairs,refs[start:start+BLOCK])]
        (folder/f"text-{start}.json").write_bytes(json.dumps(payload).encode())
        (folder/f"logits-{start}.npy").unlink(missing_ok=True)
    info = dict(metadata(), unique=len(requests), truncated=truncated, methods=len(top2),
                questions=len(rows), yesno=int(yesno.sum()))
    (folder/"pack.json").write_bytes(json.dumps(info).encode())
    return info


def blocks(folder):
    count = json.loads((folder/"pack.json").read_bytes())["unique"]
    for i in range(0,count,BLOCK):
        yield i, folder/f"tokens-{i}.npz", folder/f"logits-{i}.npy"


def remaining(root):
    return sum(not out.is_file() for _,_,out in blocks(Path(root)/"reader"))


@torch.inference_mode()
def encode(root, device, deadline):
    folder = Path(root)/"reader"
    cuda = torch.device(device).type == "cuda"
    batch = 64 if cuda else 8
    model = None
    for _,src,out in blocks(folder):
        if out.is_file():
            continue
        if time.monotonic() >= deadline:
            return False
        if model is None:
            model = Reader(folder/"model.safetensors").eval().to(
                device=device, dtype=torch.float16 if cuda else torch.float32)
        with np.load(src) as tokens:
            ids = torch.from_numpy(tokens["ids"]).to(device)
        logits = torch.cat([model(x) for x in ids.split(batch)]).cpu().numpy()
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite QA logits")
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp,logits)
        tmp.replace(out)
    return True


def decode(logits, offsets):
    """Vectorized start by answer-length grid, excluding question and padding."""
    live = offsets[...,1] > offsets[...,0]
    if not live.any(1).all():
        raise ValueError("No valid span")
    x = np.where(live[...,None], logits, -np.inf)
    ends = np.pad(x[...,1], ((0,0),(0,MAX_SPAN-1)), constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(ends, MAX_SPAN, axis=1)
    grid = x[...,0,None] + windows
    start, length = divmod(grid.reshape(len(grid),-1).argmax(1), MAX_SPAN)
    i = np.arange(len(start))
    return zip(offsets[i,start,0], offsets[i,start+length,1])


def score(root):
    root = Path(root)
    folder = root/"reader"
    with np.load(folder/"index.npz") as z:
        layout = dict(z)
    values = []
    for i,src,out in blocks(folder):
        texts = json.loads((folder/f"text-{i}.json").read_bytes())
        with np.load(src) as tokens:
            spans = decode(np.load(out), tokens["offsets"])
        for (a,b),(text,ref) in zip(spans,texts,strict=True):
            values.append(evaluate(text[a:b],ref))
    unique = np.asarray(values,np.float32)
    metrics = unique[layout["index"]]
    np.savez_compressed(root/"reader.npz", **layout, unique_metrics=unique, metrics=metrics)
    info = json.loads((folder/"pack.json").read_bytes())
    (root/"reader.json").write_bytes((json.dumps(info,indent=2)+"\n").encode())
    return metrics
