"""Pinned BGE embeddings and MS MARCO cross-encoder scores for HotpotQA.

CPU preparation tokenizes raw text without consulting labels. A call to
encode() can resume at a completed block boundary. Use a fresh root for
each distinct experiment. No Transformers dependency or remote model code.
"""
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import tokenizers
import torch
import torch.nn.functional as F

from bridge_encoder import MiniLM


MODELS = {
    "bge": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"),
    "ce": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a",
           "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"),
}
TOKENIZER_BLOB = "688882a79f44442ddc1f60d70334a7ff5df0fb47"
PREFIX = "Represent this sentence for searching relevant passages: "
BLOCK = 4096
WIDTH = 256
SPLITS = ("train", "holdout")


class FrozenBert(MiniLM):
    """384-dimensional BERT with fused QKV and explicit pair segment IDs."""
    def __init__(self, path, kind):
        super().__init__(path)
        self.ce = kind == "ce"
        self.depth = {"bge": 12, "ce": 6}[kind]
        self.prefix = "bert." if hasattr(self, "bert__embeddings__word_embeddings__weight") else ""
        for i in range(self.depth):
            base = f"{self.prefix}encoder.layer.{i}.attention.self."
            for param in ("weight", "bias"):
                parts = [self.get(base+k+"."+param) for k in ("query", "key", "value")]
                self.register_buffer(f"qkv_{i}_{param}", torch.cat(parts), persistent=False)

    def forward(self, packed):
        # The low 15 bits store the token ID, bit 15 is the pair segment,
        # and -1 denotes synthetic padding (distinct from a literal [PAD]).
        live = packed.ge(0)
        tokens = packed.clamp_min(0)
        b, n = tokens.shape
        emb = self.prefix+"embeddings."
        x = F.embedding(tokens & 32767, self.get(emb+"word_embeddings.weight"))
        segment = self.get(emb+"token_type_embeddings.weight")
        x = x + (F.embedding(tokens >> 15, segment) if self.ce else segment[0])
        x = self.norm(x + self.get(emb+"position_embeddings.weight")[:n], emb+"LayerNorm")
        for i in range(self.depth):
            layer = self.prefix+f"encoder.layer.{i}."
            qkv = F.linear(x, getattr(self, f"qkv_{i}_weight"), getattr(self, f"qkv_{i}_bias"))
            q, k, v = qkv.view(b, n, 3, 12, 32).permute(2, 0, 3, 1, 4).unbind()
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=live[:, None, None, :])
            ctx = self.linear(ctx.transpose(1, 2).reshape(b, n, 384), layer+"attention.output.dense")
            x = self.norm(x+ctx, layer+"attention.output.LayerNorm")
            ff = F.gelu(self.linear(x, layer+"intermediate.dense"))
            x = self.norm(x+self.linear(ff, layer+"output.dense"), layer+"output.LayerNorm")
        if not self.ce:
            return F.normalize(x[:, 0].float(), dim=-1)
        hidden = torch.tanh(self.linear(x[:, 0], self.prefix+"pooler.dense"))
        # Preserve resolution for close ranks and also expose the pooled
        # features for a separate in-domain readout.
        score = F.linear(hidden.float(), self.get("classifier.weight").float(),
                         self.get("classifier.bias").float())
        return torch.cat((score, hidden.float()), dim=1)


def _obtain(folder, kind):
    from huggingface_hub import hf_hub_download
    repo, rev, expected = MODELS[kind]
    for name in ("model.safetensors", "tokenizer.json"):
        path = folder/name
        if not path.is_file():
            shutil.copyfile(hf_hub_download(repo, name, revision=rev), path)
        if name == "tokenizer.json":
            raw = path.read_bytes()
            actual = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
            if actual != TOKENIZER_BLOB:
                raise ValueError("Unexpected tokenizer "+kind)
        else:
            with path.open("rb") as fp:
                if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                    raise ValueError("Unexpected weights "+kind)
    tokenizer = tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=WIDTH, strategy="longest_first")
    probe = tokenizer.encode("a", "b")
    if (tokenizer.get_vocab_size() > 32768 or probe.type_ids != [0, 0, 0, 1, 1]
            or probe.ids[::2] != [101, 102, 102]):
        raise ValueError("Unexpected BERT pair format")
    return tokenizer


def _inputs(texts, groups, kind):
    rows = [row for split in SPLITS for row in groups[split]]
    if kind == "ce":
        return [(texts[r["qi"]], texts[j]) for r in rows for j in r["pi"]]
    queries = {r["qi"] for r in rows}
    if any(j in queries for r in rows for j in r["pi"]):
        raise ValueError("A shared text ID has conflicting query and passage roles")
    return [PREFIX+t if i in queries else t for i, t in enumerate(texts)]


def _pack(folder, tokenizer, items):
    rows = []
    truncated = 0
    for i in range(0, len(items), 512):
        for row in tokenizer.encode_batch(items[i:i+512]):
            truncated += bool(row.overflowing)
            ids = np.asarray(row.ids, np.int32)
            if row.type_ids[-1]:
                ids += np.asarray(row.type_ids, np.int32) << 15
            rows.append(ids)
    order = np.argsort([len(r) for r in rows], kind="stable")
    np.save(folder/"order.npy", order)
    for i in range(0, len(order), BLOCK):
        ix = order[i:i+BLOCK]
        width = (len(rows[ix[-1]])+7)//8*8
        x = np.full((len(ix), width), -1, np.int32)
        for j, k in enumerate(ix):
            x[j, :len(rows[k])] = rows[k]
        np.save(folder/f"tokens-{i}.npy", x)
    return dict(rows=len(order), truncated=truncated, tokens=sum(map(len, rows)))


def prepare(root, texts, groups):
    """CPU-only setup. Preserve row order, including variable pool lengths."""
    root = Path(root)
    info = dict(max_tokens=WIDTH, query_prefix=PREFIX, tokenizer_blob=TOKENIZER_BLOB)
    for kind, (repo, rev, sha) in MODELS.items():
        folder = root/("enc-"+kind)
        folder.mkdir(parents=True, exist_ok=True)
        tokenizer = _obtain(folder, kind)
        # Preflight the architecture before reserving GPU time.
        probe = tokenizer.encode("a", "b") if kind == "ce" else tokenizer.encode("a")
        packed = torch.tensor(probe.ids) + (torch.tensor(probe.type_ids) << 15)
        with torch.inference_mode():
            out = FrozenBert(folder/"model.safetensors", kind).eval()(packed[None])
            if not torch.isfinite(out).all():
                raise ValueError("Invalid encoder probe")
        info[kind] = dict(repo=repo, revision=rev, weights_sha256=sha,
                          **_pack(folder, tokenizer, _inputs(texts, groups, kind)))
        print("Prepared", kind, info[kind], flush=True)
    for split in SPLITS:
        lengths = np.array([len(r["pi"]) for r in groups[split]], dtype=np.int32)
        if np.any((lengths < 1) | (lengths > 10)):
            raise ValueError("Unexpected pool size")
        np.save(root/("enc-lengths-"+split+".npy"), lengths)
    (root/"encoders.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    return info


def _save(path, array):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def _paths(root, kind):
    folder = root/("enc-"+kind)
    n = len(np.load(folder/"order.npy"))
    for i in range(0, n, BLOCK):
        yield folder/f"tokens-{i}.npy", folder/f"out-{i}.npy"


def remaining(root):
    return sum(not out.exists() for kind in MODELS for _, out in _paths(Path(root), kind))


def _assemble(root, kind):
    order = np.load(root/("enc-"+kind)/"order.npy")
    result = np.empty((len(order), 385 if kind == "ce" else 384), np.float32)
    for i, (_, out) in enumerate(_paths(root, kind)):
        result[order[i*BLOCK:(i+1)*BLOCK]] = np.load(out)
    if kind == "bge":
        _save(root/"bge.npy", result)
        return
    offset = 0
    for split in SPLITS:
        lengths = np.load(root/("enc-lengths-"+split+".npy"))
        live = np.arange(10) < lengths[:, None]
        n = int(lengths.sum())
        scores = np.zeros(live.shape, np.float32)
        hidden = np.zeros((*live.shape, 384), np.float16)
        scores[live] = result[offset:offset+n, 0]
        hidden[live] = result[offset:offset+n, 1:]
        _save(root/("hidden_"+split+".npy"), hidden)
        _save(root/("ce_train.npy" if split == "train" else "ce.npy"), scores)
        offset += n
    if offset != len(result):
        raise ValueError("Inconsistent pair count")


@torch.inference_mode()
def encode(root, device, deadline):
    """Return True once complete. The deadline uses time.monotonic()."""
    root = Path(root)
    cuda = torch.device(device).type == "cuda"
    for kind in MODELS:
        if (root/(kind+".npy")).is_file():
            continue
        model = None
        for tokens, out in _paths(root, kind):
            if out.exists():
                continue
            if time.monotonic() >= deadline:
                return False
            if model is None:
                model = FrozenBert(tokens.parent/"model.safetensors", kind).eval().to(
                    device=device, dtype=torch.float16 if cuda else torch.float32)
            x = np.load(tokens)
            buf = torch.from_numpy(x).to(device)
            batch = (256 if x.shape[1] <= 160 else 128) if cuda else 16
            chunks = []
            for i in range(0, len(x), batch):
                width = (np.count_nonzero(x[min(i+batch, len(x))-1] >= 0)+7)//8*8
                chunks.append(model(buf[i:i+batch, :width]))
            values = torch.cat(chunks).cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite output for "+kind)
            if kind == "bge" and not np.allclose(np.linalg.norm(values, axis=1), 1., atol=.001):
                raise ValueError("Non-unit BGE embedding")
            _save(out, values)
        del model
        _assemble(root, kind)
    return True
