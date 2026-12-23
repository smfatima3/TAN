"""Recreate pinned H3 pools and attach a label-free directed transfer graph."""
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import tokenizers
import torch

import bridge_data as bd
from bridge_encoder import MiniLM
import contextual as ctx
import data
import h3_musique as mu
import h3_run as br
from h5_links import DocumentLinks, links
from h5_model import EDGE_CHANNELS, WIDTH


DATASETS = ("qasper", "musique")
BLOCK = 4096
# Published validation hashes from H3. Never used as model inputs.
EXPECTED = {
    "qasper": (2098, 888, 40973, "d836661a754c70201adc8b3123a8f37c41738be1b2f588578a5b8fe6a39b73f8",
               "fbeef612f2cb849fbff61657e986ef57905425f60aeae19a74bc5a91ebb2b550"),
    "musique": (19938, 2417, 48315, "4a6b9d597a782273c66a743c0b5f5c8cd6d7b82e8be9d8a8e9ad931c69381976",
                "ab00d3584c19899406e80f292f63f56c37a8d32c152ada7aa8fc75c354c96045"),
}


def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def obtain(cache):
    from huggingface_hub import hf_hub_download
    cache.mkdir(exist_ok=True, parents=True)
    def fetch(repo, revision, name, target, expected, kind="dataset"):
        if not target.is_file():
            src = hf_hub_download(repo, name, revision=revision, repo_type=kind)
            shutil.copyfile(src, target)
        if sha(target) != expected:
            raise ValueError("Digest mismatch " + name)
    for name in ("model.safetensors", "tokenizer.json"):
        fetch(ctx.ENCODER, ctx.REVISION, name, cache/name, ctx.WEIGHTS[name], "model")
    for split in ("train", "validation"):
        fetch("allenai/qasper", data.REVISION, f"qasper/{split}/0000.parquet",
              cache/f"qasper-{split}.parquet", data.MANIFEST[split][1])
    for name, digest in mu.FILES.items():
        fetch(mu.REPO, mu.REVISION, name, cache/name, digest)


def graph(topic, features):
    """Original three reader slots, then up to three distinct bridge candidates."""
    n = len(topic)
    if features.shape != (n, n, 8) or not n:
        raise ValueError("Pool and links disagree")
    pos = np.arange(n)
    edges = np.full((n, WIDTH), -1, np.int64)
    if topic.ndim == 1:
        nearest = np.argsort(abs(pos[:, None]-pos), axis=1, kind="stable")[:, 1:3]
        edges[:, :nearest.shape[1]] = nearest
        edges[:, 2] = topic
    elif topic.shape == (n, 3):
        edges[:, :3] = topic
    else:
        raise ValueError("Invalid reader graph")
    # For either edge direction, prioritize exact mentions and title recall.
    f = features
    affinity = (2. * (f[..., 0]+f[..., 1]) + f[..., 2] + f[..., 3]
                + f[..., 4] + f[..., 5] + .25 * f[..., 6])
    unavailable = np.eye(n, dtype=bool)
    for col in range(3):
        j = edges[:, col]
        valid = j >= 0
        if np.any(j < -1) or np.any(j >= n) or unavailable[pos[valid], j[valid]].any():
            raise ValueError("Duplicate, invalid or self reader edge")
        unavailable[pos[valid], j[valid]] = True
    score = np.where(unavailable, -np.inf, affinity)
    top = np.argsort(-score, axis=1, kind="stable")[:, :3]
    edges[:, 3:3+top.shape[1]] = np.where(unavailable[pos[:, None], top], -1, top)
    attributes = np.zeros((n, WIDTH, EDGE_CHANNELS), dtype=np.float32)
    j = edges.clip(min=0)
    attributes[..., :8] = f[pos[:, None], j]
    attributes[..., 8] = f[j, pos[:, None], 6]
    attributes[:, :3, 9] = 1.
    attributes[:, :3, 10] = np.array([1., .5, 1./3.], np.float32)
    # Channel 11 is filled from the frozen passage embeddings after encoding.
    attributes[edges < 0] = 0.
    return edges, attributes


def qasper(cache):
    texts, groups = [], {}
    for split, docs in bd.documents(cache):
        groups[split] = rows = []
        for doc in docs:
            _, names, pairs, labels = doc
            titles = [names[s] for s, _ in pairs]
            bodies = [body for _, body in pairs]
            features = DocumentLinks(titles, bodies)
            offset = len(texts)
            texts.extend(bd.block_texts([doc]))
            pi = np.arange(len(pairs)) + offset
            # The first ten columns do not depend on the encoder.
            dummy = np.zeros((len(texts)-offset, 1), dtype=np.float32)
            for j, row in enumerate(bd.assemble([doc], dummy)):
                query = labels[j][0]
                row.update(pi=pi, qi=offset+len(pi)+j, base=row.pop("x")[:, :10])
                del row["p"], row["q"]
                row["edges"], row["attributes"] = graph(row["topic"], features.for_question(query))
                rows.append(row)
    return texts, groups


def musique(cache):
    texts, groups = mu.build(cache)
    for split, (suffix, _) in mu.SPLITS.items():
        path = cache/f"musique_ans_v1.0_{suffix}.jsonl"
        with path.open("rb") as fp:
            for line, row in zip(fp, groups[split], strict=True):
                item = json.loads(line)
                by_id = {p["idx"]:p for p in item["paragraphs"]}
                ordered = [by_id[i] for i in row["order"]]
                titles = [p["title"] for p in ordered]
                bodies = [p["paragraph_text"] for p in ordered]
                q = item["question"]
                if q != texts[row["qi"]] or any(texts[i] != (a+"\n"+b).strip()
                        for i, a, b in zip(row["pi"], titles, bodies, strict=True)):
                    raise ValueError("Misaligned raw pool")
                row["edges"], row["attributes"] = graph(row["topic"], links(q, titles, bodies))
    return texts, groups


def prepare(cache, folder, ds):
    folder.mkdir(exist_ok=True, parents=True)
    if (folder/"ready.json").exists():
        return read(folder/"ready.json")
    if ds not in DATASETS:
        raise ValueError(ds)
    texts, groups = (qasper if ds == "qasper" else musique)(cache)
    info = {}
    for split, rows in groups.items():
        lengths = np.array([len(r["y"]) for r in rows])
        inputs = hashlib.sha256()
        for row in rows:
            pair = [texts[row["qi"]], [texts[i] for i in row["pi"]]]
            inputs.update(json.dumps(pair, ensure_ascii=False, separators=(",", ":")).encode()+b"\n")
        path = folder/(split+".json")
        br.write_json(path, br.labels(rows))
        np.savez(folder/(split+".npz"), lengths=lengths, qi=[r["qi"] for r in rows],
                 **{k:np.concatenate([r[k] for r in rows])
                    for k in ("pi","base","y","topic","edges","attributes")})
        info[split] = dict(questions=len(rows), candidates=int(lengths.sum()),
                           input_sha256=inputs.hexdigest(), labels_sha256=sha(path))
    check = info["validation"]
    if (len(groups["train"]), check["questions"], check["candidates"], check["input_sha256"],
            check["labels_sha256"]) != EXPECTED[ds]:
        raise ValueError(f"Population mismatch {info}")
    del rows, groups
    tok = tokenizers.Tokenizer.from_file(str(cache/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    ids = [t.ids for i in range(0, len(texts), 512) for t in tok.encode_batch(texts[i:i+512])]
    if len(tok.encode("abc").ids) != 3 or len(tok.encode("abc "*300).ids) != 256:
        raise ValueError("Unexpected tokenizer settings")
    order = np.argsort([len(t) for t in ids], kind="stable")
    np.save(folder/"order.npy", order)
    for offset in range(0, len(ids), BLOCK):
        block = [ids[j] for j in order[offset:offset+BLOCK]]
        x = np.zeros((len(block), len(block[-1])), np.int32)
        for j, row in enumerate(block):
            x[j, :len(row)] = row
        np.save(folder/f"tokens-{offset}.npy", x)
    info["texts"] = len(ids)
    br.write_json(folder/"ready.json", info)
    return info


def blocks(root):
    for ds in DATASETS:
        folder = root/ds
        for i in range(0, read(folder/"ready.json")["texts"], BLOCK):
            yield folder/f"tokens-{i}.npy", folder/f"vectors-{i}.npy"


@torch.inference_mode()
def encode(root, device, deadline):
    encoder = MiniLM(root/"raw/model.safetensors").eval().to(device)
    for tokens, path in blocks(root):
        if path.exists():
            continue
        x = np.load(tokens)
        vecs = []
        for a in range(0, len(x), 128):
            batch = x[a:a+128]
            width = np.count_nonzero(batch[-1])
            ids = torch.from_numpy(batch[:, :width].copy()).long().to(device)
            vecs.append(encoder(ids).cpu().numpy())
        vectors = np.concatenate(vecs)
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=.001):
            raise ValueError("Non-unit embedding")
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vectors)
        tmp.replace(path)
        if time.monotonic() >= deadline:
            break


def vector_table(folder):
    order = np.load(folder/"order.npy")
    vectors = np.empty((len(order), 384), dtype=np.float32)
    for i in range(0, len(order), BLOCK):
        vectors[order[i:i+BLOCK]] = np.load(folder/f"vectors-{i}.npy")
    return vectors


def load(folder, split, vectors):
    rows = read(folder/(split+".json"))
    with np.load(folder/(split+".npz"), allow_pickle=False) as z:
        values = {k:z[k] for k in z.files}
    start = 0
    for j, row in enumerate(rows):
        n = row["n"]
        if n != values["lengths"][j]:
            raise ValueError("Length mismatch")
        sl = slice(start, start+n)
        p, q = vectors[values["pi"][sl]], vectors[values["qi"][j]]
        cos = p @ q
        row.update(x=np.column_stack((values["base"][sl], cos, cos-cos.mean())),
                   p=p, q=q, **{k:values[k][sl] for k in ("y","topic","edges","attributes")})
        dest = row["edges"]
        row["attributes"][..., 11] = np.where(dest < 0, 0.,
                np.einsum("id,ijd->ij", p, p[dest.clip(min=0)]))
        start += n
    return rows
