"""Phase 2 input extension for the pinned H10/H11 candidate pools.

Only the numeric cache belongs on the training machine. Token IDs can reveal
text. Do not export the cache, token blocks or intermediate question records.
"""
from pathlib import Path
import threading
from unittest.mock import patch

import numpy as np
import torch

import h3_run as br
import h5_data as data
import h5_run as prev
import h9_data as sample
import h11_run as h11
import p1_features


SPLITS = ("train", "holdout")
QUESTION, PASSAGE, VOCAB = 32, 96, 30522
_LOCK = threading.Lock()


def _tokens(root):
    """Undo the length sort used for frozen MiniLM inference, then take prefixes."""
    folder = root/"mini"
    order = np.load(folder/"order.npy")
    if not np.array_equal(np.sort(order), np.arange(len(order))):
        raise ValueError("Not a permutation of the MiniLM input texts")
    ids = np.zeros((len(order), PASSAGE), np.int32)
    for off in range(0, len(order), data.BLOCK):
        idx = order[off:off+data.BLOCK]
        block = np.load(folder/f"tokens-{off}.npy")[:, :PASSAGE]
        if (len(block) != len(idx) or block.min() < 0 or block.max() >= VOCAB
                or not np.all(block[:, 0] == 101)):
            raise ValueError("Malformed MiniLM token block")
        ids[idx, :block.shape[1]] = block
    ids[ids[:, -1] != 0, -1] = 102
    return ids


def _cache(root, split, tables, tokens):
    with np.load(root/f"{split}.npz") as arrays:
        lengths, qi, pi = (arrays[k] for k in ("lengths", "qi", "pi"))
    rows = data.read(root/f"{split}.json")
    size = len(rows)
    if (len(lengths) != size or len(qi) != size or lengths.sum() != len(pi)
            or min(qi.min(), pi.min()) < 0 or max(qi.max(), pi.max()) >= len(tokens)):
        raise ValueError("Invalid text indices")
    nodes = np.zeros((size, 10, 27), np.float32)
    links = np.zeros((size, 10, 10, 12), np.float32)
    qt = tokens[qi, :QUESTION]
    qt[qt[:, -1] != 0, -1] = 102
    pt = np.zeros((size, 10, PASSAGE), np.int32)
    off = 0
    for j, row in enumerate(rows):
        n = int(lengths[j])
        idx = pi[off:off+n]
        # HotpotQA training and holdout examples arrive interleaved. Validate
        # the question and every candidate slot independently of stream order.
        key = (row["qid"], int(qi[j]), tuple(idx))
        x, edge = tables.pop(key)
        if x.shape != (n, 27) or edge.shape != (n, n, 12) or row["n"] != n:
            raise ValueError("Misaligned P1 input table")
        nodes[j, :n] = x
        links[j, :n, :n] = edge
        pt[j, :n] = tokens[idx]
        off += n
    path = root/f"p2-{split}.npz"
    np.savez(path, nodes=nodes, links=links, qt=qt, pt=pt, lengths=lengths)
    return {"questions": size, "candidates": int(off), "sha256": data.sha(path)}


def prepare(root, ds):
    """Build H11 and Phase 1 inputs in a single pass over aligned text pools."""
    root = Path(root)
    with _LOCK:
        marker = root/"extras.json"
        source = {name: data.sha(Path(__file__).with_name(name))
                  for name in ("p2_data.py", "p1_features.py")}
        if marker.exists():
            spec = data.read(marker)
            if (spec["dataset"] != ds or spec["source"] != source
                    or spec["split_sha256"] != data.sha(root/"split.json")
                    or any(spec[s]["sha256"] != data.sha(root/f"p2-{s}.npz") for s in SPLITS)):
                raise ValueError("Stale Phase 2 cache")
            return
        if (root/"ready.json").exists():
            raise ValueError("Use a fresh Phase 2 work directory for missing lexical inputs")
        aligned, original = sample.aligned, sample.tree.features
        tables = {}
        current = None

        def bind(item, row, index):
            nonlocal current
            if current is not None:
                raise ValueError("Missing tree feature call")
            titles, bodies, passages = aligned(item, row, index)
            key = (str(row["qid"]), int(row["qi"]), tuple(row["pi"]))
            current = (key, item["question"], titles, bodies)
            return titles, bodies, passages

        def features(question, titles, bodies):
            nonlocal current
            key, q, t, b = current
            if q != question or t != titles or b != bodies or key in tables:
                raise ValueError("Unexpected pool or duplicate binding")
            # The Phase 1 node table reproduces the 27 H10 tree features.
            # Reuse the calculation and independently check regular samples.
            x, edge = p1_features.table(question, titles, bodies)
            if len(tables) % 500 == 0 and not np.array_equal(x, original(question, titles, bodies)):
                raise ValueError("Tree and P1 features disagree")
            tables[key] = x, edge
            current = None
            return x

        with patch.object(sample, "aligned", bind), patch.object(sample.tree, "features", features):
            h11.prepare(root, ds)  # Checks original split hashes and H10/H11 sources.
        tokens = _tokens(root)
        counts = {s: _cache(root, s, tables, tokens) for s in SPLITS}
        if tables or current is not None:
            raise ValueError("Unconsumed pool features")
        br.write_json(marker, dict(dataset=ds, source=source, split_sha256=data.sha(root/"split.json"),
                                   question_width=QUESTION, passage_width=PASSAGE,
                                   vocab=VOCAB, padding=0, texts=len(tokens), **counts))


def _bge_tokens(root,split):
    """BGE tokenizer includes the model's required question prefix."""
    import h9_encoder as enc
    folder=root/"enc-bge"
    order=np.load(folder/"order.npy")
    tokens=np.zeros((len(order),PASSAGE),np.int32)
    for i in range(0,len(order),enc.BLOCK):
        a=np.load(folder/f"tokens-{i}.npy")[:,:PASSAGE]
        tokens[order[i:i+enc.BLOCK],:a.shape[1]]=a.clip(min=0)
    if tokens.max()>=VOCAB or not (tokens[:,0]==101).all():
        raise ValueError('BGE IDs outside expected vocabulary')
    tokens[tokens[:,-1]!=0,-1]=102
    with np.load(root/f"{split}.npz") as z:
        qt=tokens[z['qi'],:QUESTION]
        qt[qt[:,-1]!=0,-1]=102
        pt=np.zeros((len(qt),10,PASSAGE),np.int32)
        pt[np.arange(10)<z['lengths'][:,None]]=tokens[z['pi']]
    return qt,pt


def batches(root, split, v, device, kind="mini"):
    """Extend each H5 batch in its exact bucket order, preserving padding masks."""
    if split not in SPLITS:
        raise ValueError("Unknown split")
    root = Path(root)
    rows = data.load(root, split, v)
    raw = prev.batches("hotpot", rows, device, split == "train")
    with np.load(root/f"p2-{split}.npz") as arrays:
        if not np.array_equal(arrays["lengths"], [r["n"] for r in rows]):
            raise ValueError("Inconsistent Phase 2 pool sizes")
        nodes, links, qt, pt = (arrays[k] for k in ("nodes", "links", "qt", "pt"))
    if kind=="bge":
        qt,pt=_bge_tokens(root,split)
    elif kind!="mini":
        raise ValueError(kind)
    result = []
    for ids, inputs, y, aux, groups, edge_aux in raw:
        n = inputs[3].size(1)
        extra = (torch.from_numpy(nodes[ids, :n]).to(device),
                 torch.from_numpy(links[ids, :n, :n]).to(device),
                 torch.from_numpy(qt[ids]).to(device=device, dtype=torch.long),
                 torch.from_numpy(pt[ids, :n]).to(device=device, dtype=torch.long))
        result.append((ids, (*inputs, *extra), y, aux, groups, edge_aux))
    return result
