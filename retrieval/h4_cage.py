"""Independent CAGE reranker based on Qi et al., Findings of EMNLP 2026.

https://aclanthology.org/2026.findings-emnlp.1254.pdf sections 4, 5.2, B.1, H.

Supply all-MiniLM-L6-v2 query/passage cosine scores for the paper's retriever.
Appendix H specifies five graphs. Reranking only five leaves Recall@5 fixed,
so the default is a full-candidate adaptation. Set top_k=5 for the literal
shortlist. Candidate annotations, query text and BM25 scores are never read.

This reconstruction uses spaCy en_core_web_lg token vectors (static 300-D),
the relation rules below and a nearest-antecedent pronoun heuristic. The
paper does not specify the coreference model or the exact extraction rules.
Install spaCy 3.8.x and en_core_web_lg 3.8.0 for this backend. The optional
'lexical' backend is a separate approximation with hashed words, case and
number features and sentence-local edges. It has no parser or coreference.
There is no automatic fallback between backends.
"""
from collections import defaultdict, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import permutations
import math
import re

import numpy as np
import torch
from torch.nn import functional as F


ALPHA = 0.7
BETA = 2.
HIDDEN = 128
POS = "ADJ ADV NOUN NUM PROPN VERB X".split()
ENT = ("CARDINAL DATE EVENT FAC GPE LANGUAGE LAW LOC MONEY NORP ORDINAL ORG "
       "PERCENT PERSON PRODUCT QUANTITY TIME WORK_OF_ART").split()
WIDTH = 300 + len(POS) + len(ENT) + 1


@dataclass
class Graph:
    x: np.ndarray
    edges: list  # (source, target, relation, coefficient)


def _graph(nodes, edges):
    """Merge repeated arcs, boost each incident edge once, mean per (dst, rel)."""
    if not nodes:
        nodes = [(np.zeros(300), "X", "")]
    x = np.zeros((len(nodes), WIDTH), np.float32)
    for i, (vec, pos, ent) in enumerate(nodes):
        x[i, :300] = vec
        x[i, 300 + POS.index(pos)] = 1
        if ent in ENT:
            x[i, 300 + len(POS) + ENT.index(ent)] = 1
    x[:, :300] /= np.maximum(np.linalg.norm(x[:, :300], axis=1, keepdims=True), 1e-12)
    x[:, -1] = 1.
    arcs = sorted({(s, d, r) for s, d, r in edges if s != d})
    out = np.zeros(len(x), np.int64)
    degree = defaultdict(int)
    for s, d, r in arcs:
        out[s] += 1
        degree[d, r] += 1
    anchor = out == out.min()
    x[anchor] *= BETA
    return Graph(x, [(s, d, r, (BETA if anchor[s] or anchor[d] else 1.) / degree[d, r])
                     for s, d, r in arcs])


def _parsed(doc):
    """Approximate the section 4.1 relation inventory, one graph per passage."""
    nodes, edges, ids, lemmas, recent = [], [], {}, {}, {}
    for word in doc:
        if word.pos_ == "PRON":
            if word.lower_ in {"he", "she", "his", "her", "him", "hers"}:
                ref = recent.get("person")
            elif word.lower_ in {"it", "its"}:
                ref = recent.get("thing")
            elif word.lower_ in {"they", "them", "their", "theirs"}:
                ref = recent.get("plural")
            else:
                ref = None
            if ref is not None:
                ids[word.i] = ref
        elif word.pos_ in POS:
            key = (word.lemma_.casefold(), word.pos_, word.ent_type_)
            idx = lemmas.setdefault(key, len(nodes))
            if idx == len(nodes):
                nodes.append((word.vector, word.pos_, word.ent_type_))
            ids[word.i] = idx
            if word.pos_ in {"NOUN", "PROPN"}:
                if word.tag_ in {"NNS", "NNPS"}:
                    recent["plural"] = idx
                elif word.ent_type_ == "PERSON":
                    recent["person"] = idx
                else:
                    recent["thing"] = idx

    def link(a, b, rel):
        if a.i in ids and b.i in ids:
            edges.append((ids[a.i], ids[b.i], rel))

    for w in doc:
        if w.dep_ in {"amod", "compound", "appos", "nummod", "quantmod", "poss"}:
            link(w.head, w, w.dep_)
        if w.dep_ in {"pobj", "pcomp"}:
            link(w.head.head, w, "prep/" + w.head.lower_)
        if w.pos_ in {"VERB", "AUX"}:
            children = list(w.children)
            subjects = [t for t in children if t.dep_ in {"nsubj", "csubj"}]
            objects = [t for t in children if t.dep_ in {"dobj", "attr", "oprd", "acomp",
                                                          "nsubjpass", "csubjpass"}]
            for prep in children:
                if prep.dep_ == "agent":
                    subjects.extend(t for t in prep.children if t.dep_ == "pobj")
            rel = "verb/" + ("not/" if any(t.dep_ == "neg" for t in children) else "")
            for a in subjects:
                for b in objects:
                    link(a, b, rel + w.lemma_.casefold())
    for sent in doc.sents:
        for a, b in permutations([e.root for e in sent.ents], 2):
            link(a, b, "coentity")
    return _graph(nodes, edges)


@lru_cache(maxsize=32768)
def _hash_vector(word):
    return np.frombuffer(hashlib.shake_128(word.encode()).digest(300), np.int8)


_SKIP = frozenset(("a an and are as at be been by for from had has have he her his in "
                   "is it its of on or she that the their they this to was were which "
                   "will with would").split())


def _lexical(text):
    """Lightweight structural control, distinct from the spaCy reconstruction."""
    nodes, edges, lookup = [], [], {}
    for sent in re.split(r"[.!?\n]+", text):
        prev, names = None, set()
        for token in re.findall(r"\w+", sent):
            key = token.casefold()
            if key in _SKIP:
                continue
            pos = "NUM" if token.isnumeric() else "PROPN" if token[0].isupper() else "X"
            idx = lookup.setdefault(key, len(nodes))
            if idx == len(nodes):
                nodes.append((_hash_vector(key), pos, "CARDINAL" if pos == "NUM" else ""))
            if pos == "PROPN":
                names.add(idx)
            if prev is not None:
                edges.append((prev, idx, "quantity" if pos == "NUM" else "next"))
            prev = idx
        edges.extend((a, b, "coentity") for a, b in permutations(names, 2))
    return _graph(nodes, edges)


def _pack(queries, graphs, relevance, selected):
    # Keep query-local relation IDs distinct, including a separate self matrix
    # per query. Sort relation names to make initialization candidate-order free.
    x, node_doc, src, dst, rel, coef, nrel = [], [], [], [], [], [], []
    offset, r0, doc = 0, 0, 0
    for texts in queries:
        names = sorted({r for t in texts for _, _, r, _ in graphs[t].edges})
        table = {r: r0 + i + 1 for i, r in enumerate(names)}
        for t in texts:
            g = graphs[t]
            x.append(g.x)
            node_doc.extend([doc] * len(g.x))
            for s, d, r, c in g.edges:
                src.append(offset + s)
                dst.append(offset + d)
                rel.append(table[r])
                coef.append(c)
            offset += len(g.x)
            doc += 1
        nrel.append(1 + len(names))
        r0 += nrel[-1]
    return dict(x=np.concatenate(x), node_doc=np.asarray(node_doc, np.int64),
                src=np.asarray(src, np.int64), dst=np.asarray(dst, np.int64),
                rel=np.asarray(rel, np.int64), coef=np.asarray(coef, np.float32),
                nrel=np.asarray(nrel), sizes=np.asarray(list(map(len, queries))),
                relevance=relevance, selected=np.concatenate(selected))


def _batches(rows, batch_size, max_candidates, top_k):
    """Limit both query count and passage count without splitting any query."""
    start, total = 0, 0
    for i, row in enumerate(rows):
        n = len(row[1]) if top_k is None else min(top_k, len(row[1]))
        if i > start and (i - start >= batch_size or total + n > max_candidates):
            yield rows[start:i]
            start, total = i, 0
        total += n
    if start < len(rows):
        yield rows[start:]


def prepare(groups, relevance, *, backend="spacy", top_k=None, batch_size=16, nlp=None,
            cache_size=4096, max_candidates=2048):
    """Yield (dataset, flat offset, np.savez-compatible arrays) on CPU.

    Reuse passage graphs across queries with an LRU cache of cache_size texts.
    Set cache_size=None to retain all graphs, or 0 to cache only within a batch.
    max_candidates limits the batch size without dropping any passages.
    """
    if (backend not in {"spacy", "lexical"} or batch_size < 1 or max_candidates < 1
            or (top_k is not None and top_k < 1) or (cache_size is not None and cache_size < 0)):
        raise ValueError("Invalid CAGE configuration")
    if backend == "spacy" and nlp is None:
        import spacy
        nlp = spacy.load("en_core_web_lg")
    cache = OrderedDict()
    for ds, rows in groups.items():
        base = np.asarray(relevance[ds], dtype=np.float32)
        if (base.shape != (sum(len(row[1]) for row in rows),) or not np.isfinite(base).all()
                or np.any(abs(base) > 1.005)):
            raise ValueError(f"Expected one cosine per candidate in {ds}")
        start = 0
        for batch in _batches(rows, batch_size, max_candidates, top_k):
            queries, selected, end = [], [], start
            for row in batch:
                texts = row[1]
                if not texts:
                    raise ValueError("Empty candidate pool")
                ix = np.arange(len(texts))
                if top_k is not None and len(texts) > top_k:
                    ix = np.argsort(-base[end:end + len(texts)], kind="stable")[:top_k]
                selected.append(ix + end - start)
                queries.append([texts[i] for i in ix])
                end += len(texts)
            unique = list(dict.fromkeys(t for q in queries for t in q))
            missing = [t for t in unique if t not in cache]
            if missing:
                if backend == "spacy":
                    parsed = map(_parsed, nlp.pipe(missing, batch_size=64))
                else:
                    parsed = map(_lexical, missing)
                cache.update(zip(missing, parsed, strict=True))
            arrays = _pack(queries, cache, base[start:end], selected)
            if cache_size is not None:
                for t in unique:
                    cache.move_to_end(t)
                while len(cache) > cache_size:
                    cache.popitem(last=False)
            yield ds, start, arrays
            start = end


def _messages(a, device):
    """Precompute the fixed weighted inputs to each relation's linear map.

    One matrix per (query, relation), including self. Group matrices with
    similar numbers of destinations for batched multiplication. Padding rows
    stay zero. Graphs in different queries share neither parameters nor edges.
    """
    x = torch.as_tensor(a["x"], device=device)
    n = len(x)
    nodes = np.arange(n)
    nrel = a["nrel"]
    first = np.cumsum(nrel) - nrel
    query = np.repeat(np.arange(len(nrel)), a["sizes"])
    self_rel = first[query[a["node_doc"]]]
    src = np.concatenate((nodes, a["src"]))
    dst = np.concatenate((nodes, a["dst"]))
    rel = np.concatenate((self_rel, a["rel"]))
    coef = np.concatenate((np.ones(n, np.float32), a["coef"]))
    keys, inverse = np.unique(rel * n + dst, return_inverse=True)
    channel = keys // n
    counts = np.bincount(channel)
    capacity = 2 ** np.ceil(np.log2(counts)).astype(np.int64)
    order = np.argsort(capacity, kind="stable")
    offsets = np.empty_like(counts)
    offsets[order] = np.cumsum(capacity[order]) - capacity[order]
    slot = np.arange(len(keys)) + (offsets - np.cumsum(counts) + counts)[channel]
    # Spread zero rows over all nodes to avoid contention at a sentinel.
    target = np.arange(capacity.sum()) % n
    target[slot] = keys % n
    msg = x.new_zeros((len(target), x.shape[1]))
    msg.index_add_(0, torch.as_tensor(slot[inverse], device=device),
                   x[torch.as_tensor(src, device=device)] * torch.as_tensor(coef, device=device)[:, None])
    buckets = []
    pos = 0
    for width, size in zip(*np.unique(capacity, return_counts=True)):
        end = pos + width * size
        buckets.append((msg[pos:end].view(int(size), int(width), -1),
                        torch.as_tensor(target[pos:end], device=device)))
        pos = end
    local = np.arange(len(counts)) - np.repeat(first, nrel)
    return buckets, local[order]


def _coherence(z, query, sizes):
    """Average off-diagonal cosine within each query in linear space."""
    z = F.normalize(z, dim=1)
    totals = z.new_zeros((len(sizes), z.size(1))).index_add_(0, query, z)
    return (z * (totals[query] - z)).sum(1) / (sizes[query] - 1).clamp_min(1)


@torch.enable_grad()
def score_batch(arrays, *, epochs=50, seed=0, device="cpu"):
    """Fit independent R-GCNs and return scores in the original flat order."""
    if epochs < 1:
        raise ValueError("Expected at least one training epoch")
    a = dict(arrays)
    device = torch.device(device)
    buckets, local = _messages(a, device)
    # Reset to the same Xavier uniform initialization for every query.
    gen = torch.Generator(device=device).manual_seed(seed)
    bound = math.sqrt(6 / (WIDTH + HIDDEN))
    initial = torch.empty((int(max(a["nrel"])), WIDTH, HIDDEN), device=device)
    initial.uniform_(-bound, bound, generator=gen)
    weights = torch.nn.Parameter(initial[torch.as_tensor(local, device=device)])
    opt = torch.optim.Adam([weights], lr=1e-3, fused=device.type == "cuda")
    sizes = torch.as_tensor(a["sizes"], dtype=torch.long, device=device)
    doc = torch.as_tensor(a["node_doc"], device=device)
    query = torch.as_tensor(np.repeat(np.arange(len(sizes)), a["sizes"]), device=device)
    splits = [len(msg) for msg, _ in buckets]

    def forward():
        h = weights.new_zeros((len(doc), HIDDEN))
        for (msg, target), w in zip(buckets, weights.split(splits), strict=True):
            h.index_add_(0, target, torch.bmm(msg, w).flatten(0, 1))
        z = h.new_zeros((len(query), HIDDEN)).index_add_(0, doc, F.relu(h))
        return _coherence(z, query, sizes)

    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        # Sum query-specific means. No gradient scaling with batch size.
        (forward() / sizes[query]).sum().backward()
        opt.step()
    with torch.no_grad():
        coherence = forward().cpu().numpy()
    base, ix = a["relevance"], a["selected"]
    # If shortlisted, put every excluded item below the selected items while
    # retaining the retriever's tail order. ReLU guarantees nonnegative cosine.
    result = ALPHA * base - 1.
    fused = ALPHA * base[ix] + (1 - ALPHA) * coherence
    result[ix] = np.where(np.repeat(a["sizes"], a["sizes"]) == 1, base[ix], fused)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite CAGE scores")
    return result


def scores(groups, relevance, *, backend="spacy", top_k=None, epochs=50, seed=0,
           device="cpu", batch_size=16, nlp=None, cache_size=4096, max_candidates=2048):
    result = {ds: np.empty_like(relevance[ds], dtype=np.float32) for ds in groups}
    for ds, start, arrays in prepare(groups, relevance, backend=backend, top_k=top_k,
                                     batch_size=batch_size, nlp=nlp, cache_size=cache_size,
                                     max_candidates=max_candidates):
        values = score_batch(arrays, epochs=epochs, seed=seed, device=device)
        result[ds][start:start + len(values)] = values
    return result
