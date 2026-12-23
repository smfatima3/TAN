"""BEAR-inspired fixed-pool proxy, not the authors' retriever or QA pipeline.

Sun et al., EMNLP 2026, §3.3 and procedures A1–A2
https://aclanthology.org/2026.emnlp-main.1348.pdf
The authors' earlier FABLE preprint specifies the TreeExpansion recurrence
https://arxiv.org/pdf/2601.18116v1#page=5 (eq. 7).

The evaluation budget counts paragraph slots. Document and section centroids
replace generated summaries, and a frozen pair scorer replaces DeepSeek's
selection. Dense retrieval uses supplied embeddings and exhaustive cosine.
No part of this module takes support annotations or generates answers.
"""
from pathlib import Path
import re

import numpy as np


def sentences(text):
    """Heuristic sentence boundaries, preserving the order of nonempty pieces."""
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s] or [""]


def qasper_sections(cache):
    """Map the H3 pool texts to section IDs from the same cached full texts."""
    import pyarrow.parquet as pq

    records = pq.read_table(Path(cache) / "qasper-validation.parquet", columns=["full_text"])
    result = {}
    for row in records.to_pylist():
        pairs = [(i, " ".join(p.split()))
                 for i, group in enumerate(row["full_text"]["paragraphs"])
                 for p in group if p and p.strip()]
        key = tuple(t for _, t in pairs)
        ids = tuple(i for i, _ in pairs)
        if key and result.setdefault(key, ids) != ids:
            raise ValueError("Ambiguous QASPER section boundaries")
    return result


def tree_expansion(cosine, parents):
    """Score a forest in parent-before-child order. Roots have parent -1.

    Depth starts at one. An absent ancestor or child signal contributes zero.
    For non-root nodes the maximum over actual ancestors can be negative.
    """
    similarity = np.asarray(cosine, dtype=np.float64)
    parents = np.asarray(parents)
    if (similarity.ndim != 1 or parents.shape != similarity.shape
            or parents.dtype.kind != "i" or not np.isfinite(similarity).all()
            or np.any(parents < -1) or np.any(parents >= np.arange(len(parents)))):
        raise ValueError("Expected finite cosines and topologically ordered parents")
    depth = np.ones(len(parents), dtype=np.int64)
    direct = similarity.copy()
    inherited = np.zeros_like(direct)
    for i, p in enumerate(parents):
        if p >= 0:
            depth[i] = depth[p] + 1
            direct[i] /= depth[i]
            inherited[i] = direct[p] if parents[p] < 0 else max(direct[p], inherited[p])
    counts = np.bincount(parents[parents >= 0], minlength=len(parents))
    children = np.zeros_like(direct)
    score = np.empty_like(direct)
    for i in reversed(range(len(parents))):
        mean = children[i] / counts[i] if counts[i] else 0.
        score[i] = (direct[i] + inherited[i] + mean) / 3.
        if parents[i] >= 0:
            children[parents[i]] += score[i]
    return score


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite embedding")
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _groups(keys):
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def _documents(texts, dataset):
    if dataset == "qasper":
        return [list(range(len(texts)))]
    # MuSiQue's H3 text is title, newline, body. Use the shuffled pool order,
    # never the original MuSiQue indices. Untitled items stand alone.
    return _groups(t.partition("\n")[0] if "\n" in t else i for i, t in enumerate(texts))


def _forest(docs, q, p, sections, sentence_vecs):
    """Construct the compact forest, tracking original slots below each node."""
    n = len(p)
    doc_id = np.empty(n, dtype=np.int64)
    for i, slots in enumerate(docs):
        doc_id[slots] = i
    spans = docs.copy()
    parents = [-1] * len(docs)
    owners = doc_id.copy()
    if sections is not None:
        for slots in _groups(sections):
            owners[slots] = len(spans)
            spans.append(slots)
            parents.append(0)  # QASPER contains one paper per candidate pool.
    summaries = _unit([p[slots].mean(axis=0) for slots in spans])
    first = len(spans)
    spans.extend([i] for i in range(n))
    parents.extend(owners)
    embeddings = [summaries, p]
    if sentence_vecs is not None:
        if len(sentence_vecs) != n:
            raise ValueError("Missing sentence embeddings")
        for i, block in enumerate(sentence_vecs):
            block = np.asarray(block)
            if block.ndim != 2 or block.shape[1] != len(q) or not len(block):
                raise ValueError("Expected a sentence matrix per paragraph")
            parents.extend([first + i] * len(block))
            spans.extend([i] for _ in block)
        embeddings.append(_unit(np.concatenate(sentence_vecs)))
    cosine = np.einsum("ij,j->i", np.concatenate(embeddings), q)
    node_doc = doc_id[[slots[0] for slots in spans]]
    return cosine, parents, spans, node_doc, doc_id, first


def _fuse(docs, doc_id, selected):
    """Deduplicate overlaps and preserve source order within priority documents."""
    priority = dict.fromkeys(doc_id[i] for i in selected)
    keep = set(selected)
    return [i for d in priority for i in docs[d] if i in keep]


def rank(texts, qvec, pvecs, pair_scores, *, dataset, k=None, sentence_vecs=None,
         sections=None):
    """Return a full permutation with a budget-specific selected prefix.

    Supply frozen query/paragraph embeddings, one pair logit per paragraph,
    and optionally individual sentence embeddings. QASPER uses its section
    boundaries when supplied, otherwise a single paper root. MuSiQue groups
    candidates by title. The dense and pair paths each nominate up to five
    documents (extended when k > 5). For oversized pools the pair path takes
    ceil(k/2) slots and recovery fills the balance from complete subtrees.
    A sentence hit costs its parent paragraph. Beyond k, unselected paragraphs
    are ordered by TreeExpansion score for secondary ranking metrics.
    """
    n = len(texts)
    if not n or dataset not in ("qasper", "musique"):
        raise ValueError("Expected a nonempty QASPER or MuSiQue pool")
    if k is None:
        k = 3 if dataset == "qasper" else 4
    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("Expected a positive paragraph budget")
    k = min(k, n)
    if sections is not None and (dataset != "qasper" or len(sections) != n):
        raise ValueError("Expected one section ID per QASPER paragraph")
    q, p = np.asarray(qvec), np.asarray(pvecs)
    pair = np.asarray(pair_scores, dtype=np.float64)
    if (q.ndim != 1 or not len(q) or p.shape != (n, len(q))
            or pair.shape != (n,) or not np.isfinite(pair).all()):
        raise ValueError("Query, paragraph or pair score shape/value mismatch")
    docs = _documents(texts, dataset)
    cosine, parents, spans, node_doc, doc_id, first = _forest(
        docs, _unit(q), _unit(p), sections, sentence_vecs)

    # A1. Max-pool each document's best node or paragraph on each path.
    def shortlist(values, owner):
        peaks = np.full(len(docs), -np.inf)
        np.maximum.at(peaks, owner, values)
        return np.argsort(-peaks, kind="stable")[:max(5, k)].tolist()

    coarse = dict.fromkeys(shortlist(pair, doc_id) + shortlist(cosine, node_doc))
    candidates = [i for d in coarse for i in docs[d]]
    if len(candidates) <= k:
        chosen = candidates
        # No refinement for this prefix. Use dense scores only for the tail.
        tail = np.argsort(-cosine[first:first+n], kind="stable")
    else:
        # A2. Freeze guided slots first. Skip oversized subtrees so that
        # descendants can compete individually without cutting a paragraph.
        guided = [i for i in np.argsort(-pair, kind="stable") if doc_id[i] in coarse]
        selected = dict.fromkeys(guided[:(k + 1) // 2])
        expanded = tree_expansion(cosine, parents)
        for v in np.argsort(-expanded, kind="stable"):
            if len(selected) == k:
                break
            if node_doc[v] not in coarse:
                continue
            extra = [i for i in spans[v] if i not in selected]
            if len(selected) + len(extra) <= k:
                selected.update(dict.fromkeys(extra))
        chosen = _fuse(docs, doc_id, selected)
        tail = np.argsort(-expanded[first:first+n], kind="stable")
    keep = set(chosen)
    return np.asarray(chosen + [i for i in tail if i not in keep], dtype=np.int64)


def scores(*args, **kwargs):
    """Inverse ranks in input order, higher is better, for analyze_h3.Scorer."""
    order = rank(*args, **kwargs)
    result = np.empty(len(order), dtype=np.float32)
    result[order] = np.arange(len(order), 0, -1)
    return result
