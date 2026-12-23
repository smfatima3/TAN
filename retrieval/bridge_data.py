"""Train/validation QASPER inputs and reference-specific labels for revised TAN."""
from collections import Counter, defaultdict
import random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import data


def reference_sets(paper, pairs):
    """Keep the legacy union for ranking, but only unambiguous individual answers for pairs."""
    index = defaultdict(list)
    for i, (_, text) in enumerate(pairs):
        index[text].append(i)
    qas = paper["qas"]
    for question, annotations in zip(qas["question"], qas["answers"], strict=True):
        union, clean = set(), set()
        for a in annotations["answer"]:
            if a["unanswerable"]:
                continue
            texts = {" ".join(t.split()) for t in a["evidence"] if t and t.strip()}
            if not texts:
                continue
            hits = {i for text in texts for i in index.get(text, ())}
            union.update(hits)
            if all(len(index.get(t, ())) == 1 for t in texts):
                clean.add(tuple(sorted(hits)))
        if union:
            groups = sorted(g for g in clean if 2 <= len(g) <= 3)
            yield question, union, groups, any(len(g) == 1 for g in clean)


def topic_indices(texts):
    """Highest TF-IDF similarity outside self + closest two positions, ties earlier."""
    n = len(texts)
    if n <= 3:
        return np.full(n, -1, dtype=np.int64)
    matrix = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w+\b").fit_transform(texts)
    sim = (matrix @ matrix.T).toarray()
    pos = np.arange(n)
    excluded = np.argsort(abs(pos[:, None] - pos), axis=1, kind="stable")[:, :3]
    np.put_along_axis(sim, excluded, -np.inf, axis=1)
    return sim.argmax(axis=1).astype(np.int64)


def documents(cache, smoke=False):
    """Read only development data. Preserve the original within-split paper indices."""
    seen = set()
    for split, limit in (("train", 12), ("validation", 5)):
        records = data.fetch(cache, split)
        ids = {r["id"] for r in records}
        if len(ids) != len(records) or seen.intersection(ids):
            raise ValueError("Repeated QASPER paper ID")
        seen.update(ids)
        selected = list(enumerate(records))
        if smoke:
            selected = random.Random(2027).sample(selected, min(limit, len(selected)))
        docs = []
        for pid, paper in selected:
            names, pairs, matched = data.match(paper, Counter())
            if not matched:
                continue
            labels = list(reference_sets(paper, pairs))
            if [(q, hits) for q, hits, _, _ in labels] != [(q, hits) for q, hits, _ in matched]:
                raise ValueError("Annotation order disagrees with the original ranking labels")
            docs.append((pid, names, pairs, labels))
        if not docs:
            raise ValueError(f"No scored questions on {split}")
        yield split, docs


def block_texts(block):
    # Same order as contextual.prepare, so the frozen MiniLM cache can be reused.
    inputs = []
    for _, _, pairs, labels in block:
        inputs.extend(t for _, t in pairs)
        inputs.extend(q for q, _, _, _ in labels)
    return inputs


def assemble(block, vectors):
    """Make one row per scored question. Share paragraph embeddings across questions."""
    offset = 0
    for pid, names, pairs, labels in block:
        texts = [t for _, t in pairs]
        section = np.array([s for s, _ in pairs], dtype=np.int64)
        queries = [q for q, _, _, _ in labels]
        n = len(texts)
        p = vectors[offset:offset+n]
        offset += n
        q = vectors[offset:offset+len(queries)]
        offset += len(queries)
        cosine = q @ p.T
        raw, headers = data.features(texts, queries, names, section)
        centered = cosine - cosine.mean(axis=1, keepdims=True)
        features = np.concatenate((raw, headers(names), cosine[..., None], centered[..., None]),
                                  axis=-1).astype(np.float32)
        topic = topic_indices(texts)
        for i, (_, hits, groups, singleton) in enumerate(labels):
            y = np.zeros(n, dtype=np.float32)
            y[sorted(hits)] = 1
            yield dict(x=features[i], q=q[i], p=p, y=y, pid=pid, groups=groups,
                       singleton=singleton, topic=topic)


def prepare(cache, embed, smoke=False):
    """Call embed(list[str]) in blocks of 12 papers. Require normalized embeddings."""
    result, width = {}, None
    for split, docs in documents(cache, smoke):
        rows = result[split] = []
        for start in range(0, len(docs), 12):
            block = docs[start:start+12]
            texts = block_texts(block)
            vectors = np.asarray(embed(texts), dtype=np.float32)
            if (vectors.ndim != 2 or len(vectors) != len(texts) or
                    (width is not None and vectors.shape[1] != width) or
                    not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3)):
                raise ValueError("Expected one normalized frozen embedding per text")
            width = vectors.shape[1]
            rows.extend(assemble(block, vectors))
    return result
