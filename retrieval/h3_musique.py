"""Offline MuSiQue-Ans train/dev inputs for a fixed-pool evidence retrieval study."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np


REPO = "bdsaglam/musique"
REVISION = "22873a405dd809893b22ada0b499299fb612d2df"
FILES = {
    "musique_ans_v1.0_train.jsonl": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
    "musique_ans_v1.0_dev.jsonl": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
}
SPLITS = {"train": ("train", 19938), "validation": ("dev", 2417)}
WORDS = re.compile(r"(?u)\b\w+\b")


def features(bodies, titles, question):
    """Body-only TF-IDF vocabulary, BM25 and heading cues. Position columns are zero.

    Compute counts for the small fixed pool together. A title word absent from
    all bodies can contribute to heading overlap but never to TF-IDF cosine.
    """
    n = len(bodies)
    tokens = [WORDS.findall(t.lower()) for t in (*bodies, *titles, question)]
    vocab = defaultdict(itertools.count().__next__)
    words = list(map(vocab.__getitem__, itertools.chain.from_iterable(tokens)))
    d = len(vocab)
    lines = 2*n + 1
    offsets = np.repeat(np.arange(lines) * d, [len(t) for t in tokens])
    counts = np.bincount(offsets + np.asarray(words, dtype=np.int64),
                         minlength=lines*d).reshape(lines, d)
    bodies_tf = counts[:n]
    freq = (bodies_tf > 0).sum(axis=0)
    idf = np.where(freq > 0, 1 + np.log((n+1) / (freq+1)), 0.)
    tf = np.arange(counts.max(initial=0)+1, dtype=np.float64)
    tf[1:] = 1 + np.log(tf[1:])
    vectors = tf[counts] * idf
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-15)
    cos = np.einsum("ij,j->i", vectors[:-1], vectors[-1])
    body_cos = cos[:n]
    query = counts[-1] > 0
    overlap = (counts[:-1, query] > 0).sum(axis=1) / max(1, query.sum())
    lengths = bodies_tf.sum(axis=1)
    k = 1.2 * (.25 + .75 * lengths / max(1., lengths.mean()))
    hits = bodies_tf[:, query]
    df = freq[query]
    bm = (np.log1p((n-df+.5)/(df+.5)) * 2.2 * hits / (hits + k[:, None])).sum(axis=1)
    zero = np.zeros(n)
    base = np.column_stack((body_cos, bm / 10, overlap[:n], np.log1p(lengths) / 6,
                            zero, zero, body_cos / max(.001, body_cos.max()),
                            bm / max(.001, bm.max()), overlap[n:], cos[n:]))
    # Tie-break by the deterministic shuffled order. Never reuse the source.
    similarity = np.einsum("ik,jk->ij", vectors[:n], vectors[:n])
    np.fill_diagonal(similarity, -np.inf)
    width = min(n-1, 3)
    topic = np.full((n, 3), -1, dtype=np.int64)
    topic[:, :width] = np.argsort(-similarity, axis=1, kind="stable")[:, :width]
    return base.astype(np.float32), topic


def _row(item, pid, intern):
    question = item["question"]
    candidates = item["paragraphs"]
    qid = str(item["id"])
    if not candidates or not question.strip() or not item.get("answerable", True):
        raise ValueError(f"Invalid MuSiQue-Ans record {qid}")
    # Content-keyed permutation is independent of support flags, IDs and
    # file order. Indistinguishable duplicate texts remain separate slots.
    salt = hashlib.sha256(("TAN-h3-1\0" + question).encode()).digest()
    def key(p):
        payload = (p["title"] + "\0" + p["paragraph_text"]).encode()
        return hashlib.sha256(salt + payload).digest()
    permuted = sorted(candidates, key=key)
    order = [int(p["idx"]) for p in permuted]
    if len(set(order)) != len(order):
        raise ValueError(f"Repeated candidate index in {qid}")
    bodies = [p["paragraph_text"] for p in permuted]
    titles = [p["title"] for p in permuted]
    base, topic = features(bodies, titles, question)
    pi = np.array([intern((title + "\n" + body).strip())
                   for title, body in zip(titles, bodies)], dtype=np.int64)
    qi = intern(question)
    # Only labels and evaluation metadata depend on references or decomposition.
    flags = [p["is_supporting"] for p in permuted]
    if any(flag not in (True, False) for flag in flags):
        raise ValueError(f"Invalid support flag in {qid}")
    y = np.asarray(flags, dtype=np.float32)
    gold = np.flatnonzero(y).tolist()
    steps = item["question_decomposition"]
    if not 1 <= len(gold) <= 4 or not 2 <= len(steps) <= 4:
        raise ValueError(f"Unexpected support or hop count for {qid}: {len(gold)}, {len(steps)}")
    cluster = hashlib.sha256(str(steps[0]["id"]).encode()).hexdigest()[:24]
    return dict(qid=qid, pid=pid, y=y, groups=[gold], singleton=len(gold) == 1,
                topic=topic, base=base, pi=pi, qi=qi, order=order, cluster=cluster,
                hops=len(steps))


def build(cache):
    """Return the deduplicated encoder input list and all train/validation rows.

    The per-split row number pid stays unique even if a question ID or text
    repeats. The caller can recover original indices by indexing order.
    """
    paths = {}
    for filename, expected in FILES.items():
        path = Path(cache) / filename
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {filename}")
        paths[filename] = path
    index = {}
    def intern(text):
        return index.setdefault(text, len(index))
    result = {}
    seen_questions, seen_ids = set(), set()
    for split, (suffix, expected) in SPLITS.items():
        rows = result[split] = []
        with paths[f"musique_ans_v1.0_{suffix}.jsonl"].open("rb") as f:
            for pid, raw in enumerate(f):
                rows.append(_row(json.loads(raw), pid, intern))
        if len(rows) != expected:
            raise ValueError(f"Unexpected MuSiQue-Ans {split} rows: {len(rows)} vs {expected}")
        ids = {r["qid"] for r in rows}
        questions = {r["qi"] for r in rows}
        print(split, dict(rows=len(rows), repeated_ids=len(rows)-len(ids),
                          repeated_questions=len(rows)-len(questions),
                          shared_ids=len(ids & seen_ids), shared_questions=len(questions & seen_questions),
                          repeated_candidates=sum(len(r["pi"])-len(set(r["pi"])) for r in rows),
                          candidates=dict(Counter(len(r["pi"]) for r in rows)),
                          supports=dict(Counter(len(r["groups"][0]) for r in rows)),
                          hops=dict(Counter(r["hops"] for r in rows)),
                          clusters=len({r["cluster"] for r in rows})), flush=True)
        seen_ids.update(ids)
        seen_questions.update(questions)
    return list(index), result
