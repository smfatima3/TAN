"""QASPER validation paragraph retrieval. No training, generation or test labels."""
from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import verified_file
from .train import tokenize

REVISION = "06806e4608976fc2fac0a090ac425d5b2b29caf4"
URL = f"https://huggingface.co/datasets/allenai/qasper/resolve/{REVISION}/qasper/validation/0000.parquet"
DIGEST = "089781b91c337d348dd9e8b57cc8adc100ed2d9cab84a6127402bcccf1559222"


def normalize(text):
    return " ".join(text.split())


def paper_scores(paper, seed=42):
    """Answerable questions with at least one identifiable text evidence paragraph."""
    sections = paper["full_text"]
    names = [n or "" for n in sections["section_name"]]
    pairs = [(i, normalize(p)) for i, group in enumerate(sections["paragraphs"])
             for p in group if p and normalize(p)]
    texts = [p for i, p in pairs]
    length = sum(len(tokenize(p)) for p in texts)
    questions, answers = paper["qas"]["question"], paper["qas"]["answers"]
    if len(questions) != len(answers):
        raise ValueError("Mismatched questions and answers")
    info = {"questions": len(questions), "no_text_evidence": 0, "unmatched": 0,
            "partly_matched": 0, "scored": 0}
    index = defaultdict(list)
    for i, text in enumerate(texts):
        index[text].append(i)
    gold, queries = [], []
    for query, annotations in zip(questions, answers):
        evidence = {normalize(e) for a in annotations["answer"] if not a["unanswerable"]
                    for e in a["evidence"] if e and normalize(e)}
        if not evidence:
            info["no_text_evidence"] += 1
            continue
        hits = {i for text in evidence for i in index.get(text, [])}
        if not hits:
            info["unmatched"] += 1
            continue
        info["partly_matched"] += int(any(e not in index for e in evidence))
        gold.append(hits)
        queries.append(query)
    info["scored"] = len(queries)
    if not queries:
        return length, info, {}
    shuffled = names.copy()
    random.Random(f"{seed}:{paper['id']}").shuffle(shuffled)
    variants = {"body": texts, "headings": [names[i] + " " + p for i, p in pairs],
                "shuffled_headings": [shuffled[i] + " " + p for i, p in pairs]}
    scores = {}
    for mode, candidates in variants.items():
        # Fit only on this paper's candidate paragraphs. No gold information in features.
        vectorizer = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        matrix = vectorizer.fit_transform(candidates)
        similarities = (vectorizer.transform(queries) @ matrix.T).toarray()
        # Use the same randomized secondary key for ties under every condition.
        order = np.random.default_rng(seed).permutation(len(texts))
        ranks = order[np.argsort(-similarities[:, order], axis=1, kind="stable")]
        scores[mode] = []
        for rank, target in zip(ranks, gold):
            selected = set(rank[:3])
            tp = len(selected & target)
            scores[mode].append((tp / len(target), 2 * tp / (len(selected) + len(target))))
    return length, info, scores


def evaluate(cache, papers=None, seed=42):
    path = verified_file(Path(cache) / "qasper-validation.parquet", URL, DIGEST)
    data = pq.read_table(path, columns=["id", "full_text", "qas"])
    if len(data) != 281 or len(set(data["id"].to_pylist())) != len(data):
        raise ValueError("Unexpected QASPER validation manifest")
    if papers is not None:
        if not 1 <= papers <= len(data):
            raise ValueError("Invalid paper count")
        data = data.take(sorted(random.Random(seed).sample(range(len(data)), papers)))
    bins = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    coverage = defaultdict(int)
    for paper in data.to_pylist():
        n, info, scores = paper_scores(paper, seed)
        group = "1-512" if n <= 512 else "513-2048" if n <= 2048 else "2049-4096" if n <= 4096 else "4097+"
        for key, value in info.items():
            coverage[key] += value
        for bucket in ("all", group):
            counts[bucket] += 1
            for variant, values in scores.items():
                bins[bucket][variant].extend(values)
    results = []
    for bucket in ("all", "1-512", "513-2048", "2049-4096", "4097+"):
        for mode, values in bins[bucket].items():
            recall, f1 = np.mean(values, axis=0)
            results.append({"body_tokens": bucket, "method": mode, "papers": counts[bucket],
                            "questions": len(values), "recall_at_3": float(recall), "f1_at_3": float(f1)})
    return {"split": "validation", "sha256": DIGEST, "revision": REVISION, "seed": seed,
            "papers": len(data), "coverage": dict(coverage), "results": results,
            "scope": "Paragraph retrieval only. Union of matched evidence from answerable annotations. "
                     "Macro average over scored questions. Body lengths use TAN regex tokens."}
