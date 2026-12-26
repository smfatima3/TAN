"""Fixed HotpotQA distractor protocol. No answer, question type or sentence index features."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
import tokenizers

import h3_musique as mu
import h3_run as br
import h5_data as data
from h5_links import links


REPO = "hotpotqa/hotpot_qa"
REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
FILES = {
    "train-00000-of-00002.parquet": "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    "train-00001-of-00002.parquet": "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
    "validation-00000-of-00001.parquet": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
}
N_TRAIN = 20_000
SIZES = {"validation": 7405, "train": 90447}
SALT = "TAN-h6-hotpot-1\0"


def obtain(cache):
    from huggingface_hub import hf_hub_download
    cache = Path(cache)
    cache.mkdir(exist_ok=True, parents=True)
    for name, expected in FILES.items():
        path = cache/name
        if not path.is_file():
            raw = hf_hub_download(REPO, "distractor/"+name, revision=REVISION, repo_type="dataset")
            shutil.copyfile(raw, path)
        if data.sha(path) != expected:
            raise ValueError("Unexpected HotpotQA SHA-256 for "+name)


def canonical(question):
    return " ".join(question.casefold().split())


def exclusion(row):
    titles = row["context"]["title"]
    targets = set(row["supporting_facts"]["title"])
    if not canonical(row["question"]):
        return "empty_question"
    # Keep small pools, including those with fewer than four paragraphs.
    # Evaluation at min(K, n) is then trivial, just as for n == K.
    if len(targets) != 2:
        return "support_count"
    if any(not title.strip() or titles.count(title) != 1 for title in targets):
        return "unaligned"
    return None


def select(stream, blocked, count=None):
    """Sample only by ID hash. Remove train questions repeated in official validation."""
    seen, questions, rejected, ids = set(), set(), Counter(), []
    for row in stream:
        key = row["id"]
        if not key or key in seen:
            raise ValueError("Missing or repeated HotpotQA id")
        seen.add(key)
        q = canonical(row["question"])
        questions.add(q)
        reason = "cross_split_question" if q in blocked else exclusion(row)
        if count is not None and not reason and len(row["context"]["title"]) < 4:
            reason = "short_train_pool"
        if reason:
            rejected[reason] += 1
        else:
            ids.append(key)
    if count is not None:
        if len(ids) < count:
            raise ValueError("Too few eligible HotpotQA questions")
        ids = sorted(ids, key=lambda k: hashlib.sha256((SALT+k).encode()).digest())[:count]
    return set(ids), questions, seen, dict(rejected)


def stream(cache, split, selected=None):
    columns = ["id", "question", "context.title", "supporting_facts.title"]
    if selected is not None:
        columns.append("context.sentences")
    for name in FILES:
        if not name.startswith(split+"-"):
            continue
        for batch in pq.ParquetFile(cache/name).iter_batches(batch_size=512, columns=columns):
            if selected is not None:
                keep = [i for i, k in enumerate(batch.column("id").to_pylist()) if k in selected]
                if not keep:
                    continue
                batch = batch.take(keep)
            yield from batch.to_pylist()


def row_for(item, pid, intern):
    if exclusion(item):
        raise ValueError("Ineligible HotpotQA question")
    question = item["question"]
    raw_titles = item["context"]["title"]
    raw_bodies = [" ".join(s.strip() for s in seq).strip() for seq in item["context"]["sentences"]]
    if len(raw_titles) != len(raw_bodies):
        raise ValueError("Mismatched HotpotQA paragraphs")
    # Use exactly the H3/H5 content-keyed permutation, independently of annotations.
    salt = hashlib.sha256(("TAN-h3-1\0"+question).encode()).digest()
    def key(i):
        return hashlib.sha256(salt+(raw_titles[i]+"\0"+raw_bodies[i]).encode()).digest()
    order = sorted(range(len(raw_titles)), key=key)
    titles = [raw_titles[i] for i in order]
    bodies = [raw_bodies[i] for i in order]
    base, topic = mu.features(bodies, titles, question)
    edges, attributes = data.graph(topic, links(question, titles, bodies))
    pi = np.array([intern((t+"\n"+b).strip()) for t, b in zip(titles, bodies)], dtype=np.int64)
    targets = set(item["supporting_facts"]["title"])
    y = np.array([t in targets for t in titles], dtype=np.float32)
    cluster = hashlib.sha256(canonical(question).encode()).hexdigest()[:24]
    return dict(pid=pid, qid=item["id"], pi=pi, qi=intern(question), base=base, topic=topic,
                edges=edges, attributes=attributes, order=order, y=y, singleton=False,
                groups=[np.flatnonzero(y).tolist()], cluster=cluster, hops=len(targets))


def build(cache):
    index, groups, audit = {}, {}, {}
    def intern(text):
        return index.setdefault(text, len(index))
    blocked, dev_ids = set(), set()
    for split in ("validation", "train"):
        selected, questions, seen, rejected = select(stream(cache, split), blocked,
                                                     N_TRAIN if split == "train" else None)
        if len(seen) != SIZES[split] or seen & dev_ids:
            raise ValueError("Unexpected HotpotQA split size or cross-split id")
        if split == "validation":
            blocked, dev_ids = questions, seen
        rows = [row_for(item, i, intern) for i, item in enumerate(stream(cache, split, selected))]
        if len(rows) != len(selected) or {r["qid"] for r in rows} != selected:
            raise ValueError("Incomplete HotpotQA split")
        groups[split] = rows
        audit[split] = dict(source_rows=len(seen), excluded=rejected,
                            trivial_at_four=sum(len(r["y"]) <= 4 for r in rows),
                            sampled_out=len(seen)-len(rows)-sum(rejected.values()),
                            clusters=len({r["cluster"] for r in rows}))
        print("HotpotQA", split, len(rows), audit[split], flush=True)
    return list(index), groups, audit


def prepare(cache, folder):
    """Create H5-compatible encoder blocks, labels and features. MiniLM must already be pinned."""
    cache, folder = Path(cache), Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if (folder/"ready.json").is_file():
        info = data.read(folder/"ready.json")
        if info["revision"] != REVISION or info["train"]["questions"] != N_TRAIN:
            raise ValueError("Stale HotpotQA inputs")
        return info
    obtain(cache)
    texts, groups, info = build(cache)
    for split, rows in groups.items():
        lengths = np.array([len(r["y"]) for r in rows])
        digest = hashlib.sha256()
        for r in rows:
            pair = [texts[r["qi"]], [texts[i] for i in r["pi"]]]
            digest.update(json.dumps(pair, ensure_ascii=False, separators=(",", ":")).encode()+b"\n")
        labels = folder/(split+".json")
        br.write_json(labels, br.labels(rows))
        np.savez(folder/(split+".npz"), lengths=lengths, qi=[r["qi"] for r in rows],
                 **{k:np.concatenate([r[k] for r in rows])
                    for k in ("pi","base","y","topic","edges","attributes")})
        info[split].update(questions=len(rows), candidates=int(lengths.sum()),
                           input_sha256=digest.hexdigest(), labels_sha256=data.sha(labels))
    del rows, groups
    tok = tokenizers.Tokenizer.from_file(str(cache/"tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    ids = [np.array(t.ids, np.int32) for i in range(0, len(texts), 512)
           for t in tok.encode_batch(texts[i:i+512])]
    order = np.argsort([len(x) for x in ids], kind="stable")
    np.save(folder/"order.npy", order)
    for offset in range(0, len(ids), data.BLOCK):
        block = [ids[j] for j in order[offset:offset+data.BLOCK]]
        x = np.zeros((len(block), len(block[-1])), np.int32)
        for j, tokens in enumerate(block):
            x[j, :len(tokens)] = tokens
        np.save(folder/f"tokens-{offset}.npy", x)
    info.update(texts=len(ids), revision=REVISION, files=FILES, sampling_salt=SALT)
    br.write_json(folder/"ready.json", info)
    return info
