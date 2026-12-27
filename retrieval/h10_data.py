"""Pinned 2WikiMultihopQA, with held-out candidate text excluded from fitting."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unicodedata


REPO = "xanhho/2WikiMultihopQA"
REVISION = "612bc5039a457880d9e7d84c3b0a4cf154b70e4f"
FILES = {
    "dev.parquet": "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d",
    "train.parquet": "a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52",
}
SALT = "TAN-h10-wiki-1\0"
N_TRAIN = 10_000
N_TEST = 2_500


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def digest(path):
    x = sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            x.update(b)
    return x.hexdigest()


def obtain(root, name):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if not path.is_file():
        try:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(REPO, name, revision=REVISION, repo_type="dataset",
                                        local_dir=str(root)))
        except (ImportError, OSError, RuntimeError, ValueError):
            import requests
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
            tmp = path.with_suffix(".partial")
            with requests.get(url, stream=True, timeout=(30, 180)) as r, tmp.open("wb") as f:
                r.raise_for_status()
                for block in r.iter_content(1 << 20):
                    f.write(block)
            if digest(tmp) != FILES[name]:
                raise ValueError("Wrong 2Wiki file digest: " + name)
            tmp.replace(path)
    if digest(path) != FILES[name]:
        raise ValueError("Wrong 2Wiki file digest: " + name)
    return path


def keys(row):
    titles, bodies = zip(*((norm(t), norm(" ".join(ss))) for t, ss in row["context"]))
    return set(bodies), set(zip(titles, bodies))


def inventory(rows):
    ids, qs, bodies, pairs = set(), set(), set(), set()
    for row in rows:
        ids.add(row["_id"])
        qs.add(norm(row["question"]))
        b, p = keys(row)
        bodies.update(b)
        pairs.update(p)
    return ids, qs, bodies, pairs


def rank(key):
    return sha256((SALT + key).encode("utf-8")).digest()


def ordered(table):
    ids = table["_id"].to_pylist()
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Missing or repeated source ID")
    indices = sorted(range(len(ids)), key=lambda i: rank(ids[i]))
    for start in range(0, len(ids), 256):
        for row in table.take(indices[start:start+256]).to_pylist():
            for k in ("supporting_facts", "context"):
                row[k] = json.loads(row[k])
            yield row


def select(records, limit, held=()):
    ids, blocked, bodies, pairs = inventory(held)
    seen, rows, rejected = set(), [], Counter()
    for row in records:
        q = norm(row["question"])
        gold = {t for t, _ in row["supporting_facts"]}
        titles = [t for t, _ in row["context"]]
        if not q or q in seen or q in blocked or row["_id"] in ids:
            rejected["question_or_id"] += 1
        elif not 4 <= len(titles) <= 10 or len(gold) != 2:
            rejected["pool_or_support_count"] += 1
        elif any(not norm(t) for t in titles) or any(titles.count(t) != 1 for t in gold):
            rejected["unaligned_title"] += 1
        else:
            b, p = keys(row)
            if "" in b or len(b) != len(titles):
                rejected["duplicate_or_empty_body"] += 1
            elif not bodies.isdisjoint(b) or not pairs.isdisjoint(p):
                rejected["passage_overlap"] += 1
            else:
                rows.append(row)
                seen.add(q)
                if len(rows) == limit:
                    break
    return rows, dict(rejected)


def load(root):
    """Return raw train, held-out development rows, and a text-free split audit."""
    import pyarrow.parquet as pq
    cols = ["_id", "type", "question", "context", "supporting_facts", "answer"]
    def table(split):
        return pq.read_table(obtain(root, split+".parquet"), columns=cols, use_threads=False)
    dev = table("dev")
    test, excluded = select(ordered(dev), N_TEST)
    train_table = table("train")
    train, rejected = select(ordered(train_table), N_TRAIN, test)
    if not train or not test:
        raise ValueError("Empty split")
    labels = ["ids", "normalized_questions", "normalized_bodies", "normalized_title_body"]
    overlaps = {k: len(a & b) for k, a, b in zip(labels, inventory(train), inventory(test))}
    if any(overlaps.values()):
        raise ValueError("2Wiki split overlap")
    info = dict(source=REPO, revision=REVISION, files=FILES, salt=SALT,
                normalization="NFKC, casefold, collapse whitespace",
                source_counts=dict(dev=len(dev), train=len(train_table)),
                dev_skipped_before_limit=excluded, train_skipped_before_limit=rejected,
                overlap=overlaps)
    for k, rows in (("train", train), ("test", test)):
        info[k] = dict(questions=len(rows), candidates=sum(len(r["context"]) for r in rows),
                       types=dict(Counter(r["type"] for r in rows)),
                       ids_sha256=sha256("\n".join(r["_id"] for r in rows).encode()).hexdigest())
    return train, test, info
