"""CPU-only streaming reconstruction of the exact H10 candidate pools.

The public entry point for new H10 fits is retrieval/refit_selection.py.
Temporary JSONL files contain benchmark text and must stay local.
"""
import argparse
import ast
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import h10_data as wiki


def check(ok, message):
    if not ok:
        raise ValueError(message)


def constant(module, key):
    """Reuse archived protocol literals without importing the torch runners."""
    path = Path(__file__).with_name(module + ".py")
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == key:
                return ast.literal_eval(node.value)
    raise ValueError(key)


EXPECTED = constant("h11_run", "EXPECTED")
HP_FILES = constant("h6_hotpot", "FILES")
CANONICAL = lambda q: " ".join(q.casefold().split())


def batches(path, cols, size=128):
    src = pq.ParquetFile(path, pre_buffer=False)
    try:
        yield from src.iter_batches(batch_size=size, columns=cols, use_threads=False)
    finally:
        src.close()


def wiki_rows(path, count, blocked, work):
    """Retain the first eligible occurrence of each normalized question by ID hash.

    Disqualifying rules depend only on the fixed held-out inventory, never on
    other training passages. A rank cutoff can therefore only decrease. Spool
    provisional rows to scratch disk and keep just their offsets in memory.
    """
    blocked_ids, blocked_q, blocked_bodies = blocked
    best, seen = {}, set()
    cutoff = None
    with TemporaryFile(dir=work) as tmp:
        for batch in batches(path, ["_id", "question", "type", "context", "supporting_facts"]):
            for row in batch.to_pylist():
                key = row["_id"]
                check(key and key not in seen, "Bad or duplicate 2Wiki ID")
                seen.add(key)
                rank = wiki.rank(key)
                if cutoff is not None and rank >= cutoff:
                    continue
                q = wiki.norm(row["question"])
                if not q or key in blocked_ids or q in blocked_q or (q in best and best[q][0] < rank):
                    continue
                gold = {t for t, _ in json.loads(row["supporting_facts"])}
                if len(gold) != 2:
                    continue
                context = json.loads(row["context"])
                titles = [t for t, _ in context]
                if not 4 <= len(titles) <= 10 or any(not wiki.norm(t) for t in titles):
                    continue
                if any(titles.count(t) != 1 for t in gold):
                    continue
                bodies = {wiki.norm(" ".join(ss)) for _, ss in context}
                # A normalized title+body repeat always implies a body repeat.
                if "" in bodies or len(bodies) != len(titles) or not bodies.isdisjoint(blocked_bodies):
                    continue
                best[q] = (rank, tmp.tell())
                tmp.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
                if len(best) >= count + 512:
                    best = dict(sorted(best.items(), key=lambda kv: kv[1])[:count])
                    cutoff = max(v[0] for v in best.values())
        check(len(best) >= count, "Insufficient eligible 2Wiki questions")
        for _, pos in sorted(best.values())[:count]:
            tmp.seek(pos)
            row = json.loads(tmp.readline())
            ctx = json.loads(row["context"])
            yield (row["_id"], row["question"], [t for t, _ in ctx], [s for _, s in ctx],
                   {t for t, _ in json.loads(row["supporting_facts"])}, row["type"])


def wiki_stream(raw, work):
    ids, qs, bodies = set(), set(), set()
    for item in wiki_rows(raw/"dev.parquet", wiki.N_TEST, (set(), set(), set()), work):
        ids.add(item[0])
        qs.add(wiki.norm(item[1]))
        bodies.update(wiki.norm(" ".join(s)) for s in item[3])
        yield "test", item
    for item in wiki_rows(raw/"train.parquet", wiki.N_TRAIN, (ids, qs, bodies), work):
        yield "train", item


def hp_stream(raw, split, selected=None):
    cols = ["id", "question", "context.title", "supporting_facts.title"]
    if selected is not None:
        cols.append("context.sentences")
    for fn in HP_FILES:
        if not fn.startswith(split + "-"):
            continue
        for batch in batches(raw/fn, cols, 256):
            if selected is not None:
                keep = [i for i, k in enumerate(batch.column("id").to_pylist()) if k in selected]
                if not keep:
                    continue
                batch = batch.take(keep)
            yield from batch.to_pylist()


def hotpot_stream(raw):
    dev = {r["id"]: CANONICAL(r["question"]) for r in hp_stream(raw, "validation")}
    blocked = set(dev.values())
    seen, eligible = set(), {}
    for r in hp_stream(raw, "train"):
        key, q = r["id"], CANONICAL(r["question"])
        check(key and key not in seen and key not in dev, "Repeated HotpotQA ID")
        seen.add(key)
        titles = r["context"]["title"]
        gold = set(r["supporting_facts"]["title"])
        if q and q not in blocked and len(titles) >= 4 and len(gold) == 2 and all(
                t.strip() and titles.count(t) == 1 for t in gold):
            eligible[key] = q
    check(len(seen) == 90447 and len(dev) == 7405, "HotpotQA source size mismatch")
    salt = constant("h6_hotpot", "SALT")
    train = set(sorted(eligible, key=lambda x: sha256((salt+x).encode()).digest())[:20000])
    fit_q = {eligible[k] for k in train}
    salt = constant("h9_data", "SALT")
    test = set(sorted((k for k, q in eligible.items() if q not in fit_q),
                      key=lambda x: sha256((salt+x).encode()).digest())[:10000])
    check(len(train) == 20000 and len(test) == 10000 and train.isdisjoint(test), "Bad Hotpot split")
    del fit_q, eligible, seen, blocked, dev
    for row in hp_stream(raw, "train", train | test):
        key = row["id"]
        yield ("train" if key in train else "test"), (
            key, row["question"], row["context"]["title"], row["context"]["sentences"],
            set(row["supporting_facts"]["title"]), None)


class Audit:
    def __init__(self, ds):
        self.ds = ds
        self.ids, self.types, self.clusters = [], Counter(), []
        self.candidates = self.trivial = 0
        self.inputs, self.labels = sha256(), sha256()
        self.labels.update(b"[")

    def emit(self, file, item):
        key, q, ts, ss, gold, typ = item
        check(len(ts) == len(ss) and 4 <= len(ts) <= 10, "Unexpected candidate pool")
        bs = [" ".join(s.strip() for s in seq).strip() for seq in ss]
        salt = sha256(("TAN-h3-1\0" + q).encode()).digest()
        order = sorted(range(len(ts)), key=lambda i: sha256(salt + (ts[i]+"\0"+bs[i]).encode()).digest())
        titles, bodies = [ts[i] for i in order], [bs[i] for i in order]
        y = [int(t in gold) for t in titles]
        check(sum(y) == 2, "Misaligned gold passages")
        passages = [(t+"\n"+b).strip() for t,b in zip(titles, bodies)]
        kwargs = dict(separators=(",", ":")) if self.ds == "hotpot" else {}
        self.inputs.update(json.dumps([q, passages], ensure_ascii=False, **kwargs).encode()+b"\n")
        cluster = sha256(CANONICAL(q).encode()).hexdigest()[:24]
        indices = [i for i, flag in enumerate(y) if flag]
        label = dict(pid=len(self.ids), n=len(y), gold=indices, groups=[indices], singleton=False,
                     cluster=cluster, hops=2, qid=key, order=order)
        if self.ids:
            self.labels.update(b", ")
        self.labels.update(json.dumps(label, allow_nan=False).encode())
        self.ids.append(key)
        self.clusters.append(cluster)
        self.types[typ] += 1
        self.candidates += len(y)
        self.trivial += int(len(y) == 4)
        data = dict(q=q, titles=titles, bodies=bodies, y=y, id=key)
        file.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()+b"\n")
        return y

    def finish(self, name):
        expected = EXPECTED[self.ds]
        ref = "holdout" if name == "test" else name
        self.labels.update(b"]")
        results = dict(questions=len(self.ids), candidates=self.candidates,
                       ids_sha256=sha256("\n".join(self.ids).encode()).hexdigest(),
                       input_sha256=self.inputs.hexdigest(), labels_sha256=self.labels.hexdigest(),
                       clusters=len(set(self.clusters)), trivial_at_four=self.trivial)
        if self.ds == "wiki":
            results["types"] = dict(self.types)
            goal = {**expected[name], **expected[ref+"_graph"]}
        else:
            goal = expected[ref]
        for k, v in goal.items():
            check(results[k] == v, f"{self.ds} {name} {k} mismatch: {results[k]} vs {v}")
        return results


def main(ds, raw, out, archive):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    raw, work = raw/ds, out/ds
    work.mkdir(exist_ok=True, parents=True)
    files = wiki.FILES if ds == "wiki" else HP_FILES
    for name, sha in files.items():
        check(wiki.digest(raw/name) == sha, "Bad source digest: "+name)
    ref = archive/ds/"scores.npz"
    with np.load(ref, allow_pickle=False) as z:
        lengths, y, clusters = z["lengths"], z["y"], z["cluster"]
    split = {s: Audit(ds) for s in ("train","test")}
    print(ds, "verified raw files", flush=True)
    stream = wiki_stream(raw, work) if ds == "wiki" else hotpot_stream(raw)
    with ExitStack() as stack:
        fs = {s:stack.enter_context((work/(s+".partial")).open("wb")) for s in split}
        for name, item in stream:
            targets = split[name].emit(fs[name], item)
            n = len(split[name].ids)
            if name == "test":
                check(lengths[n-1] == len(targets) and np.array_equal(
                    y[n-1], targets + [0]*(10-len(targets))), "Wrong H10 holdout labels")
            if n % 2500 == 0:
                print(ds, name, n, flush=True)
    info = {s:obj.finish(s) for s,obj in split.items()}
    check(len(y) == len(split["test"].ids) and np.array_equal(
        np.unique(split["test"].clusters, return_inverse=True)[1].reshape(-1), clusters), "H10 clusters differ")
    check(set(split["train"].ids).isdisjoint(split["test"].ids), "ID leak")
    info.update(dataset=ds, files=files, h10_scores_sha256=wiki.digest(ref),
                archived_labels_and_clusters_verified=True, expected=EXPECTED[ds])
    for s in split:
        (work/(s+".partial")).replace(work/(s+".jsonl"))
    (work/"split.json").write_bytes((json.dumps(info, indent=2)+"\n").encode())
    print(ds, "verified H10 inputs and labels", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("wiki", "hotpot"), required=True)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("work"))
    parser.add_argument("--archive", type=Path, default=Path("data/old"))
    args = parser.parse_args()
    main(args.dataset, args.raw, args.out, args.archive)
