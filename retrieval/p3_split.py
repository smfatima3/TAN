"""Deterministic, fresh question cohorts for the Phase 3 supplied-pool study.

Question types are training strata and diagnostic labels only. No question,
passage, answer or raw identifier is written into the returned audit.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq
import h6_hotpot as hp
import h9_data as h9
import h10_data as wiki
from h11_run import EXPECTED


N_TRAIN = {"wiki": 8000, "hotpot": 12000}
N_TEST = {"wiki": 2000, "hotpot": 3000}
N_VALID = {"wiki": 500, "hotpot": 750}
SALT = "TAN-p3-independent-1\0"
norm = wiki.norm


def _rank(row):
    return sha256((SALT+row["id"]).encode()).digest()


def _digest(lines):
    return sha256("\n".join(lines).encode()).hexdigest()


def _summary(rows):
    return dict(questions=len(rows), candidates=sum(len(r["context"]["title"]) for r in rows),
                types=dict(Counter(r["type"] for r in rows)),
                ids_sha256=_digest(r["id"] for r in rows),
                questions_sha256=_digest(norm(r["question"]) for r in rows))


def _passages(r, body_only):
    c = r["context"]
    for title, sentences in zip(c["title"], c["sentences"], strict=True):
        body = norm(" ".join(sentences))
        yield sha256((body if body_only else norm(title)+"\0"+body).encode()).digest()


def _inventory(rows, body_only):
    return {key for r in rows for key in _passages(r, body_only)}


def _canonical(r):
    return dict(id=r["_id"], question=r["question"], answer=r["answer"], type=r["type"],
                context=dict(title=[t for t, _ in r["context"]],
                             sentences=[s for _, s in r["context"]]),
                supporting_facts=dict(title=[t for t, _ in r["supporting_facts"]]))


def _unique(rows, blocked=()):
    seen = set(blocked)
    for r in sorted(rows, key=_rank):
        q = norm(r["question"])
        if q and q not in seen:
            seen.add(q)
            yield r


def _wiki(cache):
    # Replay H10 before sampling. Its own checksums pin both Parquet files.
    fit, old, prior = wiki.load(cache)
    for s in ("train", "test"):
        if prior[s] != EXPECTED["wiki"][s]:
            raise ValueError("Changed H10 2Wiki cohort "+s)
    forbidden = {r["_id"] for r in fit+old}
    blocked = {norm(r["question"]) for r in fit+old}
    cols = ["_id", "type", "question", "context", "supporting_facts", "answer"]
    table = pq.read_table(wiki.obtain(cache,"dev.parquet"), columns=cols, use_threads=False)
    allowed, rejects = wiki.select((r for r in wiki.ordered(table)
                                   if r["_id"] not in forbidden and norm(r["question"]) not in blocked),
                                  len(table))
    del table
    pool = list(_unique(_canonical(r) for r in fit))
    fresh = sorted(map(_canonical, allowed), key=_rank)
    nt, ne = N_TRAIN["wiki"], N_TEST["wiki"]
    train = pool[:nt]
    seen = _inventory(train, True)
    test = [r for r in fresh if seen.isdisjoint(_passages(r, True))][:ne]
    rule = "hash order, exclude normalized training bodies"
    if len(test) < ne:
        # If necessary, remove conflicting old fit rows before truncating to
        # nt. The choice uses only input overlap, never labels or scores.
        index = defaultdict(set)
        for i, r in enumerate(pool):
            for k in _passages(r, True):
                index[k].add(i)
        conflicts = [set().union(*(index.get(k, ()) for k in _passages(r, True))) for r in fresh]
        dropped, test = set(), []
        for i in sorted(range(len(fresh)), key=lambda j: len(conflicts[j])):
            if len(dropped | conflicts[i]) <= len(pool)-nt:
                dropped.update(conflicts[i])
                test.append(fresh[i])
                if len(test) == ne:
                    break
        train = [r for i,r in enumerate(pool) if i not in dropped][:nt]
        test.sort(key=_rank)
        rule = "fewest conflicting old training rows, hash tie-break, drop conflicts"
    info = dict(source=wiki.REPO, revision=wiki.REVISION, files=wiki.FILES,
                prior_train=prior["train"], prior_test=prior["test"],
                source_counts=prior["source_counts"], fresh_eligible=len(fresh),
                source_split="unused development", selection=rule, eligibility_exclusions=rejects)
    return train, test, forbidden, blocked, info


def _hot_type(value, names):
    if isinstance(value, int):
        if not names or not 0 <= value < len(names):
            raise ValueError("Missing HotpotQA ClassLabel metadata or invalid index")
        value = names[value]
    if not isinstance(value,str) or value.strip().casefold() not in ("bridge","comparison"):
        raise ValueError("Unrecognized HotpotQA question type")
    return value.strip().casefold()


def _hot_rows(cache, selected=None):
    cols = ["id","type","question","answer","context.title","context.sentences",
            "supporting_facts.title"]
    for name in hp.FILES:
        if name.startswith("train-"):
            file = pq.ParquetFile(cache/name)
            metadata = file.schema_arrow.metadata or {}
            features = json.loads(metadata.get(b"huggingface",b"{}")).get("info",{}).get("features",{})
            names = features.get("type",{}).get("names")
            for b in file.iter_batches(batch_size=512,columns=cols,use_threads=False):
                if selected is not None:
                    ids = [j for j,k in enumerate(b.column("id").to_pylist()) if k in selected]
                    if not ids:
                        continue
                    b = b.take(ids)
                for row in b.to_pylist():
                    row["type"] = _hot_type(row["type"],names)
                    yield row


def _hot_hash(row, digest):
    """Exactly H6's content-only permutation, without building training graphs."""
    q = row["question"]
    titles, bodies, passages = h9._content(row, range(len(row["context"]["title"])))
    salt = sha256(("TAN-h3-1\0"+q).encode()).digest()
    order = sorted(range(len(titles)),
                   key=lambda i: sha256(salt+(titles[i]+"\0"+bodies[i]).encode()).digest())
    digest.update(json.dumps([q,[passages[i] for i in order]], ensure_ascii=False,
                             separators=(",",":")).encode()+b"\n")


def _hotpot(cache):
    hp.obtain(cache)
    fit, old, dev, prior = h9.select(cache)
    forbidden = fit | old | dev
    blocked = {norm(r["question"]) for r in hp.stream(cache, "validation")}
    dev_q = blocked.copy()
    digests = {"train":sha256(), "holdout":sha256()}
    pool, old_ids, old_questions = [], [], []
    for r in _hot_rows(cache, fit | old):
        q = norm(r["question"])
        blocked.add(q)
        is_fit = r["id"] in fit
        _hot_hash(r, digests["train" if is_fit else "holdout"])
        if is_fit:
            pool.append(r)
        else:
            old_ids.append(r["id"])
            old_questions.append(q)
    for s, d in digests.items():
        if d.hexdigest() != EXPECTED["hotpot"][s]["input_sha256"]:
            raise ValueError("Changed H10 HotpotQA input cohort "+s)
    prior_train = _summary(pool)
    prior_test = dict(questions=len(old_ids), ids_sha256=_digest(old_ids),
                      questions_sha256=_digest(old_questions))
    train = list(_unique(pool, dev_q))[:N_TRAIN["hotpot"]]
    del pool
    seen = _inventory(train, False)
    candidates = []
    rejected = Counter()
    for r in _hot_rows(cache):
        if r["id"] in forbidden or norm(r["question"]) in blocked:
            rejected["old_id_or_question"] += 1
        elif hp.exclusion(r) or not 4 <= len(r["context"]["title"]) <= 10:
            rejected["ineligible"] += 1
        elif not seen.isdisjoint(_passages(r,False)):
            rejected["training_passage"] += 1
        else:
            candidates.append(r)
    test = list(_unique(candidates))[:N_TEST["hotpot"]]
    info = dict(source=hp.REPO, revision=hp.REVISION, files=hp.FILES,
                prior_train=prior_train, prior_test=prior_test,
                prior_inputs_sha256={k:v.hexdigest() for k,v in digests.items()},
                prior_official_dev=len(dev), source_counts=prior["source_counts"],
                source_split="unused training release", selection="hash order after exclusions",
                fresh_eligible=len(candidates), eligibility_exclusions=dict(rejected))
    return train, test, forbidden, blocked, info


def load(root, ds):
    """The last N_VALID[ds] training examples form the internal pilot split."""
    cache = Path(root)/"raw"
    cache.mkdir(exist_ok=True, parents=True)
    train, test, forbidden, blocked, info = {"wiki":_wiki,"hotpot":_hotpot}[ds](cache)
    if (len(train),len(test)) != (N_TRAIN[ds],N_TEST[ds]):
        raise ValueError(f"Not enough disjoint {ds} pools: {len(train)} train, {len(test)} test")
    for rows in (train,test):
        if (len({r["id"] for r in rows})!=len(rows)
                or len({norm(r["question"]) for r in rows})!=len(rows)):
            raise ValueError("Repeated ID or normalized question")
    ids = {r["id"] for r in test}
    qs = {norm(r["question"]) for r in test}
    overlap = dict(prior_ids=len(forbidden & ids), prior_normalized_questions=len(blocked & qs),
                   ids=len(ids & {r["id"] for r in train}),
                   normalized_questions=len(qs & {norm(r["question"]) for r in train}),
                   normalized_title_body=len(_inventory(train,False) & _inventory(test,False)))
    if ds == "wiki":
        overlap["normalized_bodies"] = len(_inventory(train,True) & _inventory(test,True))
    if any(overlap.values()):
        raise ValueError(f"Split overlap {overlap}")
    k = N_VALID[ds]
    expected_types = ({"comparison","compositional","inference"} if ds=="wiki"
                      else {"comparison","bridge"})
    if (not {r["type"] for r in train+test} <= expected_types
            or len({r["type"] for r in train[:-k]}) < 2):
        raise ValueError("Unknown question type or insufficient training strata")
    info.update(dataset=ds, salt=SALT, normalization="NFKC, casefold, collapse whitespace",
                train=_summary(train), test=_summary(test), overlap=overlap,
                pilot_fit=_summary(train[:-k]), pilot_valid=_summary(train[-k:]),
                pilot_shared_title_body=len(_inventory(train[:-k],False) & _inventory(train[-k:],False)))
    return train,test,info
