"""Offline label audit for a bridge run ZIP and the pinned QASPER validation cache.

Rebuild question and paragraph indices in Parquet order, independently of the
training loader. The ZIP records indices, counts and labels, not the source text.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import pyarrow.parquet as pq


SHA256 = "089781b91c337d348dd9e8b57cc8adc100ed2d9cab84a6127402bcccf1559222"


def expected_labels(cache):
    path = Path(cache) / "qasper-validation.parquet"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Wrong validation Parquet digest")
        stream.seek(0)
        papers = pq.ParquetFile(stream).read(columns=["id", "full_text", "qas"]).to_pylist()
    if len(papers) != 281 or len({p["id"] for p in papers}) != 281:
        raise ValueError("Unexpected validation papers")
    labels = []
    for pid, paper in enumerate(papers):
        paragraphs = [" ".join(t.split()) for section in paper["full_text"]["paragraphs"]
                      for t in section if t and t.strip()]
        qas = paper["qas"]
        for _, answers in zip(qas["question"], qas["answers"], strict=True):
            gold, groups, singleton = set(), set(), False
            for answer in answers["answer"]:
                if answer["unanswerable"]:
                    continue
                texts = {" ".join(t.split()) for t in answer["evidence"] if t and t.strip()}
                # The union admits incomplete matches and all repeated occurrences.
                matches = tuple(i for i, text in enumerate(paragraphs) if text in texts)
                gold.update(matches)
                if not texts or any(paragraphs.count(t) != 1 for t in texts):
                    continue
                if len(matches) == 1:
                    singleton = True
                elif len(matches) in (2, 3):
                    groups.add(matches)
            if gold:
                labels.append(dict(qid=len(labels), pid=pid, n=len(paragraphs), gold=sorted(gold),
                                   groups=list(map(list, sorted(groups))), singleton=singleton))
    multi = [r for r in labels if r["groups"]]
    counts = (len(labels), len({r["pid"] for r in labels}), len(multi),
              len({r["pid"] for r in multi}), sum(r["singleton"] for r in multi))
    if counts != (888, 276, 217, 155, 102):
        raise ValueError(f"Unexpected validation coverage {counts}")
    return labels


def verify(run, cache):
    expected = expected_labels(cache)
    counts = Counter()
    with zipfile.ZipFile(run) as archive:
        if archive.namelist().count("records.jsonl") != 1:
            raise ValueError("Expected exactly one records.jsonl")
        with archive.open("records.jsonl") as stream:
            for line, raw in enumerate(stream, 1):
                row = json.loads(raw)
                key = (row["mode"], row["seed"])
                qid = counts[key]
                if qid >= len(expected):
                    raise ValueError(f"Extra records for {key}")
                for field, value in expected[qid].items():
                    if json.dumps(row.get(field)) != json.dumps(value):
                        raise ValueError(f"Line {line}, {key}, question {qid}: {field} mismatch")
                order = row["order"]
                if (len(order) != min(10, row["n"]) or len(set(order)) != len(order)
                        or any(type(i) is not int or not 0 <= i < row["n"] for i in order)):
                    raise ValueError(f"Line {line}: invalid candidate ranking")
                counts[key] += 1
        if "manifest.json" in archive.namelist():
            fits = json.loads(archive.read("manifest.json"))["fits"]
            if len(fits) != len(counts) or {(f["mode"], f["seed"]) for f in fits} != set(counts):
                raise ValueError("Records disagree with declared fits")
    if not counts or any(n != len(expected) for n in counts.values()):
        raise ValueError("Each fit must contain all 888 validation questions in order")
    return {"fits": len(counts), "records": sum(counts.values()), "questions": len(expected),
            "papers": 276, "eligible": 217, "eligible_papers": 155, "with_singleton": 102}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    try:
        print("PASS", json.dumps(verify(args.run, args.cache)))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        raise SystemExit(f"FAIL: {error}") from error
