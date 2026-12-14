"""Pinned public splits with integrity, identity and text overlap checks."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
import requests

SPLITS = ("train", "validation", "test")
# SHA256 of each upstream Parquet file in SPLITS order.
SOURCES = {
    "goemotions": (
        "google-research-datasets/go_emotions", "simplified",
        "add492243ff905527e67aeb8b80c082af02207c3", (43410, 5426, 5427),
        (
            "b7d74279616ae7c9b8374ab62ea9f9d6504d36a577bb17f745d720dc2b0d4e76",
            "d46ad5633c4fa41829d22d549743a7bf858d94129536a02af7280c281db5e63a",
            "fd0953e535ba2569edc6a1daaa1133f8e4b9071691d540c9bab812fda132bc26",
        ),
    ),
    "ledgar": (
        "coastalcph/lex_glue", "ledgar",
        "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c", (60000, 10000, 10000),
        (
            "e2901d9e019f5652dadda839d488155c681e50b90bd33f00574949418827867d",
            "55ef0deada1ed75bbf13c68fdd1c1a1ebfa5b09176d5e68b92499234f51d6c9f",
            "af9ed0ec09545d39449ffddca3996a1a7774e2bd0a9d6fc09d4e9dd067892a7a",
        ),
    ),
}


def verified_file(path, url, digest):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        response = requests.get(url, timeout=(15, 120))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"Unexpected download digest for {path}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(response.content)
        Path(temp.name).replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Corrupt cache entry {path}. Remove it before retrying.")
    return path


def audit(rows, task):
    """Reject overlapping IDs. Report repeated text separately from identity."""
    seen_ids, text_sets, report = set(), {}, {}
    for split in SPLITS:
        items = rows[split]
        if not items:
            raise ValueError(f"Empty split: {split}")
        texts = {r["text"] for r in items}
        if task == "goemotions":
            ids = {r["id"] for r in items}
            if len(ids) != len(items) or not all(ids) or ids & seen_ids:
                raise ValueError(f"Missing or repeated GoEmotions IDs in {split}")
            seen_ids.update(ids)
        overlap = {s: len(texts & previous) for s, previous in text_sets.items()}
        if task == "ledgar" and any(overlap.values()):
            # LEDGAR has no provision ID column. Exact text is a weaker check.
            raise ValueError(f"Repeated LEDGAR text across splits in {split}")
        report[split] = {"rows": len(items), "distinct_texts": len(texts),
                         "distinct_text_overlap": overlap}
        text_sets[split] = texts
    return report


def load(task, cache=Path(".cache")):
    repo, subset, revision, sizes, digests = SOURCES[task]
    base = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{subset}"
    rows = {}
    for split, size, digest in zip(SPLITS, sizes, digests):
        url = f"{base}/{split}-00000-of-00001.parquet"
        path = verified_file(Path(cache) / subset / f"{split}.parquet", url, digest)
        data = pq.read_table(path)
        if len(data) != size:
            raise ValueError(f"Unexpected size for {split}: {len(data)}")
        rows[split] = data.to_pylist()
    return rows, {"repo": repo, "subset": subset, "revision": revision,
                  "sha256": dict(zip(SPLITS, digests)), "splits": audit(rows, task)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SOURCES)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    print(json.dumps(load(args.task, args.cache)[1], indent=2))
