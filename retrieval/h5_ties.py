"""Reconstruct the archived reader graph when TF-IDF scores tie across platforms.

This optional replay step writes to a NEW directory. Training inputs and raw
runs are never edited. No support flags or scores are used to order ties.
"""
import argparse
from collections import Counter
from io import BytesIO
import itertools
import json
import math
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np

import h5_data as data
from h3_musique import WORDS, FILES
from analyze_h4 import _require as check, _sha


def cosine(bodies):
    """An independent scalar, body-only TF-IDF calculation using accurate sums."""
    counts = [Counter(WORDS.findall(t.lower())) for t in bodies]
    df = Counter(w for c in counts for w in c)
    idf = {w: 1+math.log((len(counts)+1)/(v+1)) for w, v in df.items()}
    vectors = []
    for c in counts:
        vals = {w: (1+math.log(v))*idf[w] for w, v in c.items()}
        norm = max(1e-15, math.sqrt(math.fsum(t*t for t in vals.values())))
        vectors.append({w:v/norm for w, v in vals.items()})
    return np.array([[math.fsum(a[w]*b[w] for w in a.keys() & b.keys())
                      for b in vectors] for a in vectors])


def tied(sim, indexes):
    n = len(sim)
    check(indexes.shape == (n,3) and indexes.min() >= 0 and indexes.max() < n, "invalid links")
    check(not (np.diff(np.sort(indexes, axis=1)) == 0).any(), "repeated destination")
    check(not (indexes == np.arange(n)[:,None]).any(), "self link")
    scores = sim.copy()
    np.fill_diagonal(scores, -np.inf)
    ideal = np.sort(scores, axis=1)[:, -3:][:, ::-1]
    error = float(np.max(np.abs(np.take_along_axis(scores, indexes, 1) - ideal)))
    check(error <= 1e-14, "destination is not a tied top-three neighbor")
    return error


def restore(work, runs, out):
    check(not out.exists(), "Select an unused output directory")
    folder = work/"musique"
    raw = work/"raw/musique_ans_v1.0_dev.jsonl"
    check(data.sha(raw) == FILES[raw.name], "input archive")
    with np.load(folder/"validation.npz", allow_pickle=False) as z:
        parts = {k:z[k] for k in z.files}
    with ZipFile(runs/"TAN-h5-musique.zip") as z:
        manifest = json.loads(z.read("manifest.json"))
        check(manifest["data"] == data.read(folder/"ready.json"), "different inputs")
        check(data.sha(folder/"validation.json") == data.EXPECTED["musique"][-1], "labels")
        rec = manifest["fits"][0]
        buf = z.read(f"artifacts/{rec['mode']}-{rec['seed']}.npz")
        check(_sha(buf) == rec["predictions_sha256"], "archive digest")
        with np.load(BytesIO(buf), allow_pickle=False) as artifact:
            target = artifact["edges"]
            check(np.array_equal(artifact["lengths"], parts["lengths"]), "candidate counts")
    local = parts["edges"]
    check(target.shape == local.shape, "graph shape")
    changed = (target != local).any(1)
    info = dict(rows=int(changed.sum()), total=len(local), questions=0, by_hop={},
                membership_changes=int(np.any(np.sort(target[:,:3],1) != np.sort(local[:,:3],1),1).sum()),
                tolerance=1e-14, max_error=0., numpy=np.__version__, run_numpy=manifest["numpy"])
    start = 0
    labels = data.read(folder/"validation.json")
    with raw.open("rb") as reader:
        for j, (r, line) in enumerate(zip(labels,reader,strict=True)):
            sl = slice(start, start+r["n"])
            start += r["n"]
            if not changed[sl].any():
                continue
            item = json.loads(line)
            by_id = {p["idx"]:p for p in item["paragraphs"]}
            ordered = [by_id[i] for i in r["order"]]
            titles = [p["title"] for p in ordered]
            bodies = [p["paragraph_text"] for p in ordered]
            sim = cosine(bodies)
            old, new = parts["topic"][sl], target[sl,:3]
            check(np.array_equal(old, local[sl,:3]), "reader prefix")
            info["max_error"] = max(info["max_error"], tied(sim, old), tied(sim, new))
            # Rebuild all six destinations and the associated features from raw text.
            f = data.links(item["question"], titles, bodies)
            edges, attr = data.graph(new, f)
            check(np.array_equal(edges, target[sl]), "unexplained lexical link difference")
            parts["topic"][sl] = new
            parts["edges"][sl] = edges
            parts["attributes"][sl] = attr
            info["questions"] += 1
            h = str(r["hops"])
            info["by_hop"][h] = info["by_hop"].get(h, 0)+1
    check(np.array_equal(parts["edges"],target), "incomplete reconstruction")
    # Copy just the files needed for replay. Training cannot use this directory.
    (out/"raw").mkdir(parents=True)
    shutil.copyfile(work/"raw/model.safetensors", out/"raw/model.safetensors")
    for ds in data.DATASETS:
        (out/ds).mkdir()
        for src in itertools.chain((work/ds).glob("tokens-*.npy"),
                                    (work/ds/k for k in ("ready.json","validation.json","order.npy"))):
            shutil.copyfile(src, out/ds/src.name)
    shutil.copyfile(work/"qasper/validation.npz", out/"qasper/validation.npz")
    np.savez(out/"musique/validation.npz", **parts)
    (out/"ties.json").write_bytes((json.dumps(info,indent=2)+"\n").encode())
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work","runs","out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    print(restore(args.work, args.runs, args.out))
