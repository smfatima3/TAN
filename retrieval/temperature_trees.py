"""Post hoc comparison with a single lexical tree fit, conditional on its scores.

python retrieval/temperature_trees.py --input DIR --out report.json
Pass the folder containing scores.npz. Only NumPy is required.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
import numpy as np
from analyze_h10 import ENCODERS, FIELDS, QA_FIELDS, REPEATS, RNG_SEED, SEEDS, limits, read_scores


def analyze(root):
    src = root/"scores.npz"
    with np.load(src, allow_pickle=False) as z:
        values, clusters, lengths, _, _ = read_scores(z)
    delta = np.stack([values[e+"_temperature"] - values["trees"] for e in ENCODERS], axis=2)
    _, low, high, _ = limits(delta, clusters)
    results = {}
    for i, e in enumerate(ENCODERS):
        block = results[e] = {}
        for j, key in enumerate(FIELDS + QA_FIELDS):
            col = delta[:, :, i, j]
            block[key] = dict(points=float(col.mean()), low=float(low[i, j]),
                              high=float(high[i, j]), paired_seed_points=col.mean(1).tolist())
    return dict(questions=len(lengths), scores_sha256=sha256(src.read_bytes()).hexdigest(),
                seeds=list(SEEDS), draws=REPEATS, rng_seed=RNG_SEED,
                scope="Exploratory. Temperature minus a single lexical tree fit, percentage points. "
                      "Marginal paired 95% intervals over seeds and question clusters, conditional "
                      "on that tree. No correction for model selection or multiple testing.",
                results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.suffix != ".json":
        raise ValueError("Expected a JSON report path")
    result = analyze(args.input)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    for e, fields in result["results"].items():
        for k in ("complete2", "f1"):
            print(e, k, fields[k])
