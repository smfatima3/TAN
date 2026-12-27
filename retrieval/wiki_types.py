"""Post hoc 2Wiki question-type breakdown. Each cohort uses all saved fits.

For offline replay place this script beside analyze_h10.py and analyze_h9.py.
python retrieval/wiki_types.py --input DIR --out breakdown.json
DIR must contain scores.npz and types.npy. Only NumPy is required.

Optional regeneration from the pinned development Parquet requires PyArrow
and h10_data.py. No network access, fitting, answers or IDs in types.npy.
python retrieval/wiki_types.py --dev PATH/dev.parquet --out DIR/types.npy
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
import numpy as np

import analyze_h10 as study


TYPES = ("comparison", "compositional", "inference")
COUNTS = (713, 1397, 390)
ORDER_HASH = "d0e4e11e35e37c9810fe3a874ef07de227aa85cb1c68c1b65d463433a13944a1"
TYPE_HASH = "722ed0092b367c21709a94bbdc81fd2e4cf58ede9f0eb89a6afbb970e119dced"
CLUSTER_HASH = "6f4859355bdc3b379cc654bbd8f63e1cae69817739004083d4d689bfed3c8b21"
GOLD_HASH = "0d0279921bd52d61c3650c907eea611af146cc71b3534834ea68c496f819a1fc"


def hash_array(a, dtype):
    return sha256(np.asarray(a, dtype=dtype).tobytes(order="C")).hexdigest()


def build(dev, out):
    """Align via the exact development selection and ID ordering of the runner."""
    import pyarrow.parquet as pq
    import h10_data as source
    if source.digest(dev) != source.FILES["dev.parquet"]:
        raise ValueError("Unexpected source Parquet")
    rows, _ = source.select(source.ordered(pq.read_table(dev)), source.N_TEST)
    digest = sha256("\n".join(row["_id"] for row in rows).encode()).hexdigest()
    if digest != ORDER_HASH:
        raise ValueError("Development row order differs from the pinned selection")
    kinds = np.array([TYPES.index(row["type"]) for row in rows], np.uint8)
    validate_types(kinds)
    if out.suffix != ".npy":
        raise ValueError("Specify a .npy output")
    out.parent.mkdir(exist_ok=True, parents=True)
    np.save(out, kinds, allow_pickle=False)


def validate_types(kinds):
    study.require(kinds.dtype == np.uint8 and kinds.shape == (sum(COUNTS),)
                  and np.array_equal(np.bincount(kinds), COUNTS)
                  and hash_array(kinds, "u1") == TYPE_HASH, "Unexpected type vector or row order")


def summarize(data, kinds):
    validate_types(kinds)
    args = study.read_scores(data)
    values, clusters, lengths, clean, _ = args
    # Independently pinned from the development file using the H6 content-keyed
    # passage order and normalized question clusters. Test both axes of alignment.
    study.require(hash_array(clusters, "<i8") == CLUSTER_HASH
                  and hash_array(data["y"], "u1") == GOLD_HASH
                  and (lengths == 10).all() and clean.all(), "Unexpected score rows or candidate order")
    groups = {name: study.cohort(*args, kinds == i, study.REPEATS)
              for i, name in enumerate(TYPES)}
    # Check that every reported statistic in the means tables recovers the
    # original overall mean when weighted by subgroup size.
    for method, scores in values.items():
        fields = study.QA_FIELDS if method == "gold" else study.FIELDS + (
            study.QA_FIELDS if "gold" in values else ())
        for j, field in enumerate(fields):
            pooled = sum(g["questions"] * g["means"][method][field] for g in groups.values())
            study.require(abs(pooled/len(kinds) - scores[..., j].mean()) < 1e-8,
                          "Group means do not reconstruct " + method + " " + field)
    return dict(dataset="2WikiMultihopQA, selected development questions",
                analysis="Post hoc. Means in percent and differences in percentage points. "
                         "Subgroups use the same models and cutoffs as the main analysis. "
                         "No multiplicity correction or formal between-type contrast.",
                bootstrap=dict(seed=study.RNG_SEED, draws=study.REPEATS, confidence=.95,
                               method="Marginal paired intervals within type. Resample question "
                                      "clusters and matched seeds with replacement."),
                seeds=list(study.SEEDS), type_codes=list(TYPES), results=groups)


def analyze(folder, target):
    scores, codes = folder/"scores.npz", folder/"types.npy"
    if target.resolve() in {scores.resolve(), codes.resolve()}:
        raise ValueError("Do not overwrite input data")
    with np.load(scores, allow_pickle=False) as a:
        report = summarize(dict(a), np.load(codes, allow_pickle=False))
    report["scores_sha256"] = sha256(scores.read_bytes()).hexdigest()
    report["types_sha256"] = sha256(codes.read_bytes()).hexdigest()
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path)
    mode.add_argument("--dev", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.dev:
        build(args.dev, args.out)
    else:
        result = analyze(args.input, args.out)
        for kind, g in result["results"].items():
            print(kind, g["questions"], g["yesno_questions"])
            for method, row in g["means"].items():
                print(method, {k: round(x, 3) for k, x in row.items()})
