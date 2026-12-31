"""Recreate the historical hybrid from a new Source fit and compare Phase 2.

Takes fresh local H10 and P2 training directories rather than assuming access
to the original score files. This command never changes the reference models.
"""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

import p1_data
import p1_eval
import p1_features
import p1_model


def compare(ref, pred, joint):
    pairs = p1_eval.validate(ref, pred)
    for key in p1_eval.META:
        if not np.array_equal(ref[key], joint[key]):
            raise ValueError(f"Phase 2 mismatch in {key}")
    mask = np.arange(10) < ref["lengths"][:, None]
    gold = ref["y"].astype(bool)
    result = {}
    for enc in ("mini", "bge"):
        top = p1_eval.rank(joint[enc + "_first"], mask, len(p1_eval.SEEDS))
        conditional = joint[enc + "_joint"]
        if not np.array_equal(top[:, :, 0], conditional[:, :, 0]):
            raise ValueError("Phase 2 anchor has changed")
        methods = {"source": pairs[enc + "_temperature"], "phase1": pairs[enc + "_joint"],
                   "phase2_independent": top, "phase2_conditional": conditional,
                   "phase2_unordered": joint[enc + "_set"]}
        result[enc] = {}
        for name, indices in methods.items():
            if (indices.shape != top.shape or indices.dtype.kind not in "iu"
                    or (indices < 0).any() or (indices >= ref["lengths"][None, :, None]).any()
                    or (indices[:, :, 0] == indices[:, :, 1]).any()):
                raise ValueError("Invalid pairs for " + name)
            hits = np.take_along_axis(gold[None], indices, axis=2).all(axis=2)
            result[enc][name] = float(100 * hits.mean())
    return result


def refit(ds, root):
    work = root / "hybrid"
    folder = work / ds
    if folder.exists():
        raise FileExistsError(f"Choose a fresh hybrid fit directory. Found {folder}")
    ref = root / "source" / ds / "scores.npz"
    joint = root / "conditional" / ds / "scores.npz"
    if not (ref.is_file() and joint.is_file()):
        raise ValueError("Run the Source and Phase 2 models first")
    p1_data.main(ds, root / "raw", work, root / "source")
    counts = (10000, 2500) if ds == "wiki" else (20000, 10000)
    for split, count in zip(("train", "test"), counts):
        p1_features.split(folder, split, count)
    for key in ("pair", "conditional", "node"):
        p1_model.fit(folder, key)
    p1_model.predict(folder, ref)
    with (np.load(ref, allow_pickle=False) as old,
          np.load(folder / "pred.npz", allow_pickle=False) as pred,
          np.load(joint, allow_pickle=False) as new):
        result = compare(dict(old), dict(pred), dict(new))
    text = json.dumps(result, indent=2, allow_nan=False)
    (folder / "complete2.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--dataset", choices=("wiki", "hotpot"), required=True)
    args = parser.parse_args()
    refit(args.dataset, args.work)
