"""Exploratory analysis after observing the matched H5 fits. No parameter changes."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from analyze_h5 import (SEEDS, REFERENCE, _check_inputs, _grid, _references,
                        _predictions, intervals, _require, _digest)


def compare(a, b, mask, clusters):
    diff = (a-b)[:,mask,0]
    lo, hi = intervals(diff, clusters[mask])
    return dict(points=float(diff.mean()), low=float(lo), high=float(hi),
                wins=int((diff.mean(1)>0).sum()))


def analyze(runs, reference=REFERENCE):
    old = json.loads(reference.read_bytes())
    digests = _check_inputs(runs, old)
    out = dict(exploratory=True, archive_sha256=digests, results={})
    for ds in ("qasper", "musique"):
        path = runs/f"TAN-h5-{ds}.zip"
        digests[path.name] = _digest(path)
        with ZipFile(runs/"TAN-h4-complete.zip") as base, ZipFile(runs/"TAN-h4-repeats.zip") as extra:
            rows, score, methods = _references(runs, old, ds, base, extra)
        with ZipFile(path) as z:
            _grid(z, ds, old["results"][ds]["labels_sha256"])
            for mode in ("learned1","equal1","learned3","equal3"):
                methods[mode] = np.stack([_predictions(z, mode, seed, score)[mode] for seed in SEEDS])
            with np.load(BytesIO(z.read("artifacts/learned3-42.npz"))) as f:
                graph = f["edges"][:,:3]
        clusters = np.array([str(r["cluster"]) for r in rows])
        populations = {"all":score.eligible}
        if ds == "musique":
            with ZipFile(runs/"TAN-h3-musique.zip") as z:
                with np.load(BytesIO(z.read("artifacts/hybrid-42.npz"))) as f:
                    same = (graph == f["edges"]).all(axis=1)
            identical = np.logical_and.reduceat(same, score.n.cumsum()-score.n)
            hops = np.array([r["hops"] for r in rows])
            _require(all(len(r["gold"])==r["hops"] for r in rows), "support count")
            populations.update({str(h):hops==h for h in (2,3,4)})
            populations["same_reader"] = identical
            populations["same_reader_four"] = identical & (hops==4)
        result = {}
        for name, use in populations.items():
            record = dict(questions=int(use.sum()),
                          one_step_minus={k:compare(methods["learned1"],methods[k],use,clusters)
                              for k in ("h3_hybrid","equal1","setce")},
                          three_step_minus_h3=compare(methods["learned3"],methods["h3_hybrid"],use,clusters))
            if name in ("2","3","4"):
                h = int(name)
                hist = {}
                for arm, v in methods.items():
                    found = v[:,use,2]*h/100.
                    hits = np.rint(found).astype(int)
                    _require(np.allclose(hits,found,atol=1e-8) and
                             np.array_equal((hits==h)*100, v[:,use,0]), "hit count mismatch")
                    counts = np.bincount((h-hits).ravel(),minlength=h+1)
                    fifth = int(np.sum((v[:,use,4]>0) & (hits<h)))
                    hist[arm] = dict(missing_at_four=counts.tolist(),
                                     total=int(counts.sum()),completed_at_five=fifth)
                record["support_counts"] = hist
            result[name] = record
        out["results"][ds] = result
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--reference",type=Path,default=REFERENCE)
    args = cli.parse_args()
    args.out.write_bytes((json.dumps(analyze(args.runs,args.reference),indent=2,allow_nan=False)+"\n").encode())
