"""Retrospective H8 checks on HotpotQA. No retraining or model selection."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import analyze_h8 as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate recorded sensitivity results")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    prior, current = root/"h7diag", root/"h8diag"
    masks = np.load(prior/"unseen.npy", allow_pickle=False)
    assert masks.dtype == bool and masks.sum(1).tolist() == [3280,916]
    assert hashlib.sha256(masks.tobytes()).hexdigest()=="225e670d4a4620523f24c5f430c48c3986d954d70c60e41e6c1fff5b011cdd47"
    data,_ = study.reference(prior, "hotpot")
    meta = json.loads((current/"provenance.json").read_bytes())
    raw = (current/"hotpot.npz").read_bytes()
    assert study._sha(raw) == meta["datasets"]["hotpot"]["anonymous_sha256"]
    pred = study.arrays(raw)
    assert np.array_equal(pred["seeds"], data["seeds"])
    scorer,_ = study.reconstruct(data,4)
    def complete(arr):
        return np.stack([scorer(s)[:,0:1] for s in arr])
    values = {"learned1":complete(data["learned1"]), "weighted":complete(pred["weighted"]),
              "pooled":complete(data["pooled"]), "lexical":complete(data["lexical"]),
              "tree":complete(data["tree"][None,:])}
    result = dict(exploratory=True, metric="HotpotQA distractor Complete@4",
                  contrasts="TAN-1 minus Weighted, then Weighted minus other comparators",
                  overlap="Full candidate title and body against the sampled training pools",
                  draws=study.REPEATS, rng=study.RNG_SEED, subsets={})
    for name,use in zip(("neither_support_seen","no_candidate_seen"),masks):
        row=study.cohort(values, ["complete"], data["cluster"], use)
        result["subsets"][name]=row
        print(name, row["means"], row["contrasts"]["learned1_minus_weighted"], flush=True)
    # More Monte Carlo draws, same resampling design. The main table remains at 10,000.
    original=study.REPEATS
    try:
        study.REPEATS=100000
        ci=study.limits(values["learned1"]-values["weighted"], data["cluster"])[:,0]
        result["full_split_precision"]=dict(draws=study.REPEATS, ci95=ci[1:3].tolist(),
                                            ci97_5=ci[[0,3]].tolist())
    finally:
        study.REPEATS=original
    print(result["full_split_precision"])
    report=current/"sensitivity.json"
    if args.write:
        study.write(report,result)
    else:
        study._require(json.loads(report.read_bytes())==result, "Sensitivity report mismatch")
        print("Verified HotpotQA overlap and bootstrap checks.")


if __name__=="__main__":
    main()
