"""Post hoc checks on the frozen H7 output. No fitting or model selection."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import verify_h7 as audit


@torch.inference_mode()
def check(archive, runs):
    audit.run.configure()
    audit.require(audit.study._digest(runs/"TAN-h6-40.zip") == audit.H6, "H6 reference")
    with ZipFile(archive) as z, ZipFile(runs/"TAN-h6-40.zip") as ref:
        meta = audit.manifest(z)
        rows, scorer, _ = audit.dataset(z, ref, "musique", meta["datasets"]["musique"]["info"])
        batches = audit.run.prev.batches("musique", rows, "cpu", False)
        output = dict(archive_sha256=audit.study._digest(archive), pooled_42={}, singleton_check={})
        for fit in meta["fits"]:
            mode, seed = fit["mode"], fit["seed"]
            if fit["dataset"] != "musique" or (mode == "pooled" and seed != 42):
                continue
            stem = f"musique/{mode}-{seed}"
            pred = z.read(stem+".npz")
            audit.require(audit.sha(pred) == fit["predictions_sha256"], "predictions")
            data = audit.arrays(pred)
            complete = scorer(data["scores"])[:, 0]
            if mode == "pooled":
                weights = z.read(stem+".safetensors")
                audit.require(audit.sha(weights) == fit["weights_sha256"], "weights")
                model = audit.run.ranker(384, mode).eval()
                model.load_state_dict(audit.load(weights))
                cpu = audit.run.evaluate(model, batches, rows)["scores"]
                delta = scorer(cpu)[:, 0] - complete
                output["pooled_42"] = dict(audit.rank_changes(scorer, data["scores"], cpu),
                                           complete_changed=int(np.count_nonzero(delta)),
                                           complete_delta_points=float(delta.mean()))
                continue
            # The saved singletons include the TAN residual in tanjoint.
            individual = scorer(data["singletons"])[:, 0]
            output["singleton_check"].setdefault(mode, []).append(dict(
                seed=seed, individual=float(individual.mean()), exhaustive=float(complete.mean()),
                gained=int((complete > individual).sum()), lost=int((complete < individual).sum())))
        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.write_text(json.dumps(check(args.archive, args.runs), indent=2, allow_nan=False)+"\n",
                        encoding="utf-8")
