"""Standalone CUDA runner for the fixed-pool comparison study."""
import argparse
import os
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"

import torch
import h4_run as h4


def main(root, include_weights=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime")
    torch.set_num_threads(1)
    root=root.resolve()
    h4.setup(root)
    # The local path runs CPU preparation sequentially to reduce RAM pressure.
    print(h4.parse(root),flush=True)
    h4.inputs(root)
    path=root/"calls.json"
    while True:
        stage=h4.next_stage(root)
        if stage=="complete":
            break
        if stage=="retrieval":
            h4.pair_paths(root)
            continue
        if stage in ("inputs","graphs"):
            raise ValueError("Missing prepared inputs")
        stat=h4.run_gpu(root,stage)
        calls=h4.read(path) if path.exists() else []
        calls.append(stat)
        h4.write_json(path,calls)
        print(stat,flush=True)
    print(h4.export(root,root/"TAN-h4-complete.zip"))
    if include_weights:
        print(h4.checkpoint_zip(root,root/"TAN-h4-weights.zip"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,required=True,help="A fresh directory or this run's resume directory.")
    cli.add_argument("--weights",action="store_true",help="Also export learned ParaSet and SetCE weights.")
    args=cli.parse_args()
    main(args.work,args.weights)
