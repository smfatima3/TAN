"""Reproduce Phase 3 on a single machine. Default action is CPU preflight."""
import argparse
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
from pathlib import Path
import json
import torch
import h10_reader as reader
import p3_run as run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--dataset",choices=("wiki","hotpot","both"),default="both")
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    p.add_argument("--train",action="store_true",help="Run the full study after passing both CPU pilots")
    args=p.parse_args()
    torch.set_num_threads(1)
    for ds in ("wiki","hotpot"):
        root=args.work/ds
        ready=root/'ready.json'
        if ready.exists():
            manifest=run.data.read(ready)
            if manifest.get("protocol")!="P3" or manifest.get("dataset")!=ds or manifest["source"]!={k:run.data.sha(Path(__file__).with_name(k)) for k in run.SOURCE}:
                raise RuntimeError("Use a fresh workspace for a different training revision")
        else:
            run.prepare(root,ds)
    decision=run.gate(args.work)
    print(json.dumps(decision,indent=2),flush=True)
    if not args.train:
        return
    if not decision["passed"]:
        raise RuntimeError("CPU preflight failed")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    for ds in ("wiki","hotpot"):
        if args.dataset not in ("both",ds):
            continue
        root=args.work/ds
        while run.pending(root):
            run.prev.record(root,run.run_slice(root,args.device,36000))
        run.pack(root)
        while reader.remaining(root):
            run.prev.record(root,run.run_slice(root,args.device,36000,True))
        folder=args.work/'exports'
        folder.mkdir(exist_ok=True)
        path=run.export(root,folder)
        print(path,run.data.sha(path),flush=True)

if __name__=="__main__":
    main()
