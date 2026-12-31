"""Single-machine reproduction. Run with --work FRESH_PATH --dataset wiki or hotpot."""
import argparse
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
from pathlib import Path
import torch
import h10_reader as reader
import p2_run as run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--dataset",choices=("wiki","hotpot"),required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=p.parse_args()
    torch.set_num_threads(1)
    root=args.work/args.dataset
    run.prepare(root,args.dataset)
    while run.pending(root):
        run.prev.record(root,run.run_slice(root,args.device,36000))
    run.pack(root)
    while reader.remaining(root):
        run.prev.record(root,run.run_slice(root,args.device,36000,True))
    folder=args.work/'exports'
    folder.mkdir(exist_ok=True)
    path=run.export(root,folder)
    print(path,run.data.sha(path))

if __name__=="__main__":
    main()
