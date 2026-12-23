"""Assemble one flat run directory from shared sources and its pinned app snapshot."""
import argparse
import ast
from pathlib import Path

SRC=Path(__file__).resolve().parents[1]/"retrieval"


def constant(file,key):
    module=ast.parse((SRC/file).read_bytes())
    return next(ast.literal_eval(node.value) for node in module.body
                if isinstance(node,ast.Assign) and getattr(node.targets[0],"id","")==key)


def materialize(kind,dest):
    extra={"train":["analyze_h3.py","verify_h3.py","verify_v2.py","verify_bridge.py","verify_bridge_labels.py"],
           "external":["colab_external.py","analyze_h3.py","analyze_external.py"],
           "comparison":["analyze_h3.py","analyze_h4.py","run_comparisons.py",
                         "h4_repeats.py","analyze_repeats.py"]}
    files=set(constant("h3_run.py","FILES"))
    if kind in ("comparison","external"):
        files.update(["h3_candidates.py","h3_external.py","h3_recent.py","h3_ultra.py","models.json"])
    if kind=="comparison":
        files.update(constant("h4_run.py","SOURCES"))
    items={n:SRC/n for n in sorted(files.union(extra[kind]))}
    templates=SRC/"evidence"
    items["app.py"]=templates/(kind+"_app.py")
    env="comparison" if kind=="comparison" else "train"
    items["requirements.txt"]=templates/(env+"_requirements.txt")
    if kind=="train":
        items["colab_run.py"]=templates/"colab_run.py"
    dest.mkdir(exist_ok=True,parents=True)
    payload={name:src.read_bytes() for name,src in items.items()}
    # The original deployments included one or two trailing empty lines.
    # Restore their exact bytes for the archived source digests.
    payload["app.py"]+=b"\n"*{"train":0,"external":1,"comparison":2}[kind]
    for name,blob in payload.items():
        if (dest/name).exists() and (dest/name).read_bytes()!=blob:
            raise FileExistsError(f"Use a new directory, different file at {dest/name}")
    for name,blob in payload.items():
        if not (dest/name).exists():
            (dest/name).write_bytes(blob)
    print(f"{kind}  {len(items)} files in {dest}")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind",choices=["train","external","comparison"])
    cli.add_argument("dest",type=Path)
    args=cli.parse_args()
    materialize(args.kind,args.dest)
