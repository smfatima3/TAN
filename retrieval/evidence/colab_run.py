"""Single-dataset Colab entry point. The archived Space source is left intact."""
import hashlib
import json
from pathlib import Path
import sys

dataset = sys.argv[1]
if dataset not in ("qasper", "musique"):
    raise ValueError("Unknown training set")
source = Path("app.py").read_text(encoding="utf8")
body, boundary, _ = source.partition("\nwith gr.Blocks")
if not boundary:
    raise ValueError("Expected the H3 Gradio entry point")
body = "\n".join(line for line in body.splitlines()
                 if line.strip() not in ("import spaces", "import gradio as gr")
                 and not line.startswith("@spaces.GPU"))
body = body.replace("gr.__version__", "'colab'")
body = body.replace('Path("/tmp/tan-h3")', 'Path("colab-run").resolve()')
if "import spaces" in body or "gr." in body or "/tmp/tan-h3" in body:
    raise ValueError("Recheck Colab adapter against app.py")
if "--check" in sys.argv:
    compile(body, "app.py", "exec")
    raise SystemExit(0)
ns = {"__file__": str(Path("app.py").resolve()), "__name__": "tan_colab"}
exec(compile(body, "app.py", "exec"), ns)
last = None
for _ in range(512):
    message, output = ns["step"](dataset)
    print(message, flush=True)
    if output:
        path = Path(output).resolve()
        if not path.is_file() or path.name != f"TAN-h3-{dataset}.zip":
            raise RuntimeError("Missing training archive")
        info = dict(dataset=dataset, archive=str(path), cache=str(ns["CACHE"]),
                    adapted_app_sha256=hashlib.sha256(body.encode()).hexdigest(),
                    adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        Path(f"colab-{dataset}.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        break
    # The Space catches errors and returns them as text. Retry progress only.
    current, sep, _ = message.partition(" Resume to continue.")
    if not sep or current == last:
        raise RuntimeError(message)
    last = current
else:
    raise RuntimeError("Exceeded the number of expected progress checkpoints")
