"""Private, manually metered ZeroGPU runner. Install as app.py beside the experiment code."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
from pathlib import Path
import traceback

import spaces
import gradio as gr
import torch
import h6_run as run

ROOT = Path("/tmp/tan-h6")
OUT = ROOT/"exports"
OUT.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(1)
run.configure()


def error():
    traceback.print_exc()
    return traceback.format_exc().splitlines()[-1][:450]


def prepare():
    try:
        run.prepare(ROOT)
        return "Ready. " + " ".join(
            f"{ds} {run.data.read(ROOT/ds/'ready.json')['validation']['questions']} questions."
            for ds in run.ARMS)
    except Exception:
        return error()


@spaces.GPU(duration=115)
def allocate():
    return run.run_slice(ROOT, "cuda", 90)


def progress():
    if not run.prev.ready(ROOT):
        return "CPU preparation required."
    path = ROOT/"calls.json"
    calls = run.data.read(path) if path.exists() else []
    pending = run.pending(ROOT)
    remaining = str(pending[0]) if pending else "complete"
    return (f"{40-len(pending)}/40 fits. {run.prev.remaining_blocks(ROOT)} blocks left. "
            f"{len(calls)} calls, {sum(c['seconds'] for c in calls):.1f} measured seconds. Next {remaining}")


def step():
    try:
        if not run.prev.ready(ROOT) or not run.pending(ROOT):
            return progress()
        counter = ROOT/"requests.json"
        count = run.data.read(counter) if counter.exists() else 0
        if count >= 9:
            return "Request cap reached. " + progress()
        run.br.write_json(counter, count+1)
        run.prev.record(ROOT, allocate())
        return progress()
    except Exception:
        return error()+" "+progress()


def export():
    try:
        f = run.export(ROOT, OUT)
        return f"{f.name} SHA256 {run.data.sha(f)}", str(f)
    except Exception:
        return error(), None


with gr.Blocks(title="TAN H6 study") as demo:
    gr.Markdown("## TAN H6 · MuSiQue, QASPER and HotpotQA\n"
                "Check your remaining included quota before each GPU call. One request reserves 115 seconds. "
                "Each fit is saved separately. Download the archive before restarting.")
    prep = gr.Button("Prepare H6 inputs on CPU")
    inputs = gr.Textbox(label="H6 preparation report", lines=2)
    with gr.Row():
        go = gr.Button("Run one H6 GPU allocation", variant="primary")
        check = gr.Button("Check H6 progress")
    status = gr.Textbox(label="H6 status", lines=3)
    save = gr.Button("Export H6 archive")
    message = gr.Textbox(label="H6 archive digest")
    file = gr.File(label="H6 results")
    for btn, fn, outputs in [(prep, prepare, inputs), (check, progress, status),
                             (go, step, status), (save, export, [message, file])]:
        btn.click(fn, [], outputs, concurrency_id="h6", concurrency_limit=1)
demo.queue().launch(allowed_paths=[str(OUT)], show_error=True)
