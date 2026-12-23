"""Private two-dataset study. One explicit click per allocation, with a hard job cap."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
import traceback

import spaces
import gradio as gr
import torch

import h5_run as run
from h5_data import read, DATASETS
from h3_run import write_json


ROOT = Path("/tmp/tan-h5")
OUT = ROOT/"exports"
OUT.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(1)
LIMIT = 5
RESERVATION = 115


def failure():
    traceback.print_exc()
    return traceback.format_exc().splitlines()[-1][:350]


def prepare():
    try:
        run.prepare(ROOT)
        return "CPU ready. " + " ".join(
            f"{ds} {read(ROOT/ds/'ready.json')['validation']['questions']} queries."
            for ds in DATASETS)
    except Exception:
        return failure()


@spaces.GPU(duration=RESERVATION)
def allocate():
    return run.run_slice(ROOT, "cuda", 93)


def progress():
    if not run.ready(ROOT):
        return "Prepare inputs on CPU first."
    path = ROOT/"calls.json"
    calls = read(path) if path.exists() else []
    n = len(run.JOBS)-len(run.pending(ROOT))
    return (f"{n}/{len(run.JOBS)} fits. {run.remaining_blocks(ROOT)} encoder blocks pending. "
            f"{len(calls)} completed calls. {sum(c['seconds'] for c in calls):.1f} measured GPU seconds.")


def step():
    try:
        if not run.ready(ROOT) or not run.pending(ROOT):
            return progress()
        counter = ROOT/"requests.json"
        count = read(counter) if counter.exists() else 0
        if count >= LIMIT:
            return "Allocation limit reached. " + progress()
        write_json(counter, count+1)
        run.record(ROOT, allocate())
        return progress()
    except Exception:
        return failure()


def export():
    try:
        if run.pending(ROOT):
            return progress(), None, None
        files = []
        for ds in DATASETS:
            path = OUT/f"TAN-h5-{ds}.zip"
            if not path.is_file():
                run.export(ROOT, ds, OUT)
            files.append(str(path))
        return "Both exports are ready.", *files
    except Exception:
        return failure(), None, None


with gr.Blocks(title="TAN transfer study") as demo:
    gr.Markdown("## TAN evidence transfer · QASPER and MuSiQue\n"
                "CPU preparation is separate. Each GPU request is limited to 115 seconds. "
                "Five requests at most per session. No test data or inference API calls.")
    prepare_btn = gr.Button("Prepare H5 inputs on CPU")
    ready = gr.Textbox(label="H5 preparation report", lines=2)
    with gr.Row():
        next_btn = gr.Button("Run one H5 GPU allocation", variant="primary")
        status_btn = gr.Button("Check H5 progress")
    status = gr.Textbox(label="H5 training report", lines=2)
    save_btn = gr.Button("Export H5 archives")
    report = gr.Textbox(label="H5 export report", lines=1)
    with gr.Row():
        q = gr.File(label="QASPER predictions and models")
        m = gr.File(label="MuSiQue predictions and models")
    for btn, fn, outputs in [(prepare_btn, prepare, ready), (status_btn, progress, status),
                             (next_btn, step, status), (save_btn, export, [report, q, m])]:
        btn.click(fn, [], outputs, concurrency_id="h5", concurrency_limit=1)
demo.queue().launch(allowed_paths=[str(OUT)], show_error=True)
