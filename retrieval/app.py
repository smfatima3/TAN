"""Private P3 study runner. Each click reserves at most one GPU allocation."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "180"
from pathlib import Path
import traceback
import subprocess
import sys
import spaces
import gradio as gr
import torch
import p3_run as run

ROOT = Path("/tmp/tan-p3")
OUT = ROOT/"exports"
OUT.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(1)
run.configure()


def error():
    traceback.print_exc()
    return traceback.format_exc().splitlines()[-1][:400]


def prepare_cpu(ds):
    # Keep the optimizer and its CUDA capability checks outside the parent
    # that Spaces forks for its GPU worker. All fitting code stays unchanged.
    if ds not in ("wiki", "hotpot"):
        raise ValueError("Unknown benchmark")
    script = ("import sys, torch, p3_run; from pathlib import Path; "
              "torch.set_num_threads(1); "
              "p3_run.prepare(Path(sys.argv[1]), sys.argv[2])")
    subprocess.run([sys.executable, "-u", "-c", script, str(ROOT/ds), ds],
                   cwd=Path(__file__).resolve().parent, check=True,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})


def status(ds):
    r = ROOT/ds
    if not (r/"ready.json").exists() or run.data.read(r/"ready.json").get("protocol") != "P3":
        return ds+" requires CPU preparation."
    run.configure()
    calls = run.data.read(r/"calls.json") if (r/"calls.json").exists() else []
    remaining = run.enc.remaining(r)
    fits = 15-len(run.pending(r))
    qa = "unpacked"
    for path in (r/"checkpoints").glob("*.progress.json"):
        qa = path.stem + " " + str(run.data.read(path))
    warmed=len(list((r/"checkpoints").glob("*.warm.json")))
    qa = f"{warmed} warmed, "+qa
    if (r/"packed.json").exists():
        import h10_reader as reader
        qa = str(reader.remaining(r))+" reader blocks left"
    info = run.data.read(r/"ready.json")
    return (f"{ds} train {info['train']} held {info['questions']}. {remaining} encoder blocks left. "
            f"{fits}/15 fits. {qa}. {len(calls)} GPU calls, "
            f"{sum(x['seconds'] for x in calls):.2f} measured seconds.")


@spaces.GPU(duration=180)
def extended(ds, qa):
    return run.run_slice(ROOT/ds, "cuda", 154, qa)


@spaces.GPU(duration=112)
def large(ds, qa):
    return run.run_slice(ROOT/ds, "cuda", 92, qa)


@spaces.GPU(duration=58)
def medium(ds, qa):
    return run.run_slice(ROOT/ds, "cuda", 43, qa)


def assess():
    try:
        import json
        from zipfile import ZipFile
        report=run.gate(ROOT)
        path=OUT/'TAN-p3-gate.zip'
        with ZipFile(path,'w') as z:
            z.writestr('gate.json',json.dumps(report))
            for k in report['reports']:
                for n in ('ready.json','encoding.json','split.json','pilot.json'):
                    z.write(ROOT/k/n,k+'/'+n)
        result=dict(passed=report['passed'])
        for k,r in report['reports'].items():
            result[k]=dict(teacher=r['teacher'],means=r['means'],overlap=run.data.read(ROOT/k/'split.json')['overlap'])
        return json.dumps(result)+' SHA256 '+run.data.sha(path),str(path)
    except Exception:
        return error(),None

def action(ds, task):
    def go():
        r = ROOT/ds
        try:
            if task == "prepare":
                prepare_cpu(ds)
            elif task == "pack":
                run.pack(r)
            elif task in ("large", "medium", "extended") and (r/"ready.json").is_file():
                if not run.gate(ROOT)['passed']:
                    return 'CPU pilots did not pass'
                qa = not run.pending(r)
                if qa:
                    import h10_reader as reader
                    if not (r/"packed.json").exists() or not reader.remaining(r):
                        return status(ds)
                fn = {"extended":extended, "large":large, "medium":medium}[task]
                run.prev.record(r, fn(ds, qa))
            return status(ds)
        except Exception:
            return error()
    return go


def save(ds,compact=False):
    def go():
        try:
            path = run.export(ROOT/ds, OUT, compact=compact)
            return f"{path.name} SHA256 {run.data.sha(path)}", str(path)
        except Exception:
            return error(), None
    return go


with gr.Blocks(title="TAN P3") as demo:
    gr.Markdown("## P3 · Fresh paired TAN evaluation\n"
                "Prepare, check both pilots, train 10 matched and 5 Source fits, pack the reader, run the remaining reader blocks, then export. "
                "Check included GPU quota before each GPU action.")
    pilot = gr.Button("CPU pilot report")
    result = gr.Textbox(label="pilot summary",lines=3)
    artifact = gr.File(label="pilot audit")
    pilot.click(assess,[],[result,artifact],concurrency_id="p3",concurrency_limit=1)
    for ds in ("wiki", "hotpot"):
        with gr.Row():
            prep = gr.Button(ds+" CPU prepare")
            check = gr.Button(ds+" status")
            pack = gr.Button(ds+" CPU pack")
        with gr.Row():
            c = gr.Button(ds+" GPU 180s", variant="primary")
            a = gr.Button(ds+" GPU 112s")
            b = gr.Button(ds+" GPU 58s")
            export = gr.Button(ds+" CPU export")
            small = gr.Button(ds+" compact")
        info = gr.Textbox(label=ds+" progress", lines=3)
        message = gr.Textbox(label=ds+" digest")
        file = gr.File(label=ds+" results")
        for btn, task in [(prep,"prepare"), (check,"status"), (pack,"pack"), (c,"extended"), (a,"large"), (b,"medium")]:
            btn.click(action(ds, task), [], info, concurrency_id="p3", concurrency_limit=1)
        small.click(save(ds, True), [], [message, file], concurrency_id="p3", concurrency_limit=1)
        export.click(save(ds), [], [message, file], concurrency_id="p3", concurrency_limit=1)
demo.queue().launch(allowed_paths=[str(OUT)], show_error=True)
