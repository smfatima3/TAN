# Reproduce the conditional retrieval study

## Offline check

From the repository root, run the following with Python 3.11 or 3.12. The standard-library checker takes no arguments. It reads the aggregate JSON and CSV files bundled here and requires neither model weights nor access to a service.

```sh
python retrieval/check_conditional_reports.py
```

This checks internal consistency. To recompute bootstrap intervals and verify individual decisions, run the training and analysis steps below. Because these use new fits, small numerical differences can arise across environments. The full inputs and individual outputs stay out of the public repository.

## Environment

Use a clean environment. Training downloads the pinned dataset and model files from their original hosts under the respective terms. Use a CUDA-enabled PyTorch build compatible with your hardware for the full experiment. Set aside space for training data, tokenizer caches and at least 20 fine-tuned BGE checkpoints. The scripts use the ignored `runs/` directory in these examples. Use a new working directory if you change data, training code or model settings.

```sh
python -m pip install -r retrieval/requirements-h10.txt pytest
python -m pytest -q retrieval -p no:cacheprovider
python retrieval/test_p3_train.py
```

The last command uses synthetic inputs on CPU to exercise training, resumption and inference. Use standard Python with assertions enabled. The research CLI does not need a hosted app. The optional `app.py` launcher is retained to preserve the original training source manifest. It requires additional UI dependencies only if deployed separately.

## Fresh study

First run the CPU screen. It prepares both datasets, fits the teachers and prints the pilot outcomes. It makes no accelerator request. See [pilot code](../../../retrieval/p3_pilot.py) for the predeclared checks.

```sh
python retrieval/p3_cli.py --work runs/fresh
```

Inspect the split and pilot reports in `runs/fresh/wiki` and `runs/fresh/hotpot`. The full command reuses these inputs. Both screens must pass. Each dataset has five matched control and revision pairs and five frozen-encoder Source fits. Training also runs the frozen answer reader.

```sh
python retrieval/p3_cli.py --work runs/fresh --train --device cuda
```

The optional flag `--dataset wiki` or `--dataset hotpot` restricts the training stage. Keep both CPU screens together. The source hashes in the run manifest include exact line endings. Do not edit the training files during a run.

### Audit and evaluation

The verifier streams the exported weights and checks sample indices, training records, predictions and reader alignment. These commands use only local files and NumPy. Pass an independent digest via `--sha256` when checking a transferred archive.

```sh
python retrieval/p3_verify.py runs/fresh/exports/TAN-p3-wiki.zip --dataset wiki --require-reader --output runs/audit/wiki.json
python retrieval/p3_verify.py runs/fresh/exports/TAN-p3-hotpot.zip --dataset hotpot --require-reader --output runs/audit/hotpot.json
python retrieval/p3_eval.py --results runs/fresh --out runs/reports
python retrieval/p3_partner.py --results runs/fresh --out runs/reports
python retrieval/p3_crosscheck.py --results runs/fresh --out runs/reports
python retrieval/p3_decoding.py --results runs/fresh --out runs/reports
```

Read `runs/reports/{wiki,hotpot}/tables.md`. Each directory also contains the paired analysis, the diagnostic counts and a CSV of means by seed. In the machine-readable results, `control_joint` and `revised_joint` denote the conditional decoders. The best unordered pair is labeled `revised_set`. The label `phase1` denotes the hybrid refitted in the fresh study. Its training pools and truncation differ from the historical Phase 1 study.

## Historical controls and pilot studies

The [development table](development.md) uses earlier cohorts. Run the following commands once with `wiki` and again replacing every `wiki` with `hotpot`. The first command refits the Source, Weighted and unrestricted rules. The second refits the Global and Question controls. The third compares both runs on the same questions. The fourth trains the Phase 2 conditional model.

```sh
python retrieval/h10_run.py --dataset wiki --work runs/history/source --device cuda
python retrieval/h11_run.py --dataset wiki --work runs/history/controls --device cuda
python retrieval/analyze_h11.py --old runs/history/source/wiki --new runs/history/controls/wiki --out runs/history/wiki-controls.json
python retrieval/p2_cli.py --dataset wiki --work runs/history/conditional --device cuda
```

Then reconstruct Phase 1 on CPU. The reconstruction reads your own Source and Phase 2 output directories, validates the candidate pools and computes the historical Complete@2 comparisons. The historical evaluator also contains a checksum-locked mode for the original score files. The refit command below works directly with freshly fitted scores.

```sh
python retrieval/p1_download.py runs/history/raw
python retrieval/refit_selection.py --dataset wiki --work runs/history
python retrieval/refit_selection.py --dataset hotpot --work runs/history
```

The two summaries appear under `runs/history/hybrid/{wiki,hotpot}/complete2.json`. Temporary question records, predictions, token IDs and checkpoint exports should remain outside version control.
