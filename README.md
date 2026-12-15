# TAN · Topological Attention Networks

**Research in progress** · Does a learned token neighborhood improve text classification beyond dense attention, a token-wise gate or a local window?

This is a corrected research implementation of the gated neighborhood idea from [TAN: Topological Attention Networks for Hierarchical Document Understanding](https://openreview.net/forum?id=P9EHHOI1Br). The original experiments are archived in [legacy](legacy/). The historical GoEmotions evaluation reused training examples for validation. **Do not use the submitted GoEmotions score or significance claims as held-out results.** No replacement TAN test score has been established here.

The [reference model](tan/model.py) uses full self-attention and exact nearest neighbors. Both take quadratic work in sequence length. It implements neither persistent homology nor sparse LSH routing. The [research plan](docs/research.md) separates those hypotheses from the current implementation.

## Run the experiment notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/smfatima3/TAN/blob/main/notebooks/TAN_experiments.ipynb)

Start with **Runtime → Run all** in the [notebook](notebooks/TAN_experiments.ipynb). The default `smoke` mode checks the pipeline on small validation subsets. Use `pilot` to inspect learning curves and `full` for the five-seed study. Keep `EVALUATE_TEST` off until the choices are fixed. The two-task full plan has 40 main fits or 180 fits with extended controls. Select one task at a time and enable Drive to reuse completed fits across sessions.

The notebook covers data checks, constant and linear controls, gated ablations, few-shot subsets, paired comparisons, attention diagnostics, timings, synthetic H₀ and a separate QASPER lexical retrieval check. It exports aggregate results. Smoke scores are for debugging only.

With `RELEASES_2026="auto"`, full mode also requests six [pinned classifiers from June through November 2026](results/2026-checkpoints.json) across the two tasks. These are checkpoint dates. The models have different pretraining and potentially unknown test exposure. Report them separately. Three additional frozen encoders require explicit opt-in to third-party code and a fresh runtime without Drive. Inspect the pinned code first. The export lists failed comparisons.

## Run locally

Use Python 3.11–3.13 in a fresh virtual environment. Install a build of PyTorch suitable for your system. The checks below work on CPU without downloading datasets or model weights.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tan.benchmark --device cpu --lengths 64 128 256
```

### Verify data and run a pilot

The data commands download version-pinned Parquet files to `.cache/`, verify SHA-256 and split counts, then report overlap. GoEmotions uses comment IDs. LEDGAR has no provision ID here, so only exact text overlap can be checked. Repeated text across distinct GoEmotions IDs is reported separately.

```sh
python -m tan.data goemotions
python -m tan.data ledgar
python -m tan.train goemotions --variant knn --train-limit 2048 --dim 32 --layers 1 --max-length 48 --epochs 2 --batch-size 32 --out runs/pilot
```

A pilot checks the pipeline. Inspect `constant_prediction`, mean predicted label count and exact match alongside F1. A constant predictor can score above zero. In this small configuration both kNN and self predicted every label in a two-seed check. For a separate experiment, use `--balance` on all GoEmotions variants. It weights positive terms by (negative count + 1) / (positive count + 1) from the training subset alone. Choose a new output directory for every run.

### Train matched controls

| Variant | Auxiliary value entering the gate | Purpose |
|---|---|---|
| `dense` | No gate or auxiliary branch | Standard full-attention encoder |
| `self` | The token’s own projection | Control for gating and extra parameters |
| `local` | Mean of up to k nearest valid positions | Control for positional locality |
| `knn` | Mean of up to k nearest projected tokens | Test learned neighborhood selection |

`self`, `local` and `knn` have equal parameter counts. Use the same training budget, data, seeds and selection protocol. For example, run these commands from the repository root.

```sh
python -m tan.train goemotions --variant self --seed 42 --out runs/self42
python -m tan.train goemotions --variant knn  --seed 42 --out runs/knn42
python -m tan.train goemotions --variant self --seed 73 --out runs/self73
python -m tan.train goemotions --variant knn  --seed 73 --out runs/knn73
python -m tan.compare runs/self42 runs/knn42 runs/self73 runs/knn73
python -m tan.train ledgar --variant knn --max-length 512 --out runs/ledgar42
```

These examples use validation only. For a final, prespecified training run, add `--test` to restore the best checkpoint and score test once. Use `tan.compare --split test` on the corresponding run directories. This reports paired differences and sample standard deviations, checks matching protocols and recomputes macro F1 from prediction files. Two seeds illustrate usage. Use a larger prespecified seed set for research conclusions.

### Data and scoring

| Dataset | Train / validation / test | Objective and decision |
|---|---|---|
| [GoEmotions, simplified](https://huggingface.co/datasets/google-research-datasets/go_emotions) | 43,410 / 5,426 / 5,427 | BCE with logits, 27 emotions plus neutral. Select one sigmoid threshold on validation. |
| [LexGLUE LEDGAR](https://huggingface.co/datasets/coastalcph/lex_glue) | 60,000 / 10,000 / 10,000 | Cross-entropy, argmax over 100 classes. |

The neural models train from scratch with AdamW, a case-folded word and punctuation vocabulary fitted on train only, right truncation, dynamic batch padding and masked mean pooling. Select the epoch with highest validation macro F1, retaining the first tie. All classes count in macro F1, with zero for undefined terms. The 28-label task differs from the historical 27-emotion evaluation.

Each run writes `best.pt` (weights, architecture, vocabulary, epoch and threshold), `metrics.json` (versions, source hashes, settings, split manifest and history) and `validation.npz` (truth and scores in split order). Test data produce a separate `test.npz` only with `--test`. Respect upstream data terms and keep model artifacts and row-level outputs out of Git.

### Independent text baselines

```sh
python -m tan.linear goemotions --test
python -m tan.linear ledgar --test
```

| Full-split TF-IDF + linear SVM | Test macro F1 | Test micro F1 | Details |
|---|---:|---:|---|
| GoEmotions, 28 labels | 0.4415 | 0.5271 | [Run metadata](results/svm-goemotions.json) |
| LEDGAR, 100 classes | 0.8267 | 0.8801 | [Run metadata](results/svm-ledgar.json) |

One run per dataset with scikit-learn 1.7.0. The baseline uses full-text word unigrams and bigrams with a one-vs-rest linear SVM. The GoEmotions threshold is a validation-selected decision margin. These scores are independent checks. They cannot be directly compared with the submitted TAN runs, which used a different label policy or subsets.

## Contribute

See the [method, benchmark protocol and open experiments](docs/research.md). Useful contributions include a paired result with configurations, a failing regression test, or a measured routing implementation. Please omit raw text, user IDs and checkpoints from issues and pull requests.

The original official repository retains its [CC0 dedication](LICENSE). The imported scripts and the adapted [model](tan/model.py) retain the [MIT notice](legacy/submission/LICENSE). Upstream datasets have their own terms.
