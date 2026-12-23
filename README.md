# TAN · Topological Attention Networks

**Do learned neighbors improve retrieval beyond a matched gate?** This repository contains experiments on paragraph evidence retrieval and text classification. The [retrieval results](results/retrieval/README.md) include five-seed comparisons, aggregate scores, timing trials and reproducibility checks.

## Complete evidence retrieval

The [QASPER and MuSiQue study](results/retrieval/comparisons/README.md) measures whether the first three or four paragraphs contain a full evidence set. It compares hybrid TAN with [matched controls](results/retrieval/hybrid/README.md) and independent implementations of CAGE, a BEAR retrieval proxy, ParaSet and SetCE.

On MuSiQue development questions, relevance transfer improved complete retrieval from 41.55 to 43.20 points. Equal transfer scored 43.06. The small difference leaves the benefit of learning the transfer weights open. On QASPER, equal transfer reached 21.01 and the learned hybrid reached 19.63. Each estimate averages five seeds.

## Start here

Choose the notebook for the experiment you want to run. The default smoke profiles use small samples to check the pipeline. Use a GPU runtime for full retrieval experiments.

| Study | Notebook | Full development workload |
|---|---|---|
| [Evidence sets](notebooks/TAN_evidence_sets.ipynb) | [Open in Colab](https://colab.research.google.com/github/smfatima3/TAN/blob/main/notebooks/TAN_evidence_sets.ipynb) | CPU results and verification by default. Optional GPU runs cover seven TAN variants, matched seeds, external controls and set selection. |
| [Paragraph retrieval](notebooks/TAN_retrieval.ipynb) | [Open in Colab](https://colab.research.google.com/github/smfatima3/TAN/blob/main/notebooks/TAN_retrieval.ipynb) | 72 fits with MiniLM, heading and body controls. Set `RECENT = "all"` to include Ettin. |
| [Adaptive routing and efficiency](notebooks/TAN_routing.ipynb) | [Open in Colab](https://colab.research.google.com/github/smfatima3/TAN/blob/main/notebooks/TAN_routing.ipynb) | 30 additional seeded runs with UltraBERT and an independent HQDR implementation. No previous training is required. |
| [GoEmotions and LEDGAR](notebooks/TAN_experiments.ipynb) | [Open in Colab](https://colab.research.google.com/github/smfatima3/TAN/blob/main/notebooks/TAN_experiments.ipynb) | 40 main classification fits, or 180 with extended controls. |

The evidence notebook pins the study revision and includes [local commands](retrieval/evidence/README.md). The paragraph and routing notebooks fetch [one shared revision](https://github.com/smfatima3/TAN/tree/48880d39d8c6404aaabfe478e9fc143891346499/retrieval). For a local run, see [installation and commands](retrieval/README.md). For an offline check of the retrieval studies, use Python 3.11 or newer from the repository root.

```sh
python tools/verify_results.py
python tools/verify_evidence.py
```

## Paragraph retrieval findings

| Model | QASPER validation F1@3 | SQuAD development MRR |
|---|---:|---:|
| Raw UltraBERT cosine | 28.61 | 88.96 |
| UltraBERT + Self | 30.83 | 90.56 |
| UltraBERT + fixed TAN | 30.87 | 90.31 |
| UltraBERT + adaptive TAN | 30.81 | 90.15 |

The rankers use frozen encoder similarity scores and lexical features. Fixed TAN gained 2.25 F1 points over raw cosine on QASPER. Its difference from Self was +0.04 points with a paired 95% document interval of [−0.31, +0.38]. The adaptive rule retained about 1.60 neighbors instead of three and gave no clear end-to-end speed gain. The [full tables](results/retrieval/README.md) separate the earlier lexical test evaluation, MiniLM development study and UltraBERT extension.

These tasks rank paragraphs in a supplied document. QASPER scores the union of aligned evidence. The SQuAD adaptation ranks the source paragraph within a known article. Both scores above are on a 0–100 scale. The [data manifests and code](retrieval/) specify revisions and file hashes. Raw text, per-question predictions and model weights stay outside Git.

## Text classification and historical results

This is a corrected research implementation of the gated neighborhood idea from [TAN: Topological Attention Networks for Hierarchical Document Understanding](https://openreview.net/forum?id=P9EHHOI1Br). The original experiments are archived in [legacy](legacy/). The historical GoEmotions evaluation reused training examples for validation. **Do not use the submitted GoEmotions score or significance claims as held-out results.** No replacement TAN test score has been established here.

The [reference model](tan/model.py) uses full self-attention and exact nearest neighbors. Both take quadratic work in sequence length. It implements neither persistent homology nor sparse LSH routing. The [research plan](docs/research.md) separates those hypotheses from the current implementation.

### Classification notebook

Start with **Runtime → Run all** in the [notebook](notebooks/TAN_experiments.ipynb). The default `smoke` mode checks the pipeline on small validation subsets. Use `pilot` to inspect learning curves and `full` for the five-seed study. Keep `EVALUATE_TEST` off until the choices are fixed. The two-task full plan has 40 main fits or 180 fits with extended controls. Select one task at a time and enable Drive to reuse completed fits across sessions.

The notebook covers data checks, constant and linear controls, gated ablations, few-shot subsets, paired comparisons, attention diagnostics, timings, synthetic H₀ and a separate QASPER lexical retrieval check. It exports aggregate results. Smoke scores are for debugging only.

With `RELEASES_2026="auto"`, full mode also requests six [pinned classifiers from June through November 2026](results/2026-checkpoints.json) across the two tasks. These are checkpoint dates. The models have different pretraining and potentially unknown test exposure. Report them separately. Three additional frozen encoders require explicit opt-in to third-party code and a fresh runtime without Drive. Inspect the pinned code first. The export lists failed comparisons.

### Run the classifier locally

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

The [recorded pilots](results/pilots/README.md) check the pipeline. Inspect `constant_prediction`, mean predicted label count and exact match alongside F1. A constant predictor can score above zero. In this small configuration both kNN and self predicted every label in a two-seed check. For a separate experiment, use `--balance` on all GoEmotions variants. It weights positive terms by (negative count + 1) / (positive count + 1) from the training subset alone. Choose a new output directory for every run.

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

See the [retrieval protocol](retrieval/README.md) and [classification methods and open experiments](docs/research.md). Useful contributions include a paired result with configurations, a failing regression test, or a measured routing implementation. Please omit raw text, user IDs and checkpoints from issues and pull requests.

The original official repository retains its [CC0 dedication](LICENSE). The imported scripts and the adapted [model](tan/model.py) retain the [MIT notice](legacy/submission/LICENSE). Upstream datasets have their own terms.
