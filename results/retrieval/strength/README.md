# Can sources share an order and still improve retrieval?

[Plan fixed before scoring](protocol.md) · [Model](../../../retrieval/h10_model.py) · [Run](../../../retrieval/h10_run.py) · [Confidence intervals](../../../retrieval/analyze_h10.py) · [Reader](../../../retrieval/h10_reader.py)

We trained a shared-order variant, **Temperature**, to find out whether a source needs to reverse the order of two destinations to help retrieve a complete evidence set. Weighted shares logits across sources. Temperature divides those logits by one positive scalar per source before the auxiliary loss and transfer. The new head starts at one, adds 14 parameters and preserves order. TAN-1 uses unrestricted per-edge scores.

## Design

The primary outcomes are complete retrieval of both annotated supports at two slots and answer-token F1 from the same top two passages. One frozen [DistilBERT reader](https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad) extracts spans of up to 30 tokens from a 384-token window. Each row averages five matched training seeds except trees and the gold-evidence diagnostic. We evaluated 32 conditions per dataset and reused identical inputs within each question. Gold passages are in content-hash order, so this condition is not an upper bound.

- **2WikiMultiHopQA** uses 10,000 fitting and 2,500 development questions from the [author release](https://huggingface.co/datasets/xanhho/2WikiMultihopQA) of [Ho et al. (2020)](https://aclanthology.org/2020.coling-main.580/). No selected candidate body, normalized question or ID appears across the two splits. Filtering removes 63,758 otherwise eligible training questions before the cap. Comparison questions make up 88.64% of fitting and 28.52% of evaluation. This distribution shift limits generalization. Repeated text can still occur within evaluation and in encoder pretraining.
- **HotpotQA** reuses the 20,000 fitting and 10,000 holdout questions from the [earlier study](../holdout/README.md). These questions motivated Temperature. The 20 repeated fits use the same seeds and cannot be counted as an independent replication. We [checked the refits](hotpot/refits.json).

## Retrieval and answer scores

Scores are percentages. C is complete retrieval, R is passage recall and MRR uses the first supporting passage. EM and F1 use normalized single-reference answers including yes/no items. The last column excludes yes/no. These restricted pools and extractive metrics are separate from official QA leaderboards.

| Dataset | Rule | C@2 | C@4 | R@2 | MRR | EM | F1 | F1 excluding yes/no |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | MiniLM TAN-1 | 80.90 | 93.54 | 90.42 | 99.60 | 9.19 | 21.28 | 22.95 |
| 2Wiki | MiniLM Weighted | 79.30 | 92.64 | 89.62 | 99.46 | 9.10 | 21.13 | 22.79 |
| 2Wiki | MiniLM Temperature | 82.34 | 94.42 | 91.14 | 99.55 | 9.42 | 21.62 | 23.32 |
| 2Wiki | BGE TAN-1 | 84.30 | 95.66 | 92.12 | 99.65 | 9.26 | 21.55 | 23.24 |
| 2Wiki | BGE Weighted | 83.21 | 94.49 | 91.55 | 99.46 | 9.38 | 21.69 | 23.40 |
| 2Wiki | BGE Temperature | 85.42 | 96.06 | 92.68 | 99.61 | 9.26 | 21.68 | 23.38 |
| 2Wiki | Trees | 95.96 | 99.52 | 97.98 | 99.96 | 10.52 | 23.03 | 24.84 |
| 2Wiki | Gold passages | — | — | — | — | 12.52 | 25.84 | 27.86 |
| HotpotQA | MiniLM TAN-1 | 83.54 | 95.49 | 91.27 | 98.44 | 35.92 | 50.72 | 53.88 |
| HotpotQA | MiniLM Weighted | 82.77 | 95.25 | 90.89 | 98.19 | 35.70 | 50.41 | 53.55 |
| HotpotQA | MiniLM Temperature | 86.07 | 96.26 | 92.62 | 98.49 | 36.48 | 51.47 | 54.68 |
| HotpotQA | BGE TAN-1 | 87.69 | 97.20 | 93.58 | 98.93 | 36.73 | 51.95 | 55.19 |
| HotpotQA | BGE Weighted | 86.85 | 97.13 | 93.16 | 98.72 | 36.51 | 51.62 | 54.84 |
| HotpotQA | BGE Temperature | 88.92 | 97.61 | 94.23 | 98.89 | 37.11 | 52.43 | 55.70 |
| HotpotQA | Trees | 86.95 | 97.40 | 93.15 | 98.52 | 37.08 | 52.35 | 55.62 |
| HotpotQA | Gold passages | — | — | — | — | 39.05 | 54.57 | 57.97 |

## Planned comparisons

Results below subtract each control from TAN-1 in percentage points before rounding. Each dataset and endpoint has its own family of four paired contrasts. We independently resample matched seeds and normalized questions in 10,000 draws and show Bonferroni 98.75% intervals. The criterion requires a positive lower endpoint with **both** encoders. Questions can share passages, and these intervals do not model all such dependence.

| Dataset | Encoder | Subtract | Complete@2 difference | Answer F1 difference |
| --- | --- | --- | ---: | ---: |
| 2Wiki | MiniLM | Weighted | +1.592 [0.800, 2.328] | +0.147 [-0.291, 0.604] |
| 2Wiki | MiniLM | Temperature | -1.440 [-2.512, -0.276] | -0.344 [-0.858, 0.121] |
| 2Wiki | BGE | Weighted | +1.096 [0.344, 1.864] | -0.143 [-0.635, 0.285] |
| 2Wiki | BGE | Temperature | -1.120 [-2.096, 0.064] | -0.127 [-0.547, 0.317] |
| HotpotQA | MiniLM | Weighted | +0.764 [0.300, 1.252] | +0.305 [0.043, 0.572] |
| HotpotQA | MiniLM | Temperature | -2.528 [-3.205, -1.902] | -0.756 [-1.126, -0.383] |
| HotpotQA | BGE | Weighted | +0.832 [0.482, 1.170] | +0.325 [0.035, 0.614] |
| HotpotQA | BGE | Temperature | -1.230 [-1.595, -0.884] | -0.481 [-0.793, -0.153] |

TAN-1 beats Weighted on complete pairs for both encoders on each dataset. On HotpotQA, the direction continues through answer F1, but **Temperature beats TAN-1** on both endpoints with both encoders. On 2Wiki, Temperature again has the highest neural coverage. Only MiniLM's contrast with TAN-1 survives adjustment. All four adjusted answer intervals on 2Wiki include zero.

The high coverage with Temperature does not by itself show that different sources must use different scales. On HotpotQA an exploratory substitution of a single geometric mean per question loses only 0.034 and 0.058 points. The corresponding losses are larger on 2Wiki. A single temperature learned during training remains an important alternative.

We also compared Temperature with the fitted lexical trees after scoring. With BGE, the difference in complete retrieval is +1.97 [1.21, 2.71] on [HotpotQA](hotpot/temperature_trees.json) and −10.54 [−12.15, −8.97] on [2Wiki](wiki/temperature_trees.json). The corresponding answer F1 differences are +0.08 [−0.44, 0.61] and −1.36 [−2.17, −0.56]. These are marginal paired 95% intervals conditional on one tree fit. The data do not support an overall superiority claim over lexical models.

## Additional checks

The first difference below is a secondary trained-model comparison, Temperature minus Weighted. The other two are post hoc checks in the same frozen Temperature models. We substitute the geometric mean temperature over the live sources of each question and subtract this result from the original. This preserves mean log scale, neighbor order and logits before scaling. Average entropy may change. Intervals are marginal 95% throughout this table.

| Dataset | Encoder | Temp. − Weighted at two | Original − shared at two | Original − shared at four |
| --- | --- | ---: | ---: | ---: |
| 2Wiki | MiniLM | +3.032 [2.272, 3.848] | +0.424 [0.200, 0.664] | +0.096 [-0.024, 0.232] |
| 2Wiki | BGE | +2.216 [1.432, 2.944] | +0.312 [0.152, 0.480] | +0.072 [-0.016, 0.192] |
| HotpotQA | MiniLM | +3.292 [2.754, 3.790] | +0.034 [-0.022, 0.088] | +0.008 [-0.022, 0.038] |
| HotpotQA | BGE | +2.062 [1.716, 2.390] | +0.058 [0.004, 0.114] | -0.012 [-0.050, 0.024] |

The [2Wiki question-type analysis](wiki/breakdown.json) and [lexical cue audit](wiki/cues.json) are exploratory. Titles match the question or another passage for 4,887 of 5,000 supports and 1,873 of 20,000 distractors. This cue selects exactly the correct pair on 1,462 questions. Lexical trees reach 95.96% Complete@2, far ahead of every neural model. The cue analysis describes how the supplied pools are constructed and does not establish why any individual tree prediction is correct.

## Reproduce the experiments

With Python 3.11, CUDA and the [training dependencies](../../../retrieval/requirements-h10.txt), run the following from the repository root. Use a fresh work directory. The first run downloads dataset and model files from their pinned sources. Replace DATASET with wiki or hotpot for each run.

~~~sh
python retrieval/h10_run.py --work work/h10 --dataset DATASET --device cuda
python -m zipfile -e work/h10/exports/TAN-h10-DATASET.zip work/extracted/DATASET
python retrieval/analyze_h10.py --input work/extracted/DATASET --out work/summary-DATASET.json
python retrieval/verify_h10.py --folder work/extracted/DATASET --out work/audit-DATASET.json --threads 2
python retrieval/common_tau.py --folder work/extracted/DATASET --out work/common-DATASET.json
python retrieval/temperature_trees.py --input work/extracted/DATASET --out work/trees-DATASET.json
~~~

Run these additional 2Wiki diagnostics after training.

~~~sh
python retrieval/wiki_types.py --dev work/h10/wiki/raw/dev.parquet --out work/extracted/wiki/types.npy
python retrieval/wiki_types.py --input work/extracted/wiki --out work/types.json
python retrieval/audit_2wiki_cues.py --dev work/h10/wiki/raw/dev.parquet --scores work/extracted/wiki/scores.npz --out work/cues.json
~~~

| Aggregate reports | Main results | CPU audit | Inputs and timing | Frozen intervention |
| --- | --- | --- | --- | --- |
| 2Wiki | [Results](wiki/summary.json) | [Audit](wiki/audit.json) | [Provenance](wiki/provenance.json) | [Source scale](wiki/common_tau.json) |
| HotpotQA | [Results](hotpot/summary.json) | [Audit](hotpot/audit.json) | [Provenance](hotpot/provenance.json) | [Source scale](hotpot/common_tau.json) |

The 60 retriever fits correspond to 375,000 holdout rankings. CPU inference from cached embeddings changed 3 full rankings. No Complete@2 or Complete@4 decision changed. Temperature preserved the pooled order in 18,703,020 checked neighbor pairs. We verified all 400,000 ordered reader cases, comprising 31,379 unique requests within questions. This audit replays saved outcomes and does not re-run the frozen reader. Timed GPU calls totalled 133.50 seconds on 2Wiki and 301.32 seconds on HotpotQA, excluding CPU preprocessing, queueing and export.

To check the public aggregate files alone, run `python retrieval/check_strength_reports.py` (standard library only). The script verifies reported means, paired differences, interval consistency, grouped counts and digest links. Per-question replay arrays and model checkpoints are kept separately.
