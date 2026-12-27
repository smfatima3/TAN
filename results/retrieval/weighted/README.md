# Training with relevance-weighted shared scores

We fitted ten new models on Hugging Face ZeroGPU, one for each dataset and seed combination. The [pre-fit plan](protocol.md) and [training implementation](../../../retrieval/h8_run.py) were recorded in [635a236](https://github.com/smfatima3/TAN/commit/635a236b5c20ef9aadcc2643a955466d23842e25). We reuse the earlier five-seed TAN-1 and mean-pooling comparisons. The four related neural studies comprise 40, 40, 25 and 10 fits. The separately fitted lexical tree classifiers are outside this total.

On Complete@4, TAN-1 leads the weighted model by **0.21 percentage points on HotpotQA** (95% paired interval 0.03 to 0.40). On MuSiQue the difference is **−0.17 points** (−0.73 to 0.39). Weighting improves the shared model over simple averaging by 2.65 points on HotpotQA and 2.91 on MuSiQue.

## Main comparison

The metric is Complete@4 in percent of development questions whose first four passages contain every required passage. All methods rerank the supplied candidates. MuSiQue-Ans has 2,417 questions and HotpotQA distractor has 7,405. Each neural method averages final-epoch scores over seeds 42, 73, 101, 151 and 211. Trees use one model per dataset selected on training-only splits. All scores come from stored predictions.

| Method | MuSiQue | HotpotQA |
| --- | ---: | ---: |
| Pooled, simple mean | 45.87 | 92.06 |
| Weighted, relevance-weighted mean | 48.78 | 94.71 |
| TAN-1, unrestricted | 48.61 | 94.93 |
| Fixed lexical transfer | 46.19 | 93.86 |
| Supervised lexical trees | 49.90 | 96.65 |

Paired differences in percentage points with 95% intervals follow. The first row is primary. Each comparison uses 10,000 percentile bootstrap draws with common resampled seeds and question clusters. Intervals involving the tree condition on that fitted baseline.

| First minus second | MuSiQue | HotpotQA |
| --- | ---: | ---: |
| TAN-1 minus Weighted | -0.17 [-0.73, 0.39] | 0.21 [0.03, 0.40] |
| Weighted minus Pooled | 2.91 [1.90, 3.93] | 2.65 [2.26, 3.08] |
| Weighted minus Lexical | 2.59 [1.23, 3.91] | 0.86 [0.58, 1.14] |
| Weighted minus Trees | -1.12 [-3.31, 1.05] | -1.94 [-2.44, -1.46] |

TAN-1 scored above Weighted in one of five seed pairs on MuSiQue and all five on HotpotQA. For the two primary effects the 97.5% marginal sensitivity intervals are [-0.82, 0.48] and [0.005, 0.429], respectively. These comparisons do not correct for design choices made after examining development outcomes. A difference whose interval includes zero is inconclusive about superiority or equivalence.

The HotpotQA interval comes close to zero. A [retrospective check](sensitivity.json) with 100,000 resampling draws gave a 97.5% interval of [0.008, 0.429]. On the 916 pools without exact training-candidate matches, the difference was +0.15 points [−0.37, 0.81]. This subset still comes from the same development split.

## What changes during training?

Both sharing methods give a destination one bounded score aggregated from its live incoming edges. In the new rule the contribution of each source is proportional to its initial relevance. Only the weights used to compute this mean are detached. The actual transfer still differentiates through initial source mass. Both the edge objective and ranking use the pooled score. The model trains for six epochs from initialization with the same 29,505 trainable parameters and reader inputs as TAN-1.

In a separate exploratory crossover, we held each checkpoint fixed and switched its routing rule. Each column lists the training rule first and the inference rule second. Free allows source-specific preferences. Shared uses the relevance-weighted mean. Double-precision rescoring can differ slightly from the GPU table.

| Dataset | Free / free | Free / shared | Shared / free | Shared / shared |
| --- | ---: | ---: | ---: | ---: |
| MuSiQue | 48.60 | 48.75 | 48.43 | 48.78 |
| HotpotQA | 94.93 | 94.98 | 94.79 | 94.71 |

The training contrast under shared inference, loss on removing the constraint and interaction are in [the crossover report](crossover.json). When both models use the weighted rule at inference, unrestricted training yields −0.03 points [−0.55, 0.49] on MuSiQue and +0.27 [0.10, 0.45] on HotpotQA. This diagnostic adds no new fits.

## Verification and replay

Two GPU calls took 133.4 measured seconds excluding CPU preparation, queueing and export. We checked source digests and compared validation inputs, labels, candidate order and graphs against the previous experiment. All ten checkpoints were reloaded on CPU. Out of 49,110 question–model pairs, the CPU replay changed completeness for 0. We separately recomputed weighted logits and transfer probabilities and checked the gradient paths.

- [Full aggregate results](summary.json) give paired seed effects, secondary F1, recall and nDCG, HotpotQA cutoffs and question types, and MuSiQue support counts.
- [Audit](audit.json) and [provenance](provenance.json) record hashes, per-model discrepancies, versions and hardware.
- [Analysis](../../../retrieval/analyze_h8.py), [verification](../../../retrieval/verify_h8.py) and [crossover](../../../retrieval/weighted_crossover.py) describe inputs and commands. The supplied lexical tree code covers [HotpotQA](../../../retrieval/tree_control.py) and [MuSiQue](../../../retrieval/tree_musique.py).
- Run `python -m unittest discover -s retrieval -p "test_h8.py"` from the repository root. To retrain on CUDA, run `python retrieval/h8_run.py --work runs/h8` in a fresh directory with the retrieval dependencies installed.

The public repository contains source and aggregate records. Exact question-level replay uses the companion anonymous arrays including prior predictions. Checkpoint verification requires the original raw export. These files are stored separately. None of these development comparisons establish open-corpus retrieval or answer accuracy.

## Matching the cutoff to the number of supports

We reused the original five paired rankings with the same four-slot training objective. This post hoc breakdown uses annotations to select analysis groups only. The estimates below are TAN-1 minus Weighted on MuSiQue-Ans development questions in percentage points, with marginal 95% intervals across paired seeds and first-component clusters.

| Supports | Questions | At minimum cutoff | At four | Minimum effect minus four-slot effect |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1,252 | +0.91 [0.10, 1.82] | −0.08 | +0.99 [−0.03, 2.08] |
| 3 | 760 | +0.18 [−1.12, 1.41] | −0.37 | +0.55 [−1.00, 2.11] |
| 4 | 405 | −0.10 [−1.21, 1.11] | −0.10 | Same cutoff |

At two slots coverage was 45.27% versus 44.36% on the two-support group. Both differences between cutoff effects are uncertain. These are development data. [Full results](support_budget.json) · [Recompute from archived H7 and H8 score files](../../../retrieval/support_budget.py)
