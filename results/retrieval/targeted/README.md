# Does the source passage matter for routing?

TAN-1 recovered the full evidence set more often when each source could express its own preferences among neighbors. A capacity-matched control used the same edge features and 29,505 trainable parameters, then averaged incoming edge logits at each destination. TAN-1 beat that control in all five paired seeds on both development sets.

## Complete evidence in the first four passages

| Dataset | TAN-1 | Control | Control score | Difference in points | Paired 95% interval |
| --- | ---: | --- | ---: | ---: | ---: |
| MuSiQue-Ans | 48.61% | Pooled | 45.87% | +2.74 | +1.75 to +3.71 |
| HotpotQA distractor | 94.93% | Pooled | 92.06% | +2.86 | +2.48 to +3.25 |
| HotpotQA distractor | 94.93% | Fixed lexical | 93.86% | +1.07 | +0.76 to +1.38 |

Differences use unrounded means. The [protocol](protocol.md) covers 25 new fits, with 10 on HotpotQA and 15 on MuSiQue. We reused the [earlier TAN-1 scores](../followup/README.md) on identical pools and checked question order and labels. The analysis pairs five training seeds and resamples seeds and question clusters independently 10,000 times. Intervals are per comparison. Repeated development-set use and multiple comparisons limit inference.

On the 5,918 HotpotQA bridge questions, TAN-1 gained 3.59 points over pooling (95% interval +3.11 to +4.09). On the 1,487 comparison questions all three models exceeded 99% and the difference from pooling was −0.01 (−0.16 to +0.13). At a stricter two-passage budget, overall Complete@2 was 81.54% for TAN-1, 75.38% for lexical and 73.58% for pooled. These breakdowns are exploratory.

On the 405 MuSiQue questions with four annotated supports, coverage was 13.43% for TAN-1 and 12.00% for pooling (+1.43, −0.10 to +3.21). These results measure retrieval within supplied pools. They do not establish reasoning ability, answer quality or gains on unseen test data.

## Joint selection on MuSiQue

| Selection rule | Joint scorer | Joint scorer plus frozen TAN-1 |
| --- | ---: | ---: |
| Exhaustive four-passage search, planned | 8.03% | 13.84% |
| Top four by the same model's individual passage scores, post hoc | 31.92% | 44.52% |

Adding the frozen TAN-1 residual improved exhaustive selection by 5.82 points (+4.28 to +7.56). The combined system fell 34.76 points below standalone TAN-1 (−38.29 to −30.95). The post hoc check used saved logits and required no new training. It locates a large loss at the final set-selection step. Training on a few single-swap negatives may give poor rankings over the full candidate space, but this study does not isolate the cause. The combined model uses an extra supervised checkpoint. Both joint scorers are local experiments and neither establishes a comparison with an official external system.

## Verification and reproduction

The three GPU allocations recorded 205.90 seconds in the runner on NVIDIA RTX PRO 6000 Blackwell MIG hardware. This includes encoding and evaluation. It excludes CPU preparation and queue time. CPU checks covered all 25 checkpoints and 110,305 question-model pairs. Two within-pool orders differed. One changed the top-four set (MuSiQue pooled, seed 42). Neither affected Complete@4. The table uses the archived GPU scores. Recomputing the analysis from the saved arrays produced a byte-identical summary.

- [Aggregate results by seed and cohort](summary.json) include Complete@4, F1@4, Recall@4, nDCG@10, HotpotQA Complete@2 and paired intervals.
- [Checkpoint audit](audit.json), [post hoc checks](diagnostics.json) and [provenance](provenance.json) record verification results, software versions and checksums.
- [Training](../../../retrieval/h7_run.py), [joint selection](../../../retrieval/h7_joint.py), [analysis](../../../retrieval/analyze_h7.py), [CPU verification](../../../retrieval/verify_h7.py) and [diagnostics](../../../retrieval/diagnose_h7.py) are available in this repository.

From the repository root, run the tests with `python -m unittest discover -s retrieval -p "test_*[567]*.py"`. For a new run, place each MuSiQue H5 `artifacts/learned1-SEED.safetensors` beside the runner as `tan1-SEED.safetensors`, then use `python retrieval/h7_run.py --work runs/h7` with CUDA. Exact replay requires the original archived inputs. The analysis and verification scripts document their required files. The public repository contains aggregates. Per-question data, saved feature arrays and weights are held separately.
