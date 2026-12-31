# How much does each passage help its neighbors?

[Study design](../results/retrieval/holdout/protocol.md) · [Full results](../results/retrieval/holdout/README.md) · [Model](../retrieval/h5_model.py) · [Reproduction](../results/retrieval/holdout/README.md#reproduction)

Suppose a question asks where a novelist was born. A passage about the book may identify the writer. A biography may give the birthplace without mentioning the book. **If only two passages fit, the retriever needs both.** Complete@K counts questions for which the first K passages contain an entire annotated evidence set.

A Topological Attention Network (TAN) reads a fixed pool, estimates the relevance of each passage and sends some of that relevance along a graph. TAN-1 learns how strongly each source favors each neighbor. Its matched control, Weighted, averages incoming scores in proportion to source relevance. Two sources must then agree on the odds between shared neighbors. Each system has 29,505 trainable parameters in addition to its frozen encoder.

## Which passage completes the pair?

After learning a score for each passage, TAN can choose the partner for its first pick. A separate head scores each remaining candidate with that first passage in view. We trained this head and BGE-small jointly. We then compared the same model with and without three changes to training. The changes emphasize difficult distractors, resample rare question types and distill predictions from a hybrid reranker.

| Fresh sample | Matched control | Revised TAN | Change in Complete@2, points |
| --- | ---: | ---: | ---: |
| 2WikiMultiHopQA, 2,000 questions | 95.52% | 97.05% | +1.53 [+0.75, +2.40] |
| HotpotQA, 3,000 questions | 91.43% | 92.28% | +0.85 [+0.28, +1.43] |

The intervals adjust for the two planned comparisons. The gains came mainly from fixing second choices when the first passage was already correct. The separate hybrid still had higher mean coverage, and the answer reader showed no clear improvement. The [full comparison](../results/retrieval/conditional/README.md) includes the reference systems, question types and a reproducibility guide.

The [earlier temperature controls](../results/retrieval/conditional/development.md) used different questions. A separate temperature per source improved over one global parameter. We could not distinguish it reliably from a single temperature predicted for each question and its candidate pool. Those controls concern graph transfer, while the conditional head can score any pair of passages.

## Two passages or four?

![TAN-1 gains over Weighted in percentage points. On 10,000 HotpotQA questions, MiniLM gains 0.79 and BGE 0.85 at two slots. At four slots the gains are 0.24 and 0.09. The BGE interval crosses zero at four.](holdout.svg)

The same ranking is evaluated twice. The chart shows paired 98.75% intervals for four planned contrasts. Five matched seeds per encoder and rule give 20 fits. Both encoders use the same 10,000 held-out questions from the HotpotQA distractor training split.

| Slots | Encoder | Weighted | TAN-1 | Gain in points [adjusted interval] |
| ---: | --- | ---: | ---: | ---: |
| 2 | MiniLM | 82.75% | 83.54% | +0.79 [0.33, 1.29] |
| 2 | BGE-small | 86.84% | 87.69% | +0.85 [0.49, 1.17] |
| 4 | MiniLM | 95.25% | 95.49% | +0.24 [0.03, 0.43] |
| 4 | BGE-small | 97.11% | 97.20% | +0.09 [−0.06, 0.23] |

At two slots this amounts to about 79 or 85 additional complete sets per 10,000 questions, net of losses. At four slots even the lower control mean exceeds 95%. Lexical trees reach 86.95% at two and 97.40% at four. The BGE model's two-slot lead over trees is uncertain.

## Can sources agree on order and still differ?

Two passages might both favor a biography over a book review. One might prefer it nine to one and the other only two to one. We tested this distinction in ten frozen TAN-1 fits.

1. **Change the order.** Assign each source’s original probabilities to its neighbors in the order given by Weighted. We found no clear change in complete retrieval at either cutoff.
2. **Change the probabilities.** Keep that common order and recompute the probabilities from shared scores. Two-slot coverage falls by 0.58 points with MiniLM and 0.60 with BGE.

This [exploratory intervention](../results/retrieval/holdout/README.md#does-the-ordering-itself-explain-the-gain) suggests preference strength matters. We followed up with a model trained to preserve order while learning a temperature for each source.

## What if we train for a shared neighbor order?

The [first temperature comparison](../results/retrieval/strength/README.md) adds 14 parameters to Weighted. Each source now learns how sharply to favor the top neighbor while keeping the order fixed. We train all three rules on a second benchmark, 2WikiMultiHopQA, excluding any training pool with a matching evaluation passage body. We also repeat training on HotpotQA using the original sample and seeds.

| Dataset | Encoder | Weighted | TAN-1 | Temperature | F1 change vs. TAN-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| HotpotQA | MiniLM | 82.77 | 83.54 | 86.07 | +0.76 |
| HotpotQA | BGE | 86.85 | 87.69 | 88.92 | +0.48 |
| 2Wiki | MiniLM | 79.30 | 80.90 | 82.34 | +0.34 |
| 2Wiki | BGE | 83.21 | 84.30 | 85.42 | +0.13 |

The first three scores are Complete@2 in percent. The last column measures answer F1 in points for a fixed extractive reader given the top pair. Both HotpotQA retrieval and F1 gains over TAN-1 survive adjustment. Only the MiniLM retrieval gain clears that threshold on 2Wiki. Lexical trees retrieve both supports in 95.96% of the 2Wiki pools. [Title matches](../results/retrieval/strength/wiki/cues.json) are particularly informative there.

The original HotpotQA sample helped motivate Temperature. Its repeated fits are a diagnostic. The small changes in Weighted between tables come from [refitting](../results/retrieval/strength/hotpot/refits.json). Changing to a single temperature per question after training retains most of the improvement. The later [trained controls](../results/retrieval/conditional/development.md) test both a global scale and a predicted question-level temperature directly.

## Where the evidence stops

- **Passage reuse.** All holdout questions were excluded from fitting and development. Only 1,193 of their pools avoid every exact fitting passage match. External pretraining exposure is unknown.
- **MuSiQue-Ans.** Across all development questions the four-slot difference from Weighted is −0.17 points. On 1,252 two-support questions, [two-slot coverage](../results/retrieval/weighted/README.md#matching-the-cutoff-to-the-number-of-supports) rises from 44.36% to 45.27%. The difference between the two budget effects is uncertain.
- **Scientific documents.** On the 217 eligible QASPER validation questions, the [comparison with a destination-only scorer](../results/retrieval/followup/README.md) is inconclusive. Weighted was not evaluated there.
- **Scope.** The study covers supplied passage pools. It does not evaluate open-corpus search, generated answers or multi-step reasoning.

## Reproduce the analysis

For conditional retrieval, start with the [offline checks and training guide](../results/retrieval/conditional/reproduce.md). For the first temperature study, see [training, replay and diagnostics](../results/retrieval/strength/README.md#reproduce-the-experiments). For the initial holdout start with the [frozen plan](../results/retrieval/holdout/protocol.md), [training and replay commands](../results/retrieval/holdout/README.md#reproduction) and [complete aggregate report](../results/retrieval/holdout/summary.json). The [earlier studies](../results/retrieval/README.md) cover alternative encoders, set scorers, graph controls, propagation depth and timing. The public repository includes code and aggregate outcomes. Per-question archives and checkpoints are separate.
