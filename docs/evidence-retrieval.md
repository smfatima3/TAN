# How much does each passage help its neighbors?

[Study design](../results/retrieval/holdout/protocol.md) · [Full results](../results/retrieval/holdout/README.md) · [Model](../retrieval/h5_model.py) · [Reproduction](../results/retrieval/holdout/README.md#reproduction)

Suppose a question asks where a novelist was born. A passage about the book may identify the writer. A biography may give the birthplace without mentioning the book. **If only two passages fit, the retriever needs both.** Complete@K counts questions for which the first K passages contain an entire annotated evidence set.

A Topological Attention Network (TAN) reads a fixed pool, estimates the relevance of each passage and sends some of that relevance along a graph. TAN-1 learns how strongly each source favors each neighbor. Its matched control, Weighted, averages incoming scores in proportion to source relevance. Two sources must then agree on the odds between shared neighbors. Each system has 29,505 trainable parameters in addition to its frozen encoder.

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

This [exploratory intervention](../results/retrieval/holdout/README.md#does-the-ordering-itself-explain-the-gain) suggests preference strength matters. It leaves open how a model trained to use that common order would perform.

## Where the evidence stops

- **Passage reuse.** All holdout questions were excluded from fitting and development. Only 1,193 of their pools avoid every exact fitting passage match. External pretraining exposure is unknown.
- **MuSiQue-Ans.** Across all development questions the four-slot difference from Weighted is −0.17 points. On 1,252 two-support questions, [two-slot coverage](../results/retrieval/weighted/README.md#matching-the-cutoff-to-the-number-of-supports) rises from 44.36% to 45.27%. The difference between the two budget effects is uncertain.
- **Scientific documents.** On the 217 eligible QASPER validation questions, the [comparison with a destination-only scorer](../results/retrieval/followup/README.md) is inconclusive. Weighted was not evaluated there.
- **Scope.** The study covers supplied passage pools. It does not evaluate open-corpus search, generated answers or multi-step reasoning.

## Reproduce the analysis

Start with the [frozen plan](../results/retrieval/holdout/protocol.md), [training and replay commands](../results/retrieval/holdout/README.md#reproduction) and [complete aggregate report](../results/retrieval/holdout/summary.json). The [earlier studies](../results/retrieval/README.md) cover alternative encoders, set scorers, graph controls, propagation depth and timing. The public repository includes code and aggregate outcomes. Per-question archives and checkpoints are separate.
