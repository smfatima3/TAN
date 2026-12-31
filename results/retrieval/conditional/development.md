# Development studies on reused questions

The [fresh comparison](README.md) followed three exploratory studies on the original [temperature evaluation](../strength/README.md). Here 2WikiMultiHopQA has 2,500 evaluation questions, and HotpotQA has 10,000 from its training release. Results are percentages of questions for which both gold passages appear in the top two. Each neural configuration uses five seeds.

The 2Wiki sample excludes exact passage-body matches to training. On HotpotQA, 8,807 of the 10,000 pools share a passage with training. These questions informed model development. Differences across this page and the fresh study cannot isolate an effect of the revised training procedure.

## How much should temperature vary?

A temperature determines how strongly a passage favors its highest-ranked neighbors. A positive temperature preserves their order. We held the graph and pooling rule fixed and changed which passages share this scale.

* **Global** learns one parameter for all questions.
* **Question** predicts a scale from the mean of 13 features over the passages in a question's pool.
* **Source** uses the same head separately on each sending passage. Question and Source each have 29,519 trainable parameters beyond the frozen encoder.

We compared 40 new fits of Global and Question against 20 previously trained Source models. The four rows below use the same data, initial shared parameters, training order, six epochs and final-checkpoint rule. The training loss used four slots. We evaluated retrieval at two.

| Dataset | Encoder | Global | Question | Source | Source − Global | Source − Question |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | MiniLM | 80.824 | 82.080 | 82.336 | +1.512 | +0.256 |
| 2Wiki | BGE-small | 83.776 | 85.048 | 85.424 | +1.648 | +0.376 |
| HotpotQA | MiniLM | 85.452 | 86.036 | 86.066 | +0.614 | +0.030 |
| HotpotQA | BGE-small | 88.552 | 88.886 | 88.916 | +0.364 | +0.030 |

Every Source–Global contrast was positive across all five seeds. After adjustment for 16 comparisons across retrieval and answer F1, all four interval estimates for Source minus Global excluded zero. All four Source–Question intervals included zero. These data support conditioning the strength of transfer on the input. They leave uncertain whether a distinct temperature for each source is necessary.

See the [temperature controls](../../../retrieval/h11_model.py), [paired analysis](../../../retrieval/analyze_h11.py) and [numerical results](development.csv). The CSV gives 99.6875% intervals and counts of positive paired seeds for each temperature difference. Entries in the last four columns describe the following two studies.

## What if the second choice depends on the first?

**Phase 1.** We held Source's first choice fixed. A boosted classifier scored each remaining passage given that first choice, and a separate neural network scored unordered pairs. We combined these logits with the original passage score using weights 0.50, 0.25 and 0.25. The reranker was shared across encoder seeds. All 20 comparisons with Source improved. This result motivated a conditional neural model.

**Phase 2.** We trained the joint ranker and encoder for each dataset, encoder and seed, yielding 20 fits. Independent selection takes the two largest passage scores. Conditional selection retains the first and scores its partner using the first passage as context. The two decoders share weights. Selecting the highest-scoring unordered pair was a third diagnostic.

| Dataset | Encoder | Phase 1 hybrid | Phase 2 independent | Phase 2 conditional | Phase 2 unordered |
| --- | --- | ---: | ---: | ---: | ---: |
| 2Wiki | MiniLM | 96.872 | 91.592 | 94.888 | 94.888 |
| 2Wiki | BGE-small | 97.032 | 92.208 | 95.128 | 95.328 |
| HotpotQA | MiniLM | 92.684 | 90.026 | 92.140 | 92.494 |
| HotpotQA | BGE-small | 93.680 | 90.920 | 93.000 | 93.290 |

Conditional decoding improved on independent selection in every matched seed. The separate hybrid still led. When the BGE model chose the first passage correctly but missed the partner, the true partner ranked second among the remaining candidates in 359 of 490 errors on 2Wiki and 1,630 of 2,474 on HotpotQA. These counts pool questions across seeds.

Frequent near misses motivated a loss focused on the strongest distractor. The hybrid's lead motivated distillation. Sparse training examples for the 2Wiki inference category (76 of 10,000) motivated capped resampling. We tested the three changes together on [fresh questions](README.md) using a matched BGE control retrained on the same new training subsets.
