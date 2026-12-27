# H7 targeted comparisons

Recorded before fitting these 25 models. These are follow-up development experiments motivated by H5 and H6. The validation questions were used during earlier design decisions. This is not independent test evidence.

## Design

Use the unchanged H6 training and validation pipelines and the same frozen encoder. Use seeds 42, 73, 101, 151 and 211, with no seed selection. Each row represents five new fits.

| Dataset | Model | Purpose |
| --- | --- | --- |
| HotpotQA distractor | lexical | Compare TAN-1 with fixed lexical routing at temperature 1, as in H6. |
| HotpotQA distractor | pooled | Keep the learned pair features, share destination preferences across sources. |
| MuSiQue | pooled | Same capacity-matched test of source-dependent preferences. |
| MuSiQue | joint4 | Match the size of training sets to the inference budget. |
| MuSiQue | tanjoint | Add frozen, seed-matched TAN-1 scores to the size-matched scorer during training and prediction. |

The pooled control averages bounded incoming edge logits per destination before applying the original masked softmax at each source. Graph, source mass, reader, edge features and sender parameter count are unchanged. This constrains the relative preference for two common neighbors. Different sources can still have different neighborhoods and normalization factors.

For each training example the two joint models construct a four-passage positive set containing all gold passages, then swap each gold passage in turn with a hard distractor from outside that set. Resample fillers and swaps each epoch. Train one listwise warm-up epoch and five more with a ranking loss (margin 0.5 and adjacent weight 0.2). Score all four-passage sets at inference. Both arms scale the utility by 0.5, and tanjoint first adds the mean frozen TAN-1 logit over set members. The latter uses additional supervised weights. The earlier H6 set model differs in several respects. These are local controls, not official implementations of external systems.

## Evaluation

Primary outcome is the fraction of questions where all gold evidence is in the selected four passages. Compare H6 TAN-1 with lexical and pooled on HotpotQA and pooled on MuSiQue. Compare tanjoint with both joint4 and TAN-1 on MuSiQue. Report all directions. Use paired 95% percentile intervals from 10,000 resamples of seeds and question clusters (normalized questions on HotpotQA, first components on MuSiQue). These are per-comparison intervals without multiplicity correction. Support counts, question types, other metrics and comparisons with earlier alternatives are diagnostic. Complete evidence coverage does not measure answer accuracy or reasoning.
