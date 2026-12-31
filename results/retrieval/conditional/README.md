# Choosing a second supporting passage

We study whether a ranker can learn to recover both supporting passages by predicting which passage complements its first choice.

**Complete@2** is the percentage of questions for which the selected pair contains both annotated supports. The supplied pools have four to ten passages. The experiments evaluate reranking within these pools. They do not test open-domain search.

## Matched comparison on fresh questions

We trained the same conditional TAN with two objectives on each dataset. Both versions predicted the first passage, then selected the highest-scoring partner among all remaining candidates. Each model used BGE-small, the same inputs, six warm-up epochs and one epoch of joint encoder and ranker fine-tuning. We matched five seeds (42, 73, 101, 151, 211), the batch sizes and the number of examples drawn. Training the teacher required additional CPU work.

| Evaluation split | Questions | Control | Revised | Difference in points | Adjusted interval | Seeds improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2WikiMultiHopQA | 2,000 | 95.52 | 97.05 | +1.53 | [+0.75, +2.40] | 5/5 |
| HotpotQA | 3,000 | 91.43 | 92.28 | +0.85 | [+0.28, +1.43] | 5/5 |

The intervals use 100,000 paired bootstrap draws. Each draw resamples questions and seeds independently, retaining the pairing across systems. The two 97.5% intervals target 95% family coverage for the two planned contrasts. They condition on the training data and fitted teacher. Questions can share passages within a split. Five seeds alone provide limited evidence about variation across training runs.

### How the model works

The [TAN ranker](../../../retrieval/p2_net.py) assigns each passage a score. Graph transfer uses a shared destination order with a temperature per source. A separate neural head considers every ordered pair of distinct candidates. Given first choice *i*, the score for candidate *j* combines a directed pair score (50%), a symmetric pair score (25%) and the TAN score of *j* (25%). This head can change the ordering from one first choice to another. It is not limited to graph neighbors.

The control learns to select individual supports, conditional partners in both directions and the unordered pair. The revision adds three changes together.

1. **Difficult distractors.** A margin loss compares the correct partner with the strongest incorrect candidate. The margin is 0.5 and the loss weight is 0.25.
2. **Question type sampling.** Training draws use an equal mixture of empirical and square-root type frequencies, with at most five occurrences of each question. For example, 59 distinct 2Wiki inference questions contributed 283 draws. The model receives no type label at inference.
3. **Distillation.** A boosted classifier and a symmetric pair network fitted on training data supply soft targets for both correct first passages. The teacher uses two parts classifier to one part pair network. The student matches the distribution over partners with a bounded KL loss, temperature 2 and weight 0.35. Inference uses the student alone.

The comparison identifies the combined change in training. The two models share the same inference architecture. The separate contributions of sampling, hard negatives and distillation remain open. See the [training objectives](../../../retrieval/p3_loss.py), [teacher](../../../retrieval/p3_teacher.py) and [training schedule](../../../retrieval/p3_run.py).

### Which decisions changed?

These counts combine questions and seeds. The two middle columns count changes only when both models chose the same correct first passage. The last column covers all first choices.

| Dataset | Same correct first | Partner fixed | Partner lost | First-choice errors, control → revised |
| --- | ---: | ---: | ---: | ---: |
| 2Wiki | 8,922 | 212 | 57 | 27 → 23 |
| HotpotQA | 12,644 | 266 | 124 | 359 → 403 |

The net gain on identical correct first choices was 155 pairs on 2Wiki and 142 on HotpotQA. Changed first choices contributed −2 and −15 net complete pairs, respectively. Across all predictions the control made 421 and 926 second-choice errors after a correct first pick. The revision made 272 and 755.

### Does the training gain depend on the selection rule?

We applied three rules to the same saved scores under both training procedures. The conditional rule was the primary evaluation. The comparison across rules is exploratory.

| Selection rule | 2Wiki control | 2Wiki revised | HotpotQA control | HotpotQA revised |
| --- | ---: | ---: | ---: | ---: |
| Independent top two | 92.66 | 93.52 | 89.11 | 89.21 |
| Conditional second choice | 95.52 | 97.05 | 91.43 | 92.28 |
| Highest-scoring unordered pair | 95.53 | 97.39 | 91.70 | 92.62 |

We subtracted the training gain under independent ranking from the gain under conditional selection, pairing the four predictions by question and seed. The difference was +0.67 points on 2Wiki (marginal 95% interval −0.30 to +1.85) and +0.75 on HotpotQA (+0.15 to +1.36). The result on 2Wiki leaves substantial uncertainty about which rule benefits more. The unordered pair scores also improve, so a sequential decision is only one way to use the trained model. See the [analysis](../../../retrieval/p3_decoding.py) and the [2Wiki](wiki/decoding.json) and [HotpotQA](hotpot/decoding.json) reports.

### Comparisons with alternatives

| Method | 2Wiki | HotpotQA |
| --- | ---: | ---: |
| Source TAN with frozen BGE | 85.95 | 86.73 |
| Lexical tree | 97.20 | 87.20 |
| Tree with hybrid partner selection | 98.20 | 91.90 |
| Source TAN with hybrid partner selection | 97.65 | 92.78 |
| Revised TAN, independent top two | 93.52 | 89.21 |
| Revised TAN, conditional partner | 97.05 | 92.28 |
| Revised TAN, best unordered pair | 97.39 | 92.62 |

We refitted Source on each new training sample with the same input limits. The hybrid retains the first choice of Source or the tree, then combines the teacher score (75%) and the original passage score (25%). The tree and its hybrid each have one fixed prediction per question. The three revised decoders use identical weights. The primary decoder was conditional.

The Source hybrid has higher means than the revised student on both datasets. Differences for the student relative to that hybrid were −0.60 points on 2Wiki (95% interval −1.46 to +0.20) and −0.50 on HotpotQA (−1.19 to +0.20). The tree hybrid led on 2Wiki. These exploratory comparisons provide no basis for claiming that the student outperforms all alternatives.

### Do better pairs improve answers?

A frozen extractive reader saw the two passages in retrieval order, within 384 tokens. The reader lacks a dedicated yes/no classifier. Reader EM and token F1 are percentages. The intervals below are marginal 95% intervals.

| Dataset | Control EM | Revised EM | Control F1 | Revised F1 | F1 change in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 10.85 | 11.11 | 24.45 | 24.77 | +0.32 [−0.10, +0.78] |
| HotpotQA | 38.35 | 38.53 | 54.79 | 54.95 | +0.15 [−0.23, +0.53] |

The answer gains remain uncertain. On 2Wiki, reversing the order of an unchanged pair accounted for 0.25 points of the F1 gain. The reader truncated 1,358 of 3,964 unique inputs on 2Wiki and 165 of 6,668 on HotpotQA.

### Data selection

The [split procedure](../../../retrieval/p3_split.py) selects 8,000 training questions on 2Wiki and 12,000 on HotpotQA from the earlier fitting pools. Revised sampling covers 7,238 and 11,193 distinct questions per seed. The control uses every training question once per epoch.

2Wiki evaluation uses unused development questions. HotpotQA uses unused questions from the distractor training release and excludes its official development questions. Neither score is an official test result. We excluded earlier training and evaluation identifiers and normalized questions, then excluded exact normalized title-and-body matches with current training. On 2Wiki we also excluded normalized passage-body matches. The checks cannot rule out near-duplicates, shared entities or pretraining exposure.

Before training, a CPU pilot used a correct first choice and internal validation sets of 500 and 750 questions drawn from the training samples. Partner accuracy changed by +0.07 and −0.02 points and negative log likelihood improved on both. The pilot tested feasibility. The main experiment predicted both passages and used disjoint evaluation questions.

## Reproduction

The [earlier experiments](development.md) explain the design and use different samples. See the [reproduction guide](reproduce.md) for the CPU pilot, training and reader commands. To check the published aggregates from the repository root using only the Python standard library, run

```sh
python retrieval/check_conditional_reports.py
```

The checker recomputes means, seed variability, first- and second-choice error counts, matched differences and reader changes. Recomputing uncertainty requires individual predictions. No benchmark text, token IDs, per-question predictions or model weights are distributed here.

| Dataset | Counts by seed | Retrieval and QA | Partner diagnostics | Independent checks |
| --- | --- | --- | --- | --- |
| 2Wiki | [CSV](wiki/seeds.csv) | [JSON](wiki/eval.json) | [JSON](wiki/partner.json) | [JSON](wiki/crosscheck.json) |
| HotpotQA | [CSV](hotpot/seeds.csv) | [JSON](hotpot/eval.json) | [JSON](hotpot/partner.json) | [JSON](hotpot/crosscheck.json) |
