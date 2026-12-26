# Learning to transfer relevance for complete evidence retrieval

[New controls and HotpotQA](../results/retrieval/followup/README.md) · [Initial evidence and uncertainty](../results/retrieval/transfer/README.md) · [Study design](../results/retrieval/transfer/protocol.md) · [Earlier baselines](../results/retrieval/comparisons/README.md)

## Overview

A passage that matches a question can point to another passage that supplies a missing fact. TAN learns how to distribute relevance among the neighbors of each passage. The study asks whether knowing the sending passage changes which neighbor should receive the most relevance.

In the [initial 40 fits](../results/retrieval/transfer/README.md), learning the weights improved complete retrieval on MuSiQue-Ans under both a single step and a three-step mixture. The one-step model had the highest average. We kept that recipe for [40 additional fits](../results/retrieval/followup/protocol.md), including a control that gives each destination a score shared by all sources. Both systems still read the context of the full pool and use the same links. The control has four extra parameters.

| Dataset | Budget | TAN-1 | Destination | Difference in points [paired 95% interval] |
| --- | ---: | ---: | ---: | ---: |
| MuSiQue-Ans development | 4 | 48.61% | 43.24% | +5.37 [4.31, 6.44] |
| HotpotQA distractor development | 4 | 94.93% | 90.46% | +4.46 [4.06, 4.88] |
| QASPER eligible validation | 3 | 20.55% | 19.26% | +1.29 [−1.20, 3.84] |

All differences are computed before rounding. On MuSiQue a fixed lexical rule also performs well at 46.19%, leaving a smaller gain of 2.42 points [1.21, 3.58] for learning. Separately, shuffling the initial relevance while preserving the trained transitions reduces TAN-1 to 41.33%. Both the starting passage and the choice of recipient matter.

## Contribution and evaluation

The model separates two choices that are easy to confound. The first is which neighboring passages to read. The second is how much relevance each neighboring passage should receive. Matched training controls use the same reader architecture. In a separate intervention, replacing the learned transitions with uniform weights in the same three-step checkpoints costs 5.54 points on MuSiQue. The effect persists when the reader parameters cannot change.

The task is ranking a supplied pool of passages. Complete@K requires a full reference set within the first K results. Paragraph recall is complementary because a method can find more individual supports while completing fewer sets. Each matched comparison uses five seeds. The exploratory intervals resample question clusters and seeds and do not correct for model selection.

## Limitations

On QASPER, only 217 of 888 questions meet the multi-paragraph alignment criterion. The three-step learned model reaches 20.65% Complete@3, compared with 19.45% for equal weights. The paired difference of +1.20 points has a 95% interval of −0.98 to +3.46. The study does not establish an advantage across domains.

The retrieval budget is most restrictive when every slot must contain a supporting passage. On the 405 MuSiQue questions with four supports, the initial three-step model reaches 12.40% Complete@4, compared with 11.16% for the earlier hybrid and 20.05% for the SetCE adaptation. The difference from the earlier hybrid is uncertain. This breakdown concerns passage coverage. The experiment never generates an answer or evaluates a sequence of reasoning steps.

MuSiQue and QASPER informed design. The HotpotQA study tested the fixed recipe with its own 20,000 training questions and all 7,405 distractor development questions. Some passages recur across splits. Among 916 questions with no exact candidate match in the training pools, TAN-1 still leads Destination by 3.93 points [2.75, 5.13]. That subgroup was selected after training. The study leaves hidden-test performance open.

The new joint passage model shares TAN’s frozen inputs and searches every four-passage set. It differs in architecture and loss from the earlier token-level SetCE adaptation. A useful next comparison would apply the same set selection rule to candidates proposed by frozen TAN-1 and Equal-1 models. This would help distinguish proposal quality from selection errors.
