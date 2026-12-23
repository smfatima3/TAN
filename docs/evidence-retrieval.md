# Learning to transfer relevance for complete evidence retrieval

[Evidence and uncertainty](../results/retrieval/transfer/README.md) · [Study design](../results/retrieval/transfer/protocol.md) · [Earlier baselines](../results/retrieval/comparisons/README.md)

## Abstract

Evidence retrieval often requires several passages, yet ranking passages individually can leave a necessary support outside the retrieval budget. We study whether a paragraph ranker can improve complete evidence retrieval by learning how to transfer relevance between passages. TAN preserves a fixed neighborhood for reading context and uses a separate directed scorer to redistribute relevance over an expanded graph. We compare learned and equal weights at two propagation depths while holding inputs, supervision and parameter count fixed. Across five seeds on MuSiQue-Ans development data, the three-step learned model retrieves all required evidence in the first four passages for 47.61% of questions, compared with 42.75% for equal weights. The paired gain is 4.87 percentage points with a 95% interval of 3.68 to 6.09. A single learned step reaches 48.61%. On QASPER validation data, the corresponding three-step difference is smaller and uncertain. The results support learned relevance transfer on MuSiQue and show that a longer walk can reduce retrieval quality.

## Contribution and evaluation

The model separates two choices that are easy to confound. The first is which neighboring passages to read. The second is how much relevance each neighboring passage should receive. A fixed reader and matched weight controls allow a direct test of learned transfer. In a separate intervention, replacing the learned transitions with uniform weights in the same three-step checkpoints costs 5.54 points on MuSiQue. The effect persists when the reader parameters cannot change.

The task is ranking a supplied pool of passages. Complete@K requires a full reference set within the first K results. Report both complete retrieval and paragraph recall because a method can find more individual supports while completing fewer sets. Report the matched five-seed estimates and paired intervals before the exploratory comparisons. A single learned step is the leading candidate for independent evaluation.

## Limitations

On QASPER, only 217 of 888 questions meet the multi-paragraph alignment criterion. The three-step learned model reaches 20.65% Complete@3, compared with 19.45% for equal weights. The paired difference of +1.20 points has a 95% interval of −0.98 to +3.46. The study does not establish an advantage across domains.

The retrieval budget is most restrictive when every slot must contain a supporting passage. On the 405 MuSiQue four-hop questions, the planned model reaches 12.40% Complete@4, compared with 11.16% for the earlier hybrid and 20.05% for the SetCE adaptation. The difference from the earlier hybrid is uncertain. This breakdown concerns passage coverage. The experiment never generates an answer or evaluates a sequence of reasoning steps.

Both development sets informed architecture choices. These results require validation on untouched data, with the selection rule and comparisons fixed in advance. A direct next test is to freeze the learned one-step ranker, give it and the matched equal-weight control the same set-selection procedure, and measure complete coverage at the same budget. This would separate proposal quality from selection errors.
