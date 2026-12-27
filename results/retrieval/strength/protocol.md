# Shared order, passage-disjoint retrieval and downstream QA

This plan precedes fitting and scoring this follow-up. The earlier HotpotQA study motivated the temperature model. Those questions are reused for a diagnostic, with no claim of a second independent HotpotQA test. Only the new 2WikiMultiHopQA split tests the prediction on another dataset. Do not tune on either evaluation split.

## Data

- Use the H9 HotpotQA distractor training and internal holdout groups, preserving their input digests and order. Repeat fitting for every arm. Do not count refits as additional independent seeds.
- Use the 2WikiMultiHopQA author release at revision 612bc5039a457880d9e7d84c3b0a4cf154b70e4f, training and development splits. Use answerable two-support pools of four through ten candidates with uniquely aligned gold titles. Select up to 2,500 distinct normalized development questions by ascending SHA-256 of UTF-8 "TAN-h10-wiki-1", a NUL and the example ID. Exclude training examples with any shared candidate body, ID or normalized question with this sample. Normalize bodies with NFKC, case folding and whitespace normalization. Use up to 10,000 distinct eligible training questions under the same sort. If there are fewer, report the actual sample. Keep every selected evaluation question. This controls exact body overlap in this benchmark. It makes no guarantee about pretraining, shared entities, passages shared among evaluation examples, or other benchmarks.
- Use the content-hash permutation, lexical graph and input representation of H9. Never include the answer, support count, question type, evidence chains or provided candidate order as ranking features. Use support labels for supervision in the training split only.

## Fixed comparison

On each dataset train TAN-1, Weighted and Temperature on both all-MiniLM-L6-v2 and BGE-small-en-v1.5 with paired seeds 42, 73, 101, 151 and 211. Use the H9 six-epoch objective at four slots, final checkpoint, same paired batches and optimizer, 256-token encodings and stable candidate-order ties. This gives 30 fits per dataset. Use the prior 15-leaf, 160-round lexical trees for context. No early stopping or seed selection.

Temperature divides the relevance-weighted shared logit by a positive source-specific scale before both edge supervision and transfer. Use the twelve detached node features plus the detached relative base score. A zero-initialized affine map followed by tanh, multiplication by log(4) and exponentiation adds 14 parameters. This starts exactly at Weighted and preserves neighbor order while allowing different odds.

## Downstream test

Keep the extractive reader fixed at distilbert/distilbert-base-cased-distilled-squad, revision 564e9b582944a57a3e586bbb98fd6f0a4118db7f. Give it the question and the two highest-ranked passages in order with their titles. Use a 384-token input, 30-token maximum span, and no fitting. Report normalized answer exact match and token F1 against the supplied answer, including yes/no questions. Report the non-yes/no subset separately since the reader only extracts spans. Apply the same reader to the tree selections and, for diagnostic context, the two gold passages in hashed order. Reuse predictions only for identical ordered inputs. Report gold evidence as a diagnostic, not as an upper bound. These are fixed-reader metrics on the selected pools, not official leaderboard scores.

## Inference

For each encoder compare TAN minus Weighted and TAN minus Temperature on complete retrieval at two and on answer F1. For each dataset and endpoint separately, report paired 95% and Bonferroni 98.75% percentile intervals across the four comparisons. Do not combine families across datasets or endpoints to claim a global error rate. Independently resample matched seeds and normalized-question clusters, 10,000 draws with NumPy seed 7411. Require both encoder-specific adjusted lower bounds above zero for an across-encoder advantage for a given comparator and endpoint. Report negative and uncertain outcomes. Intervals crossing zero do not establish equivalence.

Secondary measures include Complete@4, recall, MRR, EM, Temperature minus Weighted, comparisons against the single tree fit, HotpotQA pools without exact candidate reuse, and non-yes/no outcomes. Use marginal intervals and label these exploratory. All reader comparisons use the same checkpoints and rankings. No score-dependent changes to model, split, seed or cutoff.
