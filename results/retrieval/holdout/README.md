# When do source-specific neighbor scores help?

On a new internal HotpotQA holdout, TAN-1 improves complete retrieval at two passages with both encoders. The gain is about 79 or 85 additional complete sets per 10,000 questions. At four passages the BGE estimate is uncertain. This is a within-pool experiment on HotpotQA distractors. The official test set was never used.

## Design

We [fixed the evaluation plan before scoring](https://github.com/smfatima3/TAN/commit/ecc4d8e964b716b0905098d108cc73714802b76c). The earlier development results motivated the design. The sample contains 10,000 distinct normalized questions and 99,776 candidate slots from the unused part of the training split. No question or ID overlaps the 20,000 fitting questions or the 7,405 development questions. Exact training passages recur in 8,807 pools. External pretraining exposure is unknown.

For each encoder we trained five matched pairs of TAN-1 and Weighted, using seeds 42, 73, 101, 151 and 211 and the original six-epoch objective at four slots. Both budgets read off the same ranking. Each graph model has 29,505 trainable parameters. All scores below are percentages. Complete counts both supports within the budget. Recall counts individual supports. MRR measures the first relevant rank.

| Model | Complete@2 | Complete@4 | Recall@2 | Recall@4 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted, MiniLM | 82.748 | 95.252 | 90.880 | 97.546 | 98.199 |
| TAN-1, MiniLM | 83.538 | 95.488 | 91.268 | 97.662 | 98.438 |
| Weighted, BGE | 86.840 | 97.112 | 93.157 | 98.512 | 98.722 |
| TAN-1, BGE | 87.686 | 97.198 | 93.585 | 98.553 | 98.931 |
| Lexical trees | 86.950 | 97.400 | 93.150 | 98.670 | 98.519 |
| MS MARCO | 43.770 | 65.580 | 70.480 | 82.335 | 95.815 |
| Fitted head | 51.690 | 76.350 | 74.220 | 87.710 | 95.317 |
| Full tuning | 83.140 | 95.990 | 91.255 | 97.960 | 98.433 |

| Encoder | Slots | Difference [95%] | Difference [98.75%] | Seeds won | No training matches [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniLM | 2 | +0.79 [0.44, 1.18] | +0.79 [0.33, 1.29] | 5/5 | +0.75 [-0.02, 1.51] |
| MiniLM | 4 | +0.24 [0.08, 0.39] | +0.24 [0.03, 0.43] | 5/5 | +0.34 [-0.02, 0.70] |
| BGE | 2 | +0.85 [0.57, 1.11] | +0.85 [0.49, 1.17] | 5/5 | +0.89 [0.20, 1.61] |
| BGE | 4 | +0.09 [-0.02, 0.20] | +0.09 [-0.06, 0.23] | 5/5 | +0.20 [-0.08, 0.52] |

The second table compares TAN-1 minus Weighted in percentage points using 10,000 paired draws across seeds and normalized questions. The four 98.75% intervals implement a Bonferroni check. The last column restricts the comparison to the 1,193 pools with no candidate text seen in fitting. Intervals for that subset and all other secondary analyses are unadjusted.

We compare against a previously selected 15-leaf, 160-round supervised lexical ensemble and three variants of the MS MARCO MiniLM-L6 cross-encoder. The first uses the original logits, the second a logistic head on frozen pair representations and the third updates all 22,713,601 parameters for one epoch. All in-domain controls use the same 199,648 fitting pairs. The fully tuned model gets 83.14% at two slots and 95.99% at four. BGE TAN-1 leads the tuned model by 4.55 and 1.21 points, respectively. Its two-slot lead over trees is uncertain at +0.74 [−0.01, 1.47]. Trees have the best four-slot mean. Comparing different encoders, features and training recipes does not isolate the effect of transfer.

## Which rule matters at inference?

In a post hoc paired analysis, we switched between unrestricted and weighted transfer within each of the 20 fitted models. We kept the reader, candidate graph, seed mass and sender logits fixed. Removing unrestricted inference from TAN-1 reduces two-slot completeness by 0.51 points [0.32, 0.70] with MiniLM and 0.59 [0.41, 0.77] with BGE. Neither four-slot change is clear. In the corresponding weighted-trained models, introducing unrestricted inference improves coverage at two slots by 0.46 and 0.59 points. See [all four cells](crossover.json), where F denotes unrestricted transfer, S denotes weighted sharing, and training comes first.

The secondary difference between the two-slot and four-slot effects is +0.55 [0.17, 0.97] for MiniLM and +0.76 [0.44, 1.05] for BGE. This difference is on an absolute scale. Four-slot coverage is already over 95% for every matched model.

## Reproduction

The [implementation](https://github.com/smfatima3/TAN/commit/4353bd514e605f6a27144007910df2fa66a2885c) pins all three model revisions and the data. Run from the repository root using Python 3.11 or later with PyTorch, NumPy, safetensors, tokenizers, scikit-learn, PyArrow, requests and huggingface_hub. A CUDA device and access to the public inputs are required for the first command using its defaults. Use a new work directory.

~~~sh
python retrieval/h9_run.py --work work/h9 --tune
python -m zipfile -e work/h9/exports/TAN-h9.zip work/h9-extracted
python retrieval/analyze_h9.py --input work/h9-extracted/scores.npz --out work/report/summary.json
python retrieval/verify_h9.py --folder work/h9-extracted --out work/report/audit.json --threads 2
python retrieval/crossover_h9.py --folder work/h9-extracted --out work/report --threads 2
python retrieval/crossover_h9.py --replay work/report
~~~

The [summary](summary.json) contains all means, uncertainty estimates and per-seed values. The [audit](audit.json) checks 200,000 question–model pairs with saved embeddings. CPU replay preserved every passage order, both top sets and every complete-set decision. The fitted logistic head also replayed from saved pair features. [Provenance](provenance.json) includes exact input digests, versions, source code hashes and timing. Four GPU calls totaled 267.64 measured seconds, excluding CPU preparation, head fitting, queueing and export. The raw study archive remains private.

## Does the ordering itself explain the gain?

We tested a third inference rule on the ten existing TAN-1 fits. Sort each source's original outgoing probabilities and assign the largest to its highest-ranked neighbor under the relevance-weighted shared order. Continue down that order without changing the values. This holds the entropy of each row fixed. Each fitted model changed between 90,280 and 92,735 of 99,776 source rows. Native CPU inference preserved the original ranking on every question.

| Encoder | K | Native | Reordered | Weighted inference | Native − reordered [95%] | Reordered − weighted [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM | 2 | 83.538 | 83.612 | 83.030 | −0.074 [−0.210, 0.066] | +0.582 [0.398, 0.772] |
| BGE | 2 | 87.686 | 87.690 | 87.094 | −0.004 [−0.134, 0.126] | +0.596 [0.434, 0.760] |
| MiniLM | 4 | 95.488 | 95.550 | 95.544 | −0.062 [−0.160, 0.034] | +0.006 [−0.088, 0.102] |
| BGE | 4 | 97.198 | 97.212 | 97.182 | −0.014 [−0.082, 0.052] | +0.030 [−0.040, 0.104] |

The three means are complete retrieval percentages **within TAN-trained models**. The last two columns show point differences with marginal paired intervals. Shared order alone has no clear cost. When the order is fixed, retaining source-specific probability values helps at two slots. This is exploratory and tests one order. The original four primary comparisons, trained models and decision rule remain unchanged. [Per-seed differences](order.json) · [Code](../../../retrieval/order_h9.py)

Run after the crossover commands above, using their output directory.

~~~sh
python retrieval/order_h9.py --folder work/h9-extracted --out work/report --threads 2
python -c "import shutil; shutil.copyfile('work/h9-extracted/scores.npz', 'work/report/scores.npz')"
python retrieval/order_h9.py --replay work/report
~~~
