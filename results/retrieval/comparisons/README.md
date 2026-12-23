# Complete evidence retrieval on two validation sets

[Run the experiments](../../../retrieval/evidence/README.md) · [TAN ablations](../hybrid/README.md) · [Full aggregates and bootstrap intervals](analysis.json)

We ask whether a ranking retrieves a complete supporting set within a small paragraph budget. All methods see the same ordered paragraphs within each question. Encoder size, training and search cost differ. These are independent adaptations evaluated here. The results do not establish a ranking of the original published systems.

## Main finding

Hybrid TAN improves MuSiQue Complete@4 by 1.65 points over the fixed mix, with a paired 95% interval of [+0.50, +2.75]. Equal transfer is close, and on QASPER it has the higher mean. The ablations support a benefit from transferring relevance in the MuSiQue setting. They leave the value of learning the transfer weights unresolved.

On QASPER, hybrid TAN scores 19.63 on Complete@3. The highest mean among the five new comparisons is 14.47 for ParaSet adaptation. The paired difference for TAN minus this method is +5.16 [+0.48, +10.00] points.

On MuSiQue-Ans, hybrid TAN scores 43.20 on Complete@4. The highest mean among the five new comparisons is 44.18 for SetCE adaptation. The paired difference for TAN minus this method is -0.98 [-3.31, +1.36] points.

The strongest comparator was selected after inspecting the development means. Its interval is exploratory. The tables show all five comparisons and their base scorers.

## What changes with the metric

QASPER has a stronger frozen comparator outside the five additions. Ettin reaches 17.97 on Complete@3. Its gap to hybrid TAN is uncertain, with TAN minus Ettin at +1.66 [−4.40, +7.72]. Ettin also retrieves more of the union of annotated evidence, with a 4.27 point recall advantage.

On MuSiQue, the SetCE adaptation retrieves all required paragraphs more often on three- and four-hop questions. Hybrid TAN scores above SetCE on two-hop questions. These are descriptive subgroups. At a budget of four, partial coverage favors TAN over SetCE on F1 by +1.30 [+0.09, +2.46] and on recall by +2.13 [+0.63, +3.57]. A reader that requires every supporting paragraph may favor a different ranking from one that can use partial evidence.

The most direct test of learning is the hybrid against equal transfer. The Complete differences are −1.38 [−4.78, +1.75] on QASPER and +0.14 [−0.86, +1.14] on MuSiQue. Neither interval separates learned from equal weighting.

## Evaluation

- QASPER uses 2,098 training questions and 888 validation questions from 276 papers, with 40,973 candidate slots. Complete@3 and Complete@5 require one full uniquely aligned two- or three-paragraph reference. Only 217 questions from 155 papers qualify. F1, recall and nDCG cover all 888.
- MuSiQue-Ans uses 19,938 training questions and 2,417 development questions, with 48,315 candidate slots. Complete@4 and Complete@5 require all supporting paragraphs. All 2,417 qualify. Clustering by the first decomposition component gives 1,749 groups and can miss other overlap.
- Scores range from 0 to 100. F1 and recall use the union of annotated evidence. nDCG uses binary relevance at 10. Complete@5 measures sensitivity to a larger cutoff on the same ordering. For set methods the order after the selected set depends on the fallback ranking.
- Fitted rows show the mean across seeds 42, 73, 101, 151 and 211. SD is the sample standard deviation of the five Complete@K scores. Each frozen scorer and the deterministic BEAR proxy ran once.
- The last column gives hybrid TAN minus each external comparison in percentage points, with a paired percentile 95% interval from 10,000 draws of seeds and question clusters. The frozen outputs stay fixed. The [separate within-TAN report](../hybrid/README.md) gives contrasts for the architectural controls. No multiplicity correction was applied.

## QASPER

| Method | Complete@3 | SD | F1@3 | Recall@3 | nDCG@10 | Complete@5 | TAN difference on Complete@3 [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid TAN | 19.63 | 2.13 | 29.57 | 45.24 | 52.99 | 35.21 | — |
| Equal transfer | 21.01 | 1.48 | 29.49 | 45.08 | 53.03 | 36.31 | — |
| Fixed mix | 19.45 | 1.28 | 29.23 | 44.90 | 52.53 | 35.58 | — |
| MiniLM cosine | 7.37 | — | 21.82 | 33.99 | 41.31 | 18.43 | +12.26 [+7.55, +17.19] |
| Contriever dot product | 8.76 | — | 23.35 | 36.61 | 44.35 | 16.13 | +10.88 [+5.77, +16.12] |
| BGE-M3 dense | 13.82 | — | 28.52 | 44.80 | 50.34 | 23.96 | +5.81 [+0.60, +10.98] |
| Ettin 32M | 17.97 | — | 31.36 | 49.51 | 55.99 | 32.26 | +1.66 [-4.40, +7.72] |
| CAGE adaptation | 7.83 | 0.33 | 22.68 | 35.30 | 42.78 | 18.62 | +11.80 [+7.16, +16.68] |
| BEAR retrieval proxy | 13.82 | — | 28.92 | 46.31 | 51.17 | 26.73 | +5.81 [+0.28, +11.40] |
| ParaSet adaptation | 14.47 | 1.89 | 21.48 | 32.68 | 42.83 | 22.03 | +5.16 [+0.48, +10.00] |
| SetCE adaptation | 2.21 | 1.19 | 9.75 | 14.75 | 26.75 | 6.54 | +17.42 [+12.51, +22.71] |
| ParaSet followed by SetCE | 12.63 | 1.89 | 21.42 | 32.95 | 36.51 | 17.05 | +7.00 [+2.22, +12.13] |

## MuSiQue-Ans

| Method | Complete@4 | SD | F1@4 | Recall@4 | nDCG@10 | Complete@5 | TAN difference on Complete@4 [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid TAN | 43.20 | 1.10 | 55.49 | 72.06 | 80.77 | 52.10 | — |
| Equal transfer | 43.06 | 0.66 | 55.52 | 72.08 | 81.01 | 51.49 | — |
| Fixed mix | 41.55 | 1.22 | 55.05 | 71.47 | 80.89 | 50.07 | — |
| MiniLM cosine | 22.47 | — | 45.18 | 58.99 | 70.70 | 28.38 | +20.74 [+18.34, +23.18] |
| Contriever dot product | 25.03 | — | 46.57 | 60.51 | 71.07 | 33.88 | +18.17 [+15.66, +20.71] |
| BGE-M3 dense | 30.86 | — | 49.35 | 64.53 | 75.59 | 39.06 | +12.34 [+9.85, +14.88] |
| Ettin 32M | 36.91 | — | 52.94 | 69.02 | 79.82 | 44.15 | +6.30 [+3.55, +8.99] |
| CAGE adaptation | 22.18 | 0.08 | 44.88 | 58.63 | 70.35 | 28.59 | +21.03 [+18.60, +23.46] |
| BEAR retrieval proxy | 34.71 | — | 52.04 | 67.86 | 77.64 | 41.95 | +8.49 [+5.75, +11.17] |
| ParaSet adaptation | 20.94 | 0.69 | 39.29 | 51.17 | 63.36 | 27.89 | +22.26 [+19.94, +24.59] |
| SetCE adaptation | 44.18 | 0.63 | 54.19 | 69.94 | 71.08 | 49.13 | -0.98 [-3.31, +1.36] |
| ParaSet followed by SetCE | 32.93 | 1.11 | 47.75 | 62.05 | 68.72 | 39.55 | +10.28 [+7.95, +12.52] |

## MuSiQue by number of hops

| Hops | Questions | Hybrid TAN | Equal transfer | CAGE | BEAR proxy | ParaSet | SetCE | ParaSet followed by SetCE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1252 | 60.35 | 60.40 | 35.30 | 51.60 | 32.78 | 56.61 | 47.86 |
| 3 | 760 | 32.03 | 31.87 | 11.03 | 23.55 | 9.34 | 36.55 | 19.21 |
| 4 | 405 | 11.16 | 10.47 | 2.52 | 3.46 | 6.12 | 20.05 | 12.49 |

Each method column reports Complete@4. Hop counts enter the analysis after scoring.

| Hops | Hybrid minus SetCE | Hybrid minus fixed mix | Hybrid minus equal transfer |
|---|---:|---:|---:|
| 2 | +3.74 [+0.65, +6.69] | +1.98 [+0.50, +3.50] | −0.05 [−1.20, +1.08] |
| 3 | −4.53 [−9.57, +0.54] | +1.05 [−1.43, +3.36] | +0.16 [−1.75, +2.09] |
| 4 | −8.89 [−13.84, −4.05] | +1.78 [+0.35, +3.38] | +0.69 [−0.65, +2.27] |

The post-hoc intervals resample first-component clusters and seeds within each subgroup. These subgroup comparisons suggest a follow-up on longer evidence chains. A fresh evaluation is needed to test for an interaction between the method and the number of hops.

## Can the reranker recover a full evidence set?

We checked whether **any single proposal** among the up to ten ParaSet candidates contained a full reference. This upper bound uses gold labels after prediction. It cannot be deployed as a ranking method.

| Dataset | Eligible question–seed pairs | Proposal ceiling | First proposal | After SetCE | Successes gained | Successes lost |
|---|---:|---:|---:|---:|---:|---:|
| QASPER | 1,085 | 32.81 | 14.47 | 12.63 | 41 | 61 |
| MuSiQue | 12,085 | 43.88 | 20.94 | 32.93 | 1,699 | 251 |

On QASPER, SetCE picked a complete set in 137 of 356 cases where a complete proposal was available. On MuSiQue, it did so in 3,979 of 5,303 cases. The MuSiQue ceiling for this proposal list is slightly below standalone SetCE at 44.18. Improving the reranker alone cannot close the entire gap there. The counts pool five runs of each question and are descriptive.

[Selection diagnostics](selection.json) include the counts for each seed and the subgroup intervals. To repeat them, put both training exports and the two comparison ZIPs in the same directory using their original filenames. Point the analysis argument to the report produced from those same archives.

```sh
python retrieval/analyze_selection.py --runs runs/archives --analysis runs/paired.json --out runs/selection.json
```

## How the comparisons differ from the papers

- [CAGE, Qi et al.](https://aclanthology.org/2026.findings-emnlp.1254/) uses MiniLM relevance and a relational graph encoder. We fit for 50 epochs per question using all candidates, spaCy en_core_web_lg 3.7.1 and a nearest-antecedent heuristic. The paper uses a five-item shortlist. A shortlist experiment is needed to separate graph quality from pool size.
- [BEAR, Sun et al.](https://aclanthology.org/2026.emnlp-main.1348/) motivates the hierarchy and expansion rule. We use BGE-M3, centroid summaries, an Ettin selector and paragraph budgets. These choices omit generated summaries, the original language-model selection, token budgeting and answer generation. This row measures a retrieval proxy only.
- [ParaSet and SetCE, Song and Lee](https://arxiv.org/abs/2607.05712v2) motivate joint selection. ParaSet uses frozen Contriever representations and six training epochs. Search uses beam width two and a fixed final set size. SetCE initializes the joint encoder from MiniLM, trains for one epoch per dataset and caps each input at 192 tokens. The original DeBERTa-v3 and ListCE pretraining stage are omitted. Standalone search and rescoring up to ten ParaSet proposals share one fitted SetCE per dataset and seed.
- The low QASPER SetCE score warrants a targeted check of truncation, proposal coverage and pretraining. A poor result here cannot establish a limitation of the published method.

## Reproducibility checks

The primary export supplies every standalone ParaSet ranking and the first SetCE and CAGE runs. The supplement regenerates proposals for the other four seeds, fits the additional SetCE models and reruns CAGE. We check source digests, labels, pool order, finite scores, rank permutations, proposal membership and agreement of the two uses of each SetCE checkpoint.

- QASPER had 0 changed rankings and 0 changed selected sets in 3,552 question-seed replays.
- MuSiQue-Ans had 0 changed rankings and 0 changed selected sets in 9,668 question-seed replays.

The primary comparison used 9 GPU calls with 319.65 seconds of measured function time. The four-seed supplement used 10 GPU calls with 716.41 seconds of measured function time. These durations include different stages of training and evaluation. They exclude queueing and CPU graph preparation and cannot serve as per-query latency or billing totals.

## What would strengthen a submission

Freeze the protocol before a fresh evaluation. Compare learned transfer to the equal-weight control with paired intervals. Match the original baseline encoders, training and shortlist budgets where available. Measure end-to-end latency, peak memory and downstream answer quality under a shared reader. The present study measures evidence retrieval on development data only.
