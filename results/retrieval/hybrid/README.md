# TAN hybrid evidence retrieval

[Run and verify the study](../../../retrieval/evidence/README.md) | [CAGE, BEAR, ParaSet and SetCE comparisons](../comparisons/README.md)

On MuSiQue-Ans development questions, adding relevance transfer to the fixed graph improved Complete@4 from **41.55 to 43.20** points. The estimated gain was **+1.65** with a 95% interval of **[+0.50, +2.75]**. The equal-transfer control reached 43.06. The experiment leaves open whether learning the transfer weights helps. On QASPER, the corresponding gain over fixed mix was +0.18 points with an interval spanning zero.

## What changed

The fixed mix uses learned attention to **read from** up to three neighbors. The hybrid adds one step in the other direction. Each paragraph **sends** its softmax relevance mass to those same neighbors using masked, normalized pair scores. If a paragraph receives mass m in a pool of n, its logit increases by 0.65 × log(1 + n × m). The update adds no trainable parameters. All seven TAN variants retain the global attention path and 27,649 trainable parameters on top of the same frozen MiniLM encoder.

The equal-transfer control uses equal weights only for this new step. It keeps the existing learned read attention. The last two rows in each model table modify the trained hybrid at inference, with identical weights and no retraining.

## Design

- Seven variants × five matched seeds (42, 73, 101, 151, 211) × two independently trained datasets give 70 six-epoch fits. An additional 20 inference interventions reuse the hybrid checkpoints. The four frozen 2026 checkpoints add eight dataset evaluations. BM25 is a deterministic lexical reference.
- [QASPER](https://aclanthology.org/2021.naacl-main.365/) uses 2,098 training and 888 validation questions with matched evidence. The primary outcome, Complete@3, covers at least one uniquely matched, two- or three-paragraph reference. Its denominator is 217 eligible questions from 155 papers. Complete@5 uses the same eligible subset. F1, recall and nDCG use 888 questions from 276 papers. The graph retains two closest positions and a TF-IDF neighbor outside them.
- [MuSiQue-Ans](https://aclanthology.org/2022.tacl-1.31/) uses 19,938 training and 2,417 validation questions from the [pinned data](https://huggingface.co/datasets/bdsaglam/musique/tree/22873a405dd809893b22ada0b499299fb612d2df). Complete@4 requires all labeled supports. Title and body are encoded together, positions are zeroed and candidates are deterministically shuffled without labels. The fixed graph uses three TF-IDF neighbors. Local adjacency is a permutation control. The variable third-link TAN arm learns the final destination after retaining the first two.
- For each question, ranking F1 and recall use the union of labeled evidence at the stated cutoff. nDCG uses binary relevance at 10. Complete@5 is a sensitivity check. Metrics are question means on a 0–100 scale, averaged over seeds for trained methods. A seeded permutation breaks ties. Candidate sets and passage budgets are held fixed within each dataset.
- The training loss combines union cross-entropy, partner supervision (0.25), a diversity penalty (0.15) and an unordered set coverage loss (0.15). AdamW uses a learning rate of 0.002, weight decay 0.01 and gradient norm clipping at 1. Batch sizes are 32 on QASPER and 256 on MuSiQue. Each frozen external checkpoint runs once in FP32. Dense encoders use 256 tokens, and Ettin uses up to 512 tokens per pair.
- Differences are hybrid minus comparator in percentage points. The 95% percentile intervals use 10,000 paired draws of seeds and clusters. Clusters are papers on QASPER and the first decomposition component on MuSiQue. Components capture some passage reuse, and other overlaps can remain. All comparisons are exploratory with no multiplicity correction. Neither benchmark was evaluated on a hidden test split.

## QASPER

| Method | Complete@3 | F1@3 | Recall@3 | nDCG@10 | Complete@5 |
|---|---:|---:|---:|---:|---:|
| BM25 | 5.99 | 20.04 | 32.11 | 39.52 | 12.90 |
| Granite R2 | 9.68 | 23.20 | 36.47 | 43.48 | 17.97 |
| Bekko A8M | 11.98 | 25.46 | 40.08 | 46.47 | 19.35 |
| UltraBERT 150M | 12.90 | 28.61 | 44.77 | 50.89 | 24.88 |
| Ettin 32M reranker | 17.97 | 31.36 | 49.51 | 55.99 | 32.26 |
| Self only | 15.02 | 29.05 | 44.71 | 52.61 | 29.31 |
| Local | 18.34 | 29.09 | 44.71 | 53.19 | 33.27 |
| Learned-space kNN | 16.04 | 29.57 | 45.58 | 53.38 | 31.80 |
| Fixed mix | 19.45 | 29.23 | 44.90 | 52.53 | 35.58 |
| TAN v2 | 16.96 | 29.35 | 45.37 | 53.11 | 31.52 |
| Fixed mix + equal transfer | 21.01 | 29.49 | 45.08 | 53.03 | 36.31 |
| **TAN hybrid** | 19.63 | 29.57 | 45.24 | 52.99 | 35.21 |
| Hybrid with equal transfer, frozen | 20.37 | 29.47 | 44.99 | 53.19 | 35.21 |
| Hybrid without transfer, frozen | 17.14 | 29.08 | 44.59 | 52.65 | 32.72 |

| Comparator | Δ Complete [95% interval] | Δ F1 [95% interval] | Seeds ahead on Complete |
|---|---:|---:|---:|
| TAN v2 | +2.67 [-0.74, +6.06] | +0.22 [-0.90, +1.34] | 4/5 |
| Fixed mix | +0.18 [-3.27, +3.48] | +0.34 [-0.78, +1.43] | 2/5 |
| Fixed mix + equal transfer | -1.38 [-4.78, +1.75] | +0.07 [-0.70, +0.85] | 1/5 |
| Self only | +4.61 [+0.66, +8.64] | +0.51 [-1.09, +1.99] | 5/5 |
| Hybrid without transfer, frozen | +2.49 [+0.00, +4.98] | +0.48 [-0.34, +1.25] | 5/5 |
| Hybrid with equal transfer, frozen | -0.74 [-2.35, +0.65] | +0.09 [-0.30, +0.49] | 1/5 |
| Ettin 32M reranker | +1.66 [-4.40, +7.72] | -1.79 [-3.86, +0.24] | frozen comparator |
| UltraBERT 150M | +6.73 [+1.25, +12.25] | +0.95 [-1.16, +3.00] | frozen comparator |
| Granite R2 | +9.95 [+5.02, +15.00] | +6.37 [+4.18, +8.47] | frozen comparator |
| Bekko A8M | +7.65 [+2.33, +13.11] | +4.11 [+2.02, +6.09] | frozen comparator |
| BM25 | +13.64 [+8.75, +18.64] | +9.52 [+7.42, +11.65] | frozen comparator |

Of the 217 eligible questions, 102 also have a clean one-paragraph alternative. Excluding these leaves 115 questions in 94 papers. Hybrid scores 20.35, fixed mix 19.48 and equal transfer 21.39. The hybrid gain over fixed mix is +0.87 points [−3.59, +5.00]. This post hoc check preserves the uncertainty.

## MuSiQue-Ans

| Method | Complete@4 | F1@4 | Recall@4 | nDCG@10 | Complete@5 |
|---|---:|---:|---:|---:|---:|
| BM25 | 12.83 | 35.33 | 45.96 | 56.41 | 17.09 |
| Granite R2 | 27.60 | 48.06 | 62.90 | 74.49 | 34.67 |
| Bekko A8M | 26.93 | 47.65 | 62.15 | 73.09 | 32.52 |
| UltraBERT 150M | 32.89 | 51.63 | 67.30 | 78.26 | 40.22 |
| Ettin 32M reranker | 36.91 | 52.94 | 69.02 | 79.82 | 44.15 |
| Self only | 33.09 | 51.44 | 66.68 | 78.02 | 42.27 |
| Local | 32.74 | 51.32 | 66.51 | 77.93 | 42.24 |
| Learned-space kNN | 33.14 | 51.56 | 66.80 | 78.02 | 42.27 |
| Fixed mix | 41.55 | 55.05 | 71.47 | 80.89 | 50.07 |
| TAN v2 | 36.29 | 52.97 | 68.71 | 79.72 | 45.82 |
| Fixed mix + equal transfer | 43.06 | 55.52 | 72.08 | 81.01 | 51.49 |
| **TAN hybrid** | 43.20 | 55.49 | 72.06 | 80.77 | 52.10 |
| Hybrid with equal transfer, frozen | 43.14 | 55.43 | 71.98 | 80.70 | 51.86 |
| Hybrid without transfer, frozen | 40.64 | 54.70 | 70.94 | 79.87 | 49.57 |

| Comparator | Δ Complete [95% interval] | Δ F1 [95% interval] | Seeds ahead on Complete |
|---|---:|---:|---:|
| TAN v2 | +6.91 [+5.28, +8.46] | +2.52 [+1.91, +3.09] | 5/5 |
| Fixed mix | +1.65 [+0.50, +2.75] | +0.44 [-0.10, +1.00] | 5/5 |
| Fixed mix + equal transfer | +0.14 [-0.86, +1.14] | -0.03 [-0.46, +0.39] | 3/5 |
| Self only | +10.11 [+8.24, +11.90] | +4.05 [+3.24, +4.81] | 5/5 |
| Hybrid without transfer, frozen | +2.57 [+1.51, +3.61] | +0.79 [+0.35, +1.22] | 5/5 |
| Hybrid with equal transfer, frozen | +0.06 [-0.48, +0.61] | +0.06 [-0.18, +0.31] | 3/5 |
| Ettin 32M reranker | +6.30 [+3.55, +8.99] | +2.55 [+1.41, +3.69] | frozen comparator |
| UltraBERT 150M | +10.31 [+7.67, +12.95] | +3.86 [+2.69, +5.02] | frozen comparator |
| Granite R2 | +15.61 [+13.14, +18.06] | +7.43 [+6.31, +8.53] | frozen comparator |
| Bekko A8M | +16.27 [+13.82, +18.78] | +7.84 [+6.67, +9.08] | frozen comparator |
| BM25 | +30.38 [+27.81, +32.96] | +20.16 [+18.72, +21.63] | frozen comparator |

| Hops | Questions | TAN v2 | Fixed mix | Equal transfer | Hybrid | Hybrid − mix [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1252 | 52.60 | 58.37 | 60.40 | 60.35 | +1.98 [+0.50, +3.50] |
| 3 | 760 | 24.63 | 30.97 | 31.87 | 32.03 | +1.05 [-1.43, +3.36] |
| 4 | 405 | 7.75 | 9.38 | 10.47 | 11.16 | +1.78 [+0.35, +3.38] |

The gain over fixed mix amounts to about 40 additional complete evidence sets per seed. The 95% interval from resampling questions instead of clusters is [+0.61, +2.69]. At five passages, hybrid exceeds fixed mix by +2.03 [+1.00, +3.03]. Four-hop coverage remains low at 11.16%.

## What the ablations establish

The comparison with TAN v2 changes both the third link and the transfer step. On MuSiQue the combined change improves Complete@4 by 6.91 points. Comparing against fixed mix isolates the effect of adding transfer during training and inference. Removing transfer at inference while holding the hybrid weights fixed reduces coverage by 2.57 points [1.51, 3.61]. Replacing learned transfer with equal weights at inference changes coverage by just 0.06 points in favor of the learned weights.

On QASPER the hybrid improves on a self-only neighborhood by 4.61 points [0.66, 8.64]. Equal transfer has the highest mean among the seven trained variants. The uncertainty around its advantage over the hybrid remains substantial.

End-to-end complexity still includes quadratic pairwise affinity and global attention. All results concern retrieval on development data. Claims about novel datasets, reader accuracy and end-to-end latency require separate evaluation.

## Frozen retrieval models

Ettin has the highest Complete score among the four frozen checkpoints on both benchmarks. It also has higher mean F1@3 and nDCG@10 than the supervised hybrid on QASPER. Training data and model sizes differ across systems, so the fixed-mix and equal-transfer ablations provide the clearest architectural comparisons.

The four matched frozen references are [Granite R2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2/tree/835ad14087e140460703cf0fae09f97d469d65c2) (May 18), [Ettin 32M](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1/tree/b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd) (May 19), [Bekko A8M](https://huggingface.co/hotchpotch/bekko-embedding-v1-a8m/tree/c721113d59a1d91b447450324f51c4b3332c924a) (August 5) and [UltraBERT 150M](https://huggingface.co/dmis-lab/UltraBERT-Embed-150M/tree/b06b36724c5417a1ec1b7863dd4fa542b74e4899) (October 16). Dates denote pinned checkpoint revisions in 2026.

## Reproduction and audit

Both exports passed file, label, graph, checkpoint structure, score alignment, mass conservation and source checks. The 70 fitted checkpoints are saved. Complete replay of training on a second GPU remains untested. The code matched the reference ModernBERT implementation on small CPU fixtures for three models and earlier saved CPU similarities for UltraBERT. External inputs were regenerated locally, including candidate order, and matched by digest. All reported scores were calculated from saved paragraph scores. Test data and answer generation were excluded.

Recorded GPU function times on NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb were 161.1 seconds for QASPER and 216.7 seconds for MuSiQue, including encoding and fitting. The external scoring calls took 90.8 seconds. Their combined duration was 468.5 seconds, about 7.8 minutes. These timers exclude CPU preparation, queueing and some Space overhead. They do not establish inference cost or precise account billing.

The machine-readable results cover [QASPER](qasper-analysis.json), [MuSiQue-Ans](musique-analysis.json) and [frozen baselines](external-analysis.json). The [QASPER audit](qasper-audit.json) and [MuSiQue-Ans audit](musique-audit.json) include checkpoint, prediction and graph hashes.
