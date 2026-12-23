# Learned transfer for complete evidence retrieval

[Design and commands](protocol.md) · [Paired results](analysis.json) · [Checkpoint audit](audit.json) · [Path counts](paths.json) · [Colab](https://colab.research.google.com/github/smfatima3/TAN/blob/main/notebooks/TAN_transfer.ipynb)

**Learning the transition weights helped on MuSiQue-Ans.** The planned three-step model gained 4.87 percentage points over the matched equal-weight control. The gain was positive for each of five seeds. One learned step achieved the highest mean, 48.61%. On QASPER the difference between weighting rules was inconclusive.

## How often did the first K passages include a full evidence set?

Each entry is a percentage averaged over five training seeds. Complete@3 on QASPER uses 217 eligible questions out of 888. Complete@4 covers all 2,417 MuSiQue-Ans questions, including 405 four-hop questions. The three hop columns subdivide MuSiQue. All comparisons use the same ordered validation pools.

| Ranking | QASPER | MuSiQue | 2-hop | 3-hop | 4-hop |
|---|---:|---:|---:|---:|---:|
| H3 hybrid | 19.63 | 43.20 | 60.35 | 32.03 | 11.16 |
| H3 equal | 21.01 | 43.06 | 60.40 | 31.87 | 10.47 |
| SetCE adaptation | 2.21 | 44.18 | 56.61 | 36.55 | 20.05 |
| H5 equal, one step | 19.17 | 43.44 | 60.99 | 32.13 | 10.42 |
| H5 learned, one step | 20.55 | 48.61 | 67.16 | 36.79 | 13.43 |
| H5 equal, three steps | 19.45 | 42.75 | 60.03 | 31.50 | 10.42 |
| H5 learned, three steps | 20.65 | 47.61 | 65.91 | 36.24 | 12.40 |

The [earlier study](../comparisons/README.md) describes the other baselines and their costs. SetCE here is an independent MiniLM adaptation with shorter inputs and no ListCE pretraining. It does not reproduce the published system. The comparison with H3 changes multiple parts of the model at once.

## Which changes helped?

Each of the first six differences subtracts the indicated retrained control from H5 learned three-step transfer. The last three rows report effects across the full 2 × 2 design. Intervals are paired 95% percentile estimates from 10,000 draws over question clusters and seeds. Units are percentage points.

| Comparison | MuSiQue 4-hop | MuSiQue overall | QASPER |
|---|---:|---:|---:|
| H3 hybrid | +1.23 [-0.74, +3.20] | +4.41 [+3.23, +5.60] | +1.01 [-1.86, +4.06] |
| H3 equal | +1.93 [-0.05, +3.99] | +4.55 [+3.52, +5.65] | -0.37 [-2.84, +1.99] |
| SetCE adaptation | -7.65 [-12.98, -2.57] | +3.43 [+1.05, +5.83] | +18.43 [+13.78, +23.41] |
| H5 equal, one step | +1.98 [+0.39, +3.71] | +4.17 [+3.16, +5.20] | +1.47 [-0.56, +3.60] |
| H5 learned, one step | -1.04 [-2.71, +0.37] | -0.99 [-1.82, -0.23] | +0.09 [-1.84, +2.14] |
| H5 equal, three steps | +1.98 [+0.42, +3.59] | +4.87 [+3.68, +6.09] | +1.20 [-0.98, +3.46] |
| Learned minus equal, both depths | +2.49 [+0.99, +4.34] | +5.01 [+3.92, +6.13] | +1.29 [-0.59, +3.29] |
| Three minus one step, both weightings | -0.52 [-1.43, +0.34] | -0.84 [-1.39, -0.32] | +0.18 [-1.26, +1.62] |
| Learning × depth interaction | -1.04 [-3.18, +0.97] | -0.30 [-1.35, +0.65] | -0.18 [-2.80, +2.50] |

On MuSiQue, one learned transition beat three in all five seeds. The mean advantage was 0.99 points. On QASPER, excluding questions that also allow singleton evidence left 115 questions. The learned3 advantage over equal3 fell to +0.35 points [−2.91, +3.94]. Use the full paired results to distinguish this sensitivity check from the main sample.

### Change only the inference rule

Each row uses the same five learned3 checkpoints per benchmark. Turning off transfer retains the co-trained reader. The differences here measure reliance on transfer at inference and cannot substitute for separate training.

| Ranking | QASPER | MuSiQue | 2-hop | 3-hop | 4-hop |
|---|---:|---:|---:|---:|---:|
| Transfer off | 16.77 | 39.50 | 56.25 | 28.39 | 8.59 |
| Equal, one step | 19.35 | 43.24 | 60.72 | 32.21 | 9.93 |
| Equal, three steps | 18.62 | 42.07 | 59.47 | 30.79 | 9.43 |
| Learned, one step | 21.20 | 48.30 | 66.95 | 36.39 | 12.99 |
| Learned, three steps | 20.65 | 47.61 | 65.91 | 36.24 | 12.40 |

With the trained reader held fixed, switching from learned to equal three-step transfer reduced MuSiQue Complete@4 by 5.54 points [4.58, 6.55]. Disabling transfer reduced it by 8.11 points [6.74, 9.52]. Reducing the learned walk to one step improved the result by 0.69 points [0.10, 1.29].

## What changed in the graph?

We checked whether a directed path can visit all members of a reference set in any order. The random control keeps the original three reader links and samples three more destinations per source without replacement. The table reports question counts. Random counts are means over 512 draws.

| Sample | Eligible | Original three | Three + random | Three + lexical |
|---|---:|---:|---:|---:|
| QASPER | 217 | 137 | 152.0 | 166 |
| MuSiQue | 2417 | 1235 | 1721.6 | 2070 |
| 2-hop | 1252 | 848 | 985.4 | 1150 |
| 3-hop | 760 | 273 | 473.8 | 597 |
| 4-hop | 405 | 114 | 262.4 | 323 |

On four-hop questions, the fraction with a path rose from 28.15% to 79.75%. Random extension reached 64.79%. Path coverage checks connectivity using gold annotations after the graph is fixed. It cannot establish that the top four passages form the right set or that the model recovered the order of the supporting passages.

## Why is full coverage harder with four supports?

The four-slot budget allows two distractors when two passages are required, one when three are required, and none when four are required. This matters because TAN ranks individual paragraphs after aggregating messages. Even if a valid path exists, the ranking rule does not enforce joint selection of its members.

Across the 405 four-support questions and five seeds, the planned model retrieved an average of 2.51 of the four supports. Of 1,774 incomplete rankings, 802 missed one support (45.2%) and 972 missed two or more (54.8%). Only 190 became complete by admitting rank five. SetCE had lower mean support recall but more full sets. This suggests a joint selection problem. It does not identify the causal contribution of any single error source.

The following counts pool 2,025 question–seed pairs per method. The last column counts incomplete rankings that first became complete at position five.

| Method | All four | Three | Two | One | None | Completed at five |
|---|---:|---:|---:|---:|---:|---:|
| H3 hybrid | 226 | 664 | 758 | 363 | 14 | 157 |
| H3 equal | 212 | 685 | 779 | 335 | 14 | 155 |
| SetCE adaptation | 406 | 616 | 525 | 408 | 70 | 78 |
| H5 equal, one step | 211 | 675 | 782 | 342 | 15 | 181 |
| H5 learned, one step | 272 | 801 | 708 | 235 | 9 | 181 |
| H5 equal, three steps | 211 | 674 | 790 | 335 | 15 | 166 |
| H5 learned, three steps | 251 | 802 | 717 | 244 | 11 | 190 |

### Exploratory one-step comparisons

These [follow-up checks](diagnostics.json) were added after inspecting the new results. The three-step method remains the planned primary comparison.

| One learned step minus | MuSiQue overall | MuSiQue 4-hop | QASPER |
|---|---:|---:|---:|
| One equal step | +5.16 [+3.96, +6.39] | +3.01 [+1.12, +5.63] | +1.38 [-1.12, +3.98] |
| H3 hybrid | +5.40 [+4.04, +6.69] | +2.27 [+0.53, +4.32] | +0.92 [-1.67, +3.64] |
| SetCE adaptation | +4.43 [+2.04, +6.85] | -6.62 [-12.07, -1.17] | +18.34 [+13.81, +23.20] |

## Other retrieval metrics

SD measures seed variability for Complete@K. Complete@5 uses the same eligible references. F1 and recall use the union of evidence at K, and nDCG uses binary relevance at 10. These three metrics use every question in the indicated sample.

### QASPER · K = 3

| Method | Complete@K | SD | Complete@5 | F1 | Recall | nDCG |
|---|---:|---:|---:|---:|---:|---:|
| H3 hybrid | 19.63 | 2.13 | 35.21 | 29.57 | 45.24 | 52.99 |
| H3 equal | 21.01 | 1.48 | 36.31 | 29.49 | 45.08 | 53.03 |
| SetCE adaptation | 2.21 | 1.19 | 6.54 | 9.75 | 14.75 | 26.75 |
| H5 equal, one step | 19.17 | 1.44 | 35.94 | 29.47 | 45.05 | 53.12 |
| H5 learned, one step | 20.55 | 0.90 | 36.31 | 29.95 | 45.72 | 53.12 |
| H5 equal, three steps | 19.45 | 1.32 | 35.76 | 29.60 | 45.30 | 53.16 |
| H5 learned, three steps | 20.65 | 0.89 | 37.05 | 30.17 | 46.08 | 53.45 |

### MuSiQue · K = 4

| Method | Complete@K | SD | Complete@5 | F1 | Recall | nDCG |
|---|---:|---:|---:|---:|---:|---:|
| H3 hybrid | 43.20 | 1.10 | 52.10 | 55.49 | 72.06 | 80.77 |
| H3 equal | 43.06 | 0.66 | 51.49 | 55.52 | 72.08 | 81.01 |
| SetCE adaptation | 44.18 | 0.63 | 49.13 | 54.19 | 69.94 | 71.08 |
| H5 equal, one step | 43.44 | 1.11 | 52.66 | 55.54 | 72.14 | 81.64 |
| H5 learned, one step | 48.61 | 0.63 | 57.16 | 58.34 | 75.70 | 84.15 |
| H5 equal, three steps | 42.75 | 1.40 | 51.49 | 55.45 | 71.98 | 81.46 |
| H5 learned, three steps | 47.61 | 0.81 | 56.67 | 57.90 | 75.11 | 83.78 |

### MuSiQue four-hop · K = 4

| Method | Complete@K | SD | Complete@5 | F1 | Recall | nDCG |
|---|---:|---:|---:|---:|---:|---:|
| H3 hybrid | 11.16 | 1.59 | 18.91 | 58.95 | 58.95 | 78.00 |
| H3 equal | 10.47 | 1.15 | 18.12 | 59.21 | 59.21 | 78.65 |
| SetCE adaptation | 20.05 | 1.58 | 23.90 | 60.86 | 60.86 | 70.16 |
| H5 equal, one step | 10.42 | 1.72 | 19.36 | 58.95 | 58.95 | 78.67 |
| H5 learned, one step | 13.43 | 1.68 | 22.37 | 63.48 | 63.48 | 81.74 |
| H5 equal, three steps | 10.42 | 1.33 | 18.62 | 59.02 | 59.02 | 78.59 |
| H5 learned, three steps | 12.40 | 1.20 | 21.78 | 62.81 | 62.81 | 81.77 |

## Audit and scope

The [original design](https://github.com/smfatima3/TAN/blob/c03d900d52fcfc245b4bc56db4476f27db7c899e/results/retrieval/transfer/protocol.md) was committed before these fits. Each of the four configurations has 29,505 trainable parameters and uses the same features, losses and six-epoch schedule. The model receives no gold hop count or support flags at inference.

Both datasets took 3 GPU calls and 274.1 measured seconds combined, including encoding and fitting. This excludes CPU input preparation and queue time. The measurements describe the full run and cannot estimate per-query inference latency.

| Dataset | CPU replays | Largest replay error | Largest walk error | Largest mass error | Minimum encoder cosine |
|---|---:|---:|---:|---:|---:|
| qasper | 20 | 2.19e-05 | 1.76e-05 | 1.19e-07 | 0.9999999 |
| musique | 20 | 2.24e-05 | 2.27e-05 | 1.61e-07 | 0.9999998 |

The CPU replay uses the archived validation vectors and reloads every checkpoint. A separate float64 implementation checks the four transition rules on every candidate. The encoder check recomputes 16 vectors per dataset. Run `python tools/verify_transfer.py` to check the public hashes, means, differences and counts. Recomputing the paired intervals and replaying weights requires prediction archives. The [notebook](../../../notebooks/TAN_transfer.ipynb) can generate new ones from public inputs.

Cross-platform TF-IDF ties changed the order or membership of reader links in 70 of 48,315 MuSiQue candidate rows spanning 15 questions. The [tie report](ties.json) checks the two orderings independently using scalar TF-IDF. They had identical similarity values at every affected rank. We used the archived tie order to regenerate the lexical links and attributes, then required exact agreement for all six links on every fit. All H5 arms share this graph. Excluding the 15 questions whose reader links differed from H3 changed the three-step gain over H3 from +4.41 to +4.40 points. Four of these questions were in the four-support subset.

These are development-set results after earlier inspection. The intervals have no multiplicity adjustment. The first decomposition component only partially models dependence between MuSiQue questions. A claim about unseen data requires an untouched evaluation. The experiment measures supplied-pool retrieval and does not measure open-domain retrieval or answer accuracy.
