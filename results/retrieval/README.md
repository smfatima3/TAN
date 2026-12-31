# Retrieval results

**[Choosing the second supporting passage](conditional/README.md)** · On fresh supplied pools, revised TAN retrieved both supports on **97.05%** of 2,000 2WikiMultiHopQA questions and **92.28%** of 3,000 HotpotQA questions. The matched control scored 95.52% and 91.43%. The revision improved all five seeds on each dataset. A separate hybrid still achieved higher means, and reader gains remain uncertain.

[Temperature controls and development studies](conditional/development.md) · [Offline checks and training](conditional/reproduce.md)

**[Shared order and answer quality](strength/README.md)** · Learning one temperature per source improves on unrestricted TAN-1 by 2.53 and 1.23 points in complete retrieval on the reused HotpotQA holdout, and by 0.76 and 0.48 points in answer F1. On passage-disjoint 2WikiMultiHopQA, only the MiniLM retrieval gain clears the adjusted threshold. Lexical trees lead there. The 60 training runs include 20 repeats of earlier configurations.

The [HotpotQA holdout study](holdout/README.md) compares source-specific transfer with relevance-weighted sharing on **10,000 held-out training-split questions**. With two slots, TAN-1 gains **0.79 points using MiniLM and 0.85 using BGE**. Both gains survive correction for four comparisons. At four slots, only the MiniLM interval excludes zero. The study also evaluates supervised lexical trees and an end-to-end fine-tuned cross-encoder.

[**Project overview and figure**](../../docs/evidence-retrieval.md) · [Holdout results](../../results/retrieval/holdout/README.md) · [MuSiQue budget analysis](../../results/retrieval/weighted/support_budget.json)

Does a source need to reverse its neighbors’ order? In an exploratory test on ten frozen models, imposing a common order while keeping each source’s probability values had no clear cost. With the order fixed, keeping those values improved two-slot coverage by 0.58 and 0.60 points over recomputing probabilities from shared scores.

The [10 weighted pooling experiments](weighted/README.md) compare TAN-1 with a model trained from scratch to share destination scores in proportion to source relevance. On development Complete@4, TAN-1 leads the weighted model by **0.21 percentage points on HotpotQA** (95% paired interval 0.03 to 0.40). On MuSiQue the difference is **−0.17 points** (−0.73 to 0.39). Weighting improves the shared model over simple averaging by 2.65 points on HotpotQA and 2.91 on MuSiQue.

The [25 targeted experiments](targeted/README.md) test whether a source passage should influence which neighbors receive its relevance. TAN-1 improved Complete@4 over a parameter-matched pooled control by **2.74 points on MuSiQue** and **2.86 on HotpotQA**. Exhaustive joint selection reduced coverage on MuSiQue.

On HotpotQA distractor, one learned transfer step retrieved both supporting passages in the first four for **94.93%** of development questions. The gain over assigning each destination a score shared by all sources was **4.46 percentage points** (paired 95% interval +4.06 to +4.88). The corresponding gain was **5.37** on MuSiQue-Ans and **1.29** on QASPER, where the interval included zero. [Follow-up results and controls](followup/README.md).

## Complete evidence sets

The [directed transfer experiment](transfer/README.md) tests how learned transition weights and walk length affect complete evidence retrieval. It includes a matched two-by-two comparison, validation graph diagnostics and an [independent Colab run](../../notebooks/TAN_transfer.ipynb).

[Hybrid TAN and controls](hybrid/README.md) and [CAGE, BEAR, ParaSet and SetCE](comparisons/README.md) evaluate full evidence coverage on QASPER and MuSiQue-Ans. See the [evidence notebook](../../notebooks/TAN_evidence_sets.ipynb) for the paired intervals and reproduction options. The QASPER complete-set outcome uses a subset of 217 eligible questions. Paragraph metrics cover all 888 validation questions.

## Earlier paragraph studies

**What changed?** A supervised ranker on frozen UltraBERT features improved on raw cosine similarity. Using learned neighbors gave no clear additional gain over the matched Self control. Adaptive TAN selected about 1.60 neighbors on average and showed no clear latency advantage.

These are within-document paragraph retrieval experiments. QASPER uses question-mean evidence F1 at three paragraphs. SQuAD uses mean reciprocal rank of the source paragraph in a supplied article. Tables below multiply the stored fractions by 100.

| Method | QASPER validation F1@3 | SQuAD development MRR | Source run |
|---|---:|---:|---|
| BM25 | 20.04 | 84.18 | Both |
| MiniLM cosine | 21.82 | 77.71 | Development |
| MiniLM + fixed TAN | 26.81 | 86.73 | Development |
| MiniLM + Self | 26.58 | 86.80 | Development |
| Granite R2 | 23.21 | 77.30 | Development |
| Bekko A8M | 25.48 | 84.44 | Development |
| Ettin 32M | 31.36 | 94.06 | Development |
| MPNet | 18.92 | — | Extension |
| HQDR, our reimplementation | 22.23 | — | Extension |
| UltraBERT cosine | 28.61 | 88.96 | Both |
| UltraBERT + Dense | 30.80 | 90.37 | Extension |
| UltraBERT + Self | 30.83 | 90.56 | Extension |
| UltraBERT + Local | 30.87 | 89.95 | Extension |
| UltraBERT + fixed TAN | 30.87 | 90.31 | Extension |
| UltraBERT + adaptive TAN | 30.81 | 90.15 | Extension |

## Reading the files

| Directory | Contents |
|---|---|
| [development](development/) | [72-fit plan](development/plan.json), [QASPER scores](development/validation-retrieval.csv), [SQuAD scores](development/squad_dev-retrieval.csv), seed rows, paired contrasts, heading and graph diagnostics. The 14 neural configurations use five seeds. Two trees fit once each. Seven fixed methods use no training. |
| [extension](extension/) | [30-run plan](extension/plan.json), [QASPER scores](extension/validation-retrieval.csv), [SQuAD scores](extension/squad_dev-retrieval.csv), [adaptive degree counts](extension/adaptive-degrees.csv), [training times](extension/training.csv) and [HQDR losses](extension/hqdr-losses.csv). Each of five HQDR runs includes two optimization stages. |
| [lexical](lexical/) | [Original protocol](lexical/run.json), [validation](lexical/validation-summary.json) and [test](lexical/test-summary.json) for an earlier lexical study. The test summary covers 1,309 questions in 408 papers. Its fixed TAN versus Self difference was −0.03 F1 points with a 95% interval of [−0.22, +0.16]. |

The separate validation summaries record different training runs. Keep their reported settings and seeds together. The two later studies have development results only. Neither includes new QASPER test scores. The MiniLM and UltraBERT comparisons across runs are descriptive.

## Interpretation and uncertainty

QASPER training uses 2,098 questions in 823 papers. Of 1,005 validation questions, 888 in 276 papers have matched evidence, including 166 with partial matches. The target is the union of aligned evidence paragraphs. It can contain alternative annotations. Complete coverage is impossible for 109 questions with more than three matched targets. The feasible multi-target diagnostic uses 293 questions with two or three targets, 178 of them spanning multiple sections.

SQuAD v1.1 development covers 10,570 questions from 48 articles. The rankers use no SQuAD supervision. Prior exposure of frozen encoders to SQuAD material is possible. This measures transfer of the downstream ranker.

* [QASPER contrasts](extension/validation-contrasts.csv) give adaptive minus fixed TAN of −0.05 F1 points [−0.29, +0.18]. Fixed TAN minus Self is +0.04 [−0.31, +0.38].
* [SQuAD contrasts](extension/squad_dev-contrasts.csv) give adaptive minus fixed TAN of −0.16 MRR points [−0.22, −0.09]. There were three small positive seed differences and two larger negative differences. The paired seed standard deviation was 0.33 points.
* The intervals resample entire documents 10,000 times, holding the fitted seeds fixed. They omit variation from retraining. Comparisons are exploratory and unadjusted for multiplicity. HQDR and the UltraBERT rankers use different encoders and inputs.

## Efficiency and verification

The [timing summary](extension/efficiency.csv) and [816 individual observations](extension/efficiency-trials.csv) cover 432 end-to-end, 240 ranker-only and 144 graph-only measurements. An NVIDIA L4 and one CPU thread processed eight documents per domain with three repeats each. On QASPER, adaptive and fixed TAN took 403.74 and 403.80 ms median end to end. The median graph step took 0.369 and 0.250 ms respectively. Repeated trials on a small fixed sample do not establish a general performance ordering. In the earlier development run, cached scores precluded cold timing. Those fields are blank by design.

[Paired timings](paired-timings.csv) compare three-repeat medians for each sampled document. Adaptive graph selection and pooling were slower on all 16 sampled documents. [Seed sensitivity](seed-sensitivity.csv) reports each paired difference and the mean after omitting that seed. The comparison columns are in score points.

Run `python tools/verify_results.py` from the repository root to verify the earlier lexical study and both development exports. The audit checks file digests, run configurations, score means, paired differences and timing statistics. It also recomputes all 145 seed comparisons and 48 paired timings from the extension tables. Individual text, row-level predictions and model weights stay outside Git. The aggregate tables alone cannot regenerate the bootstrap endpoints. See [training commands and model references](../../retrieval/README.md).
