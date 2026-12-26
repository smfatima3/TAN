# Does it matter which passage sends relevance?

On HotpotQA distractor, one learned transfer step retrieved both supporting passages in the first four for **94.93%** of development questions. The gain over assigning each destination a score shared by all sources was **4.46 percentage points** (paired 95% interval +4.06 to +4.88). The corresponding gain was **5.37** on MuSiQue-Ans and **1.29** on QASPER, where the interval included zero.

The [protocol](protocol.md) fixes the controls and primary cutoffs. The [original 40 fits](../transfer/README.md) informed our choice of one step for the follow-up. We kept the graph, reader and training recipe fixed for the transfer comparisons. Destination uses a different sender with four additional parameters. It can use a destination’s features and relative base score but cannot change its preference between two shared destinations depending on the source. Lexical uses the affinity that built the graph. Equal-1 distributes each source’s mass equally over its neighbors.

## Complete retrieval

A question is complete when at least one eligible reference set is entirely within the top K. Results average five seeds. Differences use unrounded values. Intervals resample question clusters and seeds together across methods in 10,000 paired draws. They do not account for model selection or multiple comparisons.

| Dataset and budget | Model | Complete (%) | TAN-1 minus model, points [95% interval] | Seeds won by TAN-1 |
| --- | --- | ---: | ---: | ---: |
| MuSiQue-Ans @4 | TAN-1 | 48.61 | — | — |
| MuSiQue-Ans @4 | Equal-1 | 43.44 | +5.16 [+3.96, +6.39] | 5/5 |
| MuSiQue-Ans @4 | Destination | 43.24 | +5.37 [+4.31, +6.44] | 5/5 |
| MuSiQue-Ans @4 | Lexical | 46.19 | +2.42 [+1.21, +3.58] | 5/5 |
| MuSiQue-Ans @4 | Joint search | 32.26 | +16.34 [+13.97, +18.62] | 5/5 |
| QASPER @3 | TAN-1 | 20.55 | — | — |
| QASPER @3 | Equal-1 | 19.17 | +1.38 [-1.12, +3.98] | 4/5 |
| QASPER @3 | Destination | 19.26 | +1.29 [-1.20, +3.84] | 3/5 |
| QASPER @3 | Lexical | 17.79 | +2.76 [-0.19, +5.85] | 5/5 |
| HotpotQA @4 | TAN-1 | 94.93 | — | — |
| HotpotQA @4 | Equal-1 | 90.63 | +4.29 [+3.84, +4.75] | 5/5 |
| HotpotQA @4 | Destination | 90.46 | +4.46 [+4.06, +4.88] | 5/5 |

The 40 new fits consist of 15 on MuSiQue (Destination, Lexical, joint), 10 on QASPER (Destination, Lexical) and 15 on HotpotQA (TAN-1, Equal-1, Destination). Other entries reuse the initial checkpoints. MuSiQue covers all 2,417 development questions, QASPER covers 217 eligible validation questions for completeness and 888 for paragraph metrics. All evaluations use supplied pools.

* **HotpotQA.** We trained on a deterministic 20,000-question sample and evaluated all 7,405 distractor development questions. Removing 37 pools in which every candidate fits leaves 94.90% for TAN-1 and 90.41% for Destination. At the exploratory two-passage cutoff, TAN-1 reaches 81.54% against 68.45% for Destination. An [exploratory overlap check](overlap.json) on 916 questions with no exact title-and-body match for any candidate in the sampled training pools gives 94.02% for TAN-1, 90.22% for Equal-1 and 90.09% for Destination. The difference from Destination is +3.93 points [2.75, 5.13]. These results concern separately trained models. They do not measure zero-shot performance, answer generation or corpus retrieval.
* **MuSiQue.** The lexical control closes part of the gap. With four required supports and only four slots, TAN-1 reaches 13.43% and Lexical 12.20%. The difference is uncertain (−0.06 to +2.72 points). The earlier [token-level SetCE adaptation](../comparisons/README.md) reaches 20.05% in that group. The new joint control uses a different, passage-level score and cached 256-token MiniLM inputs. It tests exact search over all 11,687,789 four-element subsets per development pass. It is a SetCE-inspired adaptation. Its low score cannot establish a general disadvantage of joint search.
* **QASPER.** None of the three primary differences from TAN-1 on this dataset excludes zero.
* **Starting distribution.** Keeping TAN-1 logits and transitions fixed at inference, spreading mass uniformly reduces MuSiQue completeness to 42.95%. Shuffling the mass within questions over 128 permutations per seed gives 41.33%. The shuffling loss is 7.28 points [6.21, 8.39]. This intervention tests where relevance starts. It leaves base scores inside the transition model intact.

## Ranking cost

| Model | Trainable parameters | Batch time (ms) | Peak additional MiB |
| --- | ---: | ---: | ---: |
| Destination | 29,509 | 3.878 | 4.24 |
| TAN-1 | 29,505 | 4.071 | 4.24 |
| Lexical | 29,505 | 3.864 | 4.24 |
| Joint search | 27,649 | 6.308 | 176.98 |

These are measurements on **one cached MuSiQue batch** of 32 size-sorted queries and 615 passages, padded to width 20. Each checkpoint had three warm-ups and ten synchronized trials. We report the median of five seed medians and incremental peak tensor allocation above the resident inputs and model. This excludes tokenization, encoding and host transfer. Other raw batch measurements in the JSON are diagnostics only. In particular the 32 shortest HotpotQA pools have at most four passages each. Do not extrapolate those measurements to full development sets.

Four NVIDIA RTX PRO 6000 Blackwell 48 GB partition allocations took 329.4 measured seconds for the follow-up, excluding CPU preparation, queueing and export. The 40 checkpoints were reloaded independently on CPU. The timing data come from the original GPU runs.

## Audit and reproduction

* [All aggregate scores, per-seed values, intervals and budget sweeps](summary.json)
* [Initial models with starting-mass interventions and budget sweeps](diagnostics.json)
* [Checkpoint replay, including exhaustive joint selection](audit.json)
* [Source and input hashes, GPU call records and timing samples](provenance.json)

From the repository root, run the following CPU checks with the retrieval dependencies installed.

```sh
python tools/verify_transfer.py
python -m unittest discover -s retrieval -p 'test_*[56]*.py'
```

To replay the full study from the original private archives, place TAN-h5-musique.zip, TAN-h5-qasper.zip and TAN-h6-40.zip together in runs/. The diagnostics command needs the four earlier comparison archives as well. The passage overlap check uses the pinned HotpotQA parquet files from the training cache.

```sh
python retrieval/verify_h6.py --archive runs/TAN-h6-40.zip --runs runs --out replay/audit.json --threads 2
python retrieval/analyze_h6.py --runs runs --source retrieval --out replay/followup
python retrieval/h6_diagnostics.py --runs runs --historical --out replay/diagnostics
python retrieval/h6_overlap.py --raw runs/h6/raw --scores replay/followup --out replay/overlap.json
```

See [training code](../../../retrieval/h6_run.py), [original experiments](../../../retrieval/h5_run.py), [joint control](../../../retrieval/h6_setce.py) and [new benchmark](../../../retrieval/h6_hotpot.py). The public report omits checkpoints, individual predictions and the two question-level examples from the diagnostic export.
