# Historical code

The active implementation and runnable experiment commands are in the [project README](../README.md). These snapshots are kept for inspection and do not participate in training or tests. Historical dependencies, device requirements and checkpoint formats vary.

## Why the earlier results are retired

The [historical aggregate observations](observations.json) preserve the numeric records behind the evaluation audit. Treat every entry as unvalidated. The saved TAN GoEmotions prediction count divided by predictions per example gives 43,410 examples. That matches the training split. The test split has 5,427 examples. The [old loader](submission/train_tan_goemotions.py#L348-L356) requested training examples for evaluation. The two few-shot series contain different observations and are identified by their number of settings. An empty comparison file was omitted.

From the repository root, run `python tools/check_legacy.py` with the classification requirements installed. This checks the denominator, reproduces the query-only gather with random inputs and exercises the failing LEDGAR contraction. No trained weights or corpus downloads are required. The [current experiments](../results/retrieval/README.md) have a separate evaluation protocol.

## Submission snapshot

The six Python files and MIT license in [submission](submission/) are byte-for-byte copies from revision `f46699202fc9d95b70951f2953a4f7cbb28db41d`. The empty model directory placeholder and two-line README are omitted.

| Script | Scope | Known limitation |
|---|---|---|
| [streamlined_topoformer.py](submission/streamlined_topoformer.py#L69-L88) | Backbone and bug classifier | Expanding the query along the gather axis repeats its own features for every neighbor. Both distance and attention stages are dense. |
| [topoformer_tasks.py](submission/topoformer_tasks.py) | Classification, QA, retrieval, ranking | Shares the old backbone. Validate label order and padding before use. |
| [train_tan_goemotions.py](submission/train_tan_goemotions.py#L348-L356) | GoEmotions | Requests train even for validation and test. The final training call never scores the test loader. Drops neutral. |
| [train_tan_agnews_long.py](submission/train_tan_agnews_long.py) | AG News | Length padding alone does not create long documents. |
| [tan_summarization_dataparallel.py](submission/tan_summarization_dataparallel.py) | BookSum | Check decoder special tokens and checkpoint selection before scoring. |
| [pubmed_tan.py](submission/pubmed_tan.py) | PubMed | Resolve device, head dimensions and class mappings across splits before reuse. |

## Retired experiments

Two earlier scripts remain available in Git history. The [LEDGAR DDP experiment](https://github.com/smfatima3/TAN/blob/23530a3d3851a2b34e361ffdd4f34236ea55f202/legacy/experiments/ledgar_ddp_eval.py#L326) can bypass masking after a tensor shape error. The [QMSum evaluator](https://github.com/smfatima3/TAN/blob/23530a3d3851a2b34e361ffdd4f34236ea55f202/legacy/experiments/qmsum_evaluation_v2.py) includes synthetic fallbacks and approximate metrics. Neither script contributes to the results reported here.

The [previous official tree](https://github.com/smfatima3/TAN/tree/ff69ebfd2b0cc49a247d54cd0d2bb5c01a66192d) retains older Topoformer variants, duplicate experiment suites, notebook helpers, synthetic datasets and earlier QMSum code. Git history preserves those files for anyone reproducing older work.
