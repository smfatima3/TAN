# Paragraph evidence retrieval

**[Choosing the second supporting passage](../results/retrieval/conditional/README.md)** · On fresh supplied pools, revised TAN retrieved both supports on **97.05%** of 2,000 2WikiMultiHopQA questions and **92.28%** of 3,000 HotpotQA questions. The matched control scored 95.52% and 91.43%. The revision improved all five seeds on each dataset. A separate hybrid still achieved higher means, and reader gains remain uncertain.

[Temperature controls and development studies](../results/retrieval/conditional/development.md) · [Offline checks and training](../results/retrieval/conditional/reproduce.md)

**[Shared order and answer quality](../results/retrieval/strength/README.md)** · Learning one temperature per source improves on unrestricted TAN-1 by 2.53 and 1.23 points in complete retrieval on the reused HotpotQA holdout, and by 0.76 and 0.48 points in answer F1. On passage-disjoint 2WikiMultiHopQA, only the MiniLM retrieval gain clears the adjusted threshold. Lexical trees lead there. The 60 training runs include 20 repeats of earlier configurations.

Start with the [project overview](../docs/evidence-retrieval.md) and [HotpotQA holdout instructions](../results/retrieval/holdout/README.md). The [order intervention](order_h9.py) works with the saved checkpoints and crossover. The [MuSiQue cutoff analysis](support_budget.py) reads the archived H7 and H8 score arrays.

The [25 targeted experiments](../results/retrieval/targeted/README.md) test whether a source passage should influence which neighbors receive its relevance. TAN-1 improved Complete@4 over a parameter-matched pooled control by **2.74 points on MuSiQue** and **2.86 on HotpotQA**. Exhaustive joint selection reduced coverage on MuSiQue.

The [one-step transfer study](../results/retrieval/followup/README.md) covers MuSiQue, HotpotQA distractor and QASPER, with [training](h6_run.py), [paired analysis](analyze_h6.py) and [checkpoint verification](verify_h6.py).

For the earlier QASPER and MuSiQue study, see [complete evidence set experiments](evidence/README.md), including hybrid TAN, matched controls and the recent baseline adaptations.

## Earlier paragraph ranking experiments

Rank every body paragraph in a supplied document for a question. The models train on [QASPER](https://aclanthology.org/2021.naacl-main.365/) and evaluate on scientific papers and a [SQuAD v1.1](https://aclanthology.org/D16-1264/) transfer task. See [recorded results and interpretations](../results/retrieval/README.md). The classifier in [tan](../tan/) is a separate task.

## Run locally

Use Python 3.11–3.13 in an isolated environment. Install PyTorch for your device. The offline checks use small fixtures. A GPU helps with the frozen encoders and the two-stage graph retriever. Run the following commands from the repository root.

```sh
cd retrieval
python -m pip install -r requirements.txt
python -m unittest discover -v
```

Choose a study. The code resolves the public data, checkpoints and tokenizers from pinned revisions and checks file hashes before use. Keep caches and weights local.

| Purpose | Command from this directory |
|---|---|
| Quick check of MiniLM and three frozen retrievers | `python expanded.py --profile smoke --recent dense` |
| Full development run, 72 fits including 2 trees | `python expanded.py --profile full --recent all` |
| Quick check of adaptive TAN and HQDR | `python extension.py --profile smoke` |
| Full extension, 30 models with 35 training stages | `python extension.py --profile full` |
| Earlier lexical study, 42 fits including 2 trees | `python lexical.py` |

The complete development run already includes the six heading-aware models and the two heading-removal controls. The separate lexical command is for investigating the earlier protocol. Its test data were examined in that study. All commands above default to development data. Use `--test` only after fixing the protocol. Further analysis of the same test split is exploratory.

The expanded study writes to `runs/`. Change `--root` to retain multiple runs with identical settings. Use `--profile baselines` to run just the fixed methods, or `--profile transfer` for the 40 heading-free training runs. The extension writes dated results to `experiments/` and restores compatible completed seed checkpoints. Use `--fresh` to refit or `--skip-timing` to omit the separate timing experiment. Both workflows accept `--cache` for a shared cache and export aggregate ZIPs. The lexical command writes scratch data to `run/` and summaries to `results/`.

## Experimental controls

* [study.py](study.py) implements a shared attention block. Self keeps the gate and uses the current paragraph. Local averages nearby positions. Fixed TAN averages the three closest eligible projected paragraphs. Adaptive TAN chooses the largest positive relative distance gap among the nearest four and retains one to three neighbors. A tied or unavailable gap falls back to up to three neighbors when no positive gap exists. Both graph routes compute all pairwise distances.
* [expanded.py](expanded.py) uses body-only, heading-aware and frozen [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) feature sets. The ranking controls include TF-IDF, BM25, MiniLM, [Granite R2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2), [Bekko](https://huggingface.co/hotchpotch/bekko-embedding-v1-a8m), [UltraBERT](https://huggingface.co/dmis-lab/UltraBERT-Embed-150M) and the optional [Ettin reranker](https://huggingface.co/cross-encoder/ettin-reranker-32m-v1). Use `--recent all` to include Ettin. See [the exact revisions](models.json).
* [extension.py](extension.py) feeds all five matched rankers eight lexical, length and position features plus two UltraBERT scores. One is the query–paragraph cosine. The second subtracts its mean within the candidate set. The encoder is frozen. A raw cosine control isolates the effect of adding a supervised ranker.
* [hqdr.py](hqdr.py) is an independent implementation of [Huang et al., 2026](https://aclanthology.org/2026.findings-acl.209/). It learns a three-layer graph attention encoder with soft quantization for 20 epochs and a retrieval head for five epochs. The fixed codebook uses [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) embeddings of 15,562 cleaned alphabetic tokens from the [Llama 2 tokenizer](hq_models.json). Implementation choices include self-loops, consecutive paragraph edges, four documents per batch, within-document structural negatives and ten semantic hard negatives. QASPER supplies titles and sections. SQuAD lacks section annotations, so the hierarchical comparison uses QASPER only.
* [efficiency.py](efficiency.py) times fresh scoring with loaded weights, the CPU ranker on prepared inputs and graph selection with pooling. The 18 end-to-end method/domain combinations use eight documents per domain, one question per document, one warm-up pass and three measured passes. The timing stage adds no training.

The code uses one shared copy of the data processing, scoring, training and inference modules for these studies. The [data audit](../tools/verify_results.py) checks saved results without downloading datasets or installing the training environment. The repository distributes no external model weights or raw corpora. Please review the upstream licenses before reuse.
