# What the reference model measures

## One block of the gated model

```mermaid
flowchart LR
  X["Token states X"] --> A["Full multi-head attention C"]
  X --> Z["Linear projection Z"]
  Z --> N["Find valid neighbors and average their Z values"]
  N --> T["Linear, layer norm, ReLU and dropout T"]
  T --> G["G = sigmoid of a linear map of C and T"]
  A --> G
  G --> M["Mix G × C + (1 − G) × T"]
  A --> M
  T --> M
  M --> R["Dropout, residual and layer norm"]
  X --> R
  R --> O["FFN, dropout, residual and layer norm"]
```

For projected token i, the `knn` branch uses Euclidean distance to select up to k other valid tokens within that example. It averages the **selected projected values** and encodes the mean. Gradients flow through the values. Hard index selection has no gradient. The neighborhood is shared across attention heads within a layer. Each layer has separate weights.

A single valid token falls back to itself. Padded positions contribute neither keys nor neighbors nor pooled values. If an entire example is masked, the representation is zero and the output equals the classifier bias. After the last block, masked mean pooling and a linear classifier produce logits.

The `self` and `local` branches change only the neighbor rule. Dense attention remains present in all variants. With sequence length n and width d, the pairwise distance computation and full attention each require work proportional to n²d. Restricting the number of neighbors after computing all distances does not eliminate the pairwise search. The current local control also ranks an all-pairs position matrix.

## Measurements

```sh
python -m tan.benchmark --device cpu --lengths 128 512 1024 2048 4096 --threads 2 --batch-size 1 --warmup 3 --iterations 10
```

An illustrative CPU run with random weights and synthetic unpadded inputs gave the following median forward times in milliseconds. See the [raw timings and environment](../results/cpu-inference.json). The model has one layer, width 64, four heads and k = 8. The position table spans the longest input for all measurements.

| Tokens | Dense | Self | Local | kNN |
|---:|---:|---:|---:|---:|
| 128 | 2.26 | 2.06 | 4.50 | 4.17 |
| 512 | 9.88 | 10.21 | 22.88 | 16.99 |
| 1,024 | 34.63 | 41.80 | 83.69 | 57.99 |
| 2,048 | 173.37 | 160.40 | 380.11 | 218.68 |
| 4,096 | 747.42 | 582.61 | 1,371.03 | 958.11 |

The kNN path was slower than dense in this sweep. Results depend on hardware, operating system load and kernel selection. The benchmark excludes data preparation, backward and optimizer work. It synchronizes CUDA when used and reports peak allocated CUDA bytes. CPU memory is unmeasured. These timings do not test language understanding.

## Paragraph retrieval check

The [QASPER validation check](../results/qasper-validation.json) ranks the paragraphs of each paper using a separate TF-IDF vocabulary. It scored 888 of 1,005 questions, including 166 with only part of the annotated evidence matched. Unmatched questions and those without usable text evidence are counted in the output. Run it from the repository root with the following command.

```sh
python -c "from tan.qasper import evaluate; print(evaluate('.cache'))"
```

| Recall at three paragraphs | Body only | With headings | Shuffled headings |
|---|---:|---:|---:|
| All scored questions | 29.72% | 30.55% | 29.07% |
| Body over 4,096 tokens | 28.12% | 27.92% | 26.64% |

Heading text gave a small descriptive gain overall that did not persist in the longest bin. This diagnostic uses a single shuffle and no TAN weights. The [notebook](../notebooks/TAN_experiments.ipynb) runs it alongside a separate synthetic H₀ check and matched classification experiments. The recent-model manifest records the pinned revision timestamps, which may be later than the first weight upload.

## Open experiments, in order

1. **Isolate the neighborhood effect.** Retrain all four variants with matched token budgets and seeds. Predefine kNN minus self as the main comparison. Track per-class support, threshold, prediction density, train loss and the number of distinct examples. Include a constant predictor and the full-text linear baseline. Report failures and raw per-seed scores.
2. **Test structure.** Adapt the classifier to paragraph evidence selection on [QASPER](https://aclanthology.org/2021.naacl-main.365/). Keep papers disjoint. Compare intact headings with shuffled headings and random edges matched for degree and distance. Score evidence F1 by document length and distance to evidence. The current classifiers do not implement this task.
3. **Separate geometry from topology.** Compare projected neighbors with actual zero-dimensional persistence over a specified filtration. Include matched distance-only summaries and test cases with known merge scales. Avoid attributing effects to persistent homology without this experiment.
4. **Measure routing separately.** Build candidates before any all-pairs operation. Track maximum bucket occupancy, recall of dense attention mass, sorting cost, full-step latency, throughput and memory. Compare against optimized dense and local attention on identical examples. Use [Reformer](https://arxiv.org/abs/2001.04451) and [Routing Transformer](https://aclanthology.org/2021.tacl-1.4/) to situate the routing design.

Release a manifest with source revision, settings, hardware, splits, seeds and a command for each row. Keep per-example predictions local unless distribution is permitted. A negative comparison is useful when the resources and failure modes are documented.
