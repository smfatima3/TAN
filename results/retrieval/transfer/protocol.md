# Measuring learned transfer in paragraph evidence retrieval

This follow-up (H5) uses previously inspected development sets. The design follows the [earlier five-seed results](../comparisons/README.md). We specify the comparisons here before starting the new GPU fits. All evidence is exploratory and requires independent evaluation before a generalization claim.

## Questions and measurements

1. **Four-hop retrieval.** Compare learned three-step transfer with the previous H3 hybrid on MuSiQue-Ans Complete@4, restricted to the 405 four-hop questions (216 first-component clusters). Report the matching SetCE adaptation as an external reference. Compare with H5 learned one-step transfer to isolate the change in the walk.
2. **Learned transfer.** Compare learned and equal three-step transfer at the same depth, graph, training schedule and parameter count. Report this contrast on four-hop MuSiQue, all MuSiQue and QASPER. A higher mean alone is weak evidence. Report the paired interval and number of positive seed differences.
3. **Robustness.** Check the other hop counts, the full MuSiQue-Ans development set and QASPER validation. Report tradeoffs rather than selecting the best depth by dataset after training. Report the learning-by-depth interaction, both marginal effects, and interventions that change the transition rule only at inference.

A four-hop question requires four support paragraphs. Three transitions can connect four passages, but no single explicit path is decoded. A repeated node after three steps is permitted. Separately count questions with a directed path covering a gold set in any order. Compare the first three neighbors, all six and a width-matched random extension. This is an offline graph diagnostic. A path need not be present to rank the correct set, and its presence does not imply that TAN finds the set.

## What changes

- Keep the frozen all-MiniLM-L6-v2 encoder (384 dimensions, 256 tokens) and H3 mixed reader. The reader attends over the same three slots as before. The transfer graph retains those slots and adds up to three distinct neighbors using directed title mentions, title coverage, body overlap, rare shared terms outside the question and coverage of missing query terms. The model sees question and candidate text only, plus the structural features from the supplied document or pool.
- A separate 40 → 32 → 16 → 1 network scores outgoing edges. Its inputs include two sets of node features, both directional partner logits, relative base scores and 12 edge attributes. Reader scores entering this network are detached. The starting distribution is the softmax of the base scores and remains differentiable. Learned transitions use a masked softmax over bounded logits. Equal transitions distribute mass uniformly among valid destinations.
- At each subsequent step suppress the immediate reverse edge, renormalize, and retain mass at dead ends. For one step use the first destination marginal. For three steps average the three successive marginals with weights 0.5, 0.3 and 0.2. Add log(1 + n × received mass) to each paragraph's base score, with n the number of valid candidates.
- Keep the H3 ranking, partner (0.25), diversity (0.15) and set (0.15) objectives. Add partner supervision on reachable edges (0.25) in every condition. For MuSiQue training examples with four supports, also add 0.15 times the mean softplus of 0.5 plus the strongest negative score minus the weakest positive score. Training labels never enter the graph or inference inputs. The four-support objective is shared across all H5 modes. This design cannot isolate its individual effect.
- H3 used a narrower transfer graph, a different transfer gain, shared partner scores and different supervision. H5 minus H3 measures the combined change. The H5 factorial separates the depth rule and the weighting rule.

## Matched design

| H5 condition | Transitions | Weighting |
|---|---:|---|
| learned3 (primary) | 3 | trained sender |
| equal3 | 3 | uniform |
| learned1 | 1 | trained sender |
| equal1 | 1 | uniform |

Each cell has 29,505 trainable parameters. The equal-weight controls still train the sender with the auxiliary objective, but ignore its probabilities when ranking. For every dataset and condition, fit six epochs for each seed in 42, 73, 101, 151 and 211. AdamW uses a learning rate of 0.002, weight decay of 0.01, gradient clipping at 1 and batches of 32 (QASPER) or 256 (MuSiQue). This yields 40 independent training runs. Each learned3 checkpoint is also rescored with transfer disabled, with equal transfer at both depths and with one learned step. These are frozen interventions, separate from retraining.

## Population and uncertainty

- QASPER has 2,098 training and 888 validation questions. Complete@3 requires all members of at least one uniquely aligned two- or three-paragraph evidence set among the first three results. There are 217 eligible queries from 155 papers. A sensitivity analysis excludes queries with singleton evidence alternatives, leaving 115.
- MuSiQue-Ans has 19,938 training and 2,417 development questions. Complete@4 requires all supporting passages within the first four. There are 1,252 two-hop, 760 three-hop and 405 four-hop questions. Retrieval uses the supplied pool. No corpus-wide search or answer generation is evaluated.
- Use the same H3 scoring and tie handling for all methods. Report Complete@5 on the same eligible populations. Score union F1 and recall at the native budget and binary nDCG@10 on all questions. Scores are percentages. Differences are percentage points, normally learned3 minus the comparator.
- Reuse paired question and seed indices for each contrast. Calculate percentile 95% intervals from 10,000 paired draws of seeds and clusters (paper for QASPER, first decomposition component for MuSiQue). The latter grouping may miss shared components. Include question-level sensitivity intervals for MuSiQue Complete@4. No multiplicity correction is applied.
- Check the hashes of ordered candidate texts and validation labels against H3. Verify weight and score digests, replay all checkpoints on CPU using saved embeddings, independently recompute the four walk scores in float64 and sample 16 encoder outputs per dataset.

## Reproduction

Use Python 3.11 or 3.12 and a CUDA runtime for training. Start at the repository root with an empty work directory. Use a different directory when changing code or inputs. The runner resumes a partially completed run in place.

```sh
python -m pip install -r retrieval/evidence/train_requirements.txt "huggingface_hub>=0.26,<2"
python retrieval/h5_run.py --work runs/h5
python retrieval/verify_h5.py --work runs/h5 --runs runs/h5 --out runs/h5/audit.json
```

The runner writes one archive for each dataset. To score the 40 new fits alone and check validation graph coverage, run

```sh
python retrieval/analyze_h5.py --h5-only --runs runs/h5 --out runs/h5/standalone.json
python retrieval/h5_paths.py --work runs/h5 --out runs/h5/paths.json
```

To score against the earlier experiments, place the four matching reference archives in the same directory and run the command below. The [prior study](../../../retrieval/evidence/README.md) explains how to generate them. For regenerated references, pass `--reference` with the corresponding aggregate JSON produced by `analyze_repeats.py`. Recomputed predictions can vary slightly with hardware and software.

```sh
python retrieval/analyze_h5.py --runs runs/h5 --out runs/h5/analysis.json
python retrieval/diagnose_h5.py --runs runs/h5 --out runs/h5/diagnostics.json
```

The diagnostic script adds exploratory one-step contrasts, support counts and a sensitivity analysis for cross-platform ties. These were added after seeing the results. It also accepts the same `--reference` option.

## Replaying archives on a different platform

The original H5 run used NumPy 1.26.4 and PyTorch 2.9.1 on Linux. For a fresh replay, prepare inputs first with `python retrieval/h5_run.py --work runs/cache --prepare-only`. The default verifier requires exact graph equality. If TF-IDF ties change ordering, the following optional commands verify the tied alternatives with independent scalar arithmetic, regenerate the additional links from text, and run the same strict verifier on a new replay directory. The tie script rejects differences beyond 1e−14 and any unexplained changes in the added links.

```sh
python retrieval/h5_ties.py --work runs/cache --runs runs/h5 --out runs/replay
python retrieval/verify_h5.py --work runs/replay --runs runs/h5 --out runs/h5/replay.json
python retrieval/h5_paths.py --work runs/replay --out runs/h5/paths.json
```
