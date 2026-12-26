# Follow-up study on source-dependent relevance transfer

The first 40 matched fits selected one-step TAN for this follow-up. MuSiQue and QASPER informed design. We fix the following comparisons before inspecting any new model outcomes. The design is an extension of the matched study. This document is a record of choices, not a formal preregistration.

| Dataset | Primary endpoint | New fits | Models |
| --- | --- | ---: | --- |
| MuSiQue-Ans | Complete@4 | 15 | Destination, lexical, joint |
| QASPER | Complete@3 | 10 | Destination, lexical |
| HotpotQA distractor | Complete@4 | 15 | TAN-1, Equal-1, destination |

Use seeds 42, 73, 101, 151 and 211, six epochs, the last checkpoint and identical question pools within a dataset. Use archived TAN-1 and Equal-1 for the first two datasets. Keep their original three-step comparison in the paper. Retrain on the new dataset with the architecture and recipe fixed. This evaluates application to another benchmark with its own training data. It does not evaluate zero-shot transfer.

The principal mechanism comparison is TAN-1 minus destination-only weighting. The latter assigns one logit per destination from its twelve features and detached relative base score. The contextual reader still sees the pool, the graph still varies by source and each row normalizes separately. Its sender has 1,860 parameters compared with 1,856 in TAN. The lexical control softmaxes the original graph construction affinity at unit temperature. It preserves auxiliary training as in Equal-1.

The joint control uses one epoch of listwise warm-up and five more epochs with additional perturbed-set supervision. It enumerates all four-passage sets using cached 256-token MiniLM passage embeddings and full-text scalar features. This SetCE-inspired passage-level adaptation differs from both the token cross-encoder in the earlier study and the source system. Only its top-four set is optimized by joint search.

Sample 20,000 eligible HotpotQA training IDs by salted hash, removing pools smaller than four and excluding questions duplicated in development. Keep all 7,405 distractor development questions. Map the two annotated titles to passages, shuffle by content hash, disable position signals, and use the same unordered reader as on MuSiQue. Include the 37 questions with four or fewer candidates, and report a sensitivity analysis without them. The main contrasts here compare TAN-1 to both Equal-1 and destination-only weighting. Count complete sets among the first min(K,n) passages.

Use paired percentile intervals from 10,000 draws resampling question clusters and seeds. Cluster by paper, first decomposition component or normalized question, respectively for QASPER, MuSiQue and HotpotQA. Treat subgroup, cutoff and intervention analyses as exploratory. Report all outcomes irrespective of sign.

For efficiency use the same first 32 size-sorted MuSiQue validation queries, three warm-ups and ten synchronized repetitions per checkpoint. Include ranking from device-resident inputs and incremental peak tensor allocation. Exclude input preparation and encoding. Checkpoint replay and hash verification precede publication of results.
