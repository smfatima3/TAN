# Classification pilots

These are short **validation-only** experiments. The [full-split linear SVM scores](../../README.md#independent-text-baselines) are separate. Individual JSON files record the original data revision and split checks, configuration, source hashes, epoch history and run environment.

* `pilot-*` contains the GoEmotions training checks for fixed TAN and Self on two seeds without reweighting. The early threshold grid allowed constant predictions. These diagnostics predate the revised grid.
* `weighted-*` uses class balancing and an expanded threshold grid on the same two seeds. [Paired comparison](weighted-comparison.json) shows the aggregate scores. Keep the weighted and unweighted protocols separate.
* [LEDGAR](ledgar-pilot.json) checks the training path on a small subset.

The implementation at [86e0f02](https://github.com/smfatima3/TAN/commit/86e0f02056242dd64dddc4dbb4508be206ae8e1b) supports the weighted pilot. From the repository root, run the command below for both `knn` and `self`, with seeds 42 and 73. Give each run its own output path.

```sh
python -m tan.train goemotions --balance --variant knn --out runs/weighted-knn-42 --seed 42 --device cpu --epochs 2 --batch-size 32 --layers 1 --dim 32 --max-length 48 --train-limit 2048
python -m tan.compare runs/weighted-self-42 runs/weighted-self-73 runs/weighted-knn-42 runs/weighted-knn-73
```
