"""Post hoc order intervention on ten frozen HotpotQA TAN-1 models.

After crossover_h9.py, use --folder EXTRACTED_RUN --out REPORT with the same
report directory and saved inputs. For a NumPy check run --replay REPORT
with scores.npz, crossover.npz, order.npz and order.json in REPORT.
The 95% intervals are descriptive. This is outside the four primary contrasts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_h9 import ENCODERS, SEEDS, limits, metrics, require
from crossover_h9 import matches


def recover(folder, target, threads):
    import torch
    from safetensors.torch import load_file
    import verify_h9 as audit
    from frozen_order import intervene

    torch.set_num_threads(threads)
    scores = audit.arrays(folder / "scores.npz")
    graph = audit.arrays(folder / "holdout.npz")
    valid = audit.validate(json.loads((folder / "holdout.json").read_bytes()), graph, scores)
    lengths, edges = scores["lengths"], graph["edges"]
    packed = {"source_sha256": np.frombuffer(bytes.fromhex(audit.digest(folder / "scores.npz")), np.uint8),
              "seeds": np.array(SEEDS)}
    offsets = np.r_[0, lengths.cumsum()]
    with torch.inference_mode():
        for enc in ENCODERS:
            vectors = np.load(folder / (enc + ".npy"), mmap_mode="r", allow_pickle=False)
            ranks, changes = [], []
            for i, seed in enumerate(SEEDS):
                path = folder / "checkpoints" / f"{enc}_tan_{seed}.safetensors"
                info = json.loads(path.with_suffix(".json").read_bytes())
                require((info["encoder"], info["arm"], info["seed"]) == (enc, "tan", seed)
                        and info["checkpoint"] == audit.digest(path), "Wrong checkpoint")
                net = audit.Ranker(384, "learned1").eval()
                net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
                base = np.full(int(offsets[-1]), np.nan)
                logits = np.full(edges.shape, np.nan)
                for sl, args in audit.inputs(graph, vectors, valid):
                    mask = args[3]
                    flat = slice(int(offsets[sl.start]), int(offsets[min(sl.stop, len(valid))]))
                    out = net(*args)
                    require(np.array_equal(args[-2][mask].numpy(), edges[flat])
                            and torch.equal(out["live"], args[-2] >= 0), "Misaligned graph")
                    base[flat] = out["base"][mask].numpy()
                    logits[flat] = out["edge_logits"].masked_fill(~out["live"], 0.)[mask].numpy()
                require(np.isfinite(base).all() and np.max(np.abs(logits)) <= 3., "Invalid output")
                # Only permute the probabilities. Do not softmax the shared scores.
                free, ordered, stats = intervene(lengths, edges, base, logits, "weighted_logit")
                padded = np.zeros(valid.shape)
                padded[valid] = free
                check = audit.differences(scores[enc + "_tan"][i], padded, valid, scores["y"])
                require(check["max_score_error"] <= audit.SCORE_TOL
                        and not check["order_changes"], "Native CPU ranking differs")
                padded[valid] = ordered
                ranks.append(np.argsort(-np.where(valid, padded, -np.inf), axis=1,
                                       kind="stable")[:, :4].astype(np.uint8))
                changes.append(stats["changed_rows"])
                print(enc, seed, "changed rows", changes[-1], flush=True)
            packed[enc] = np.stack(ranks)
            packed[enc + "_changes"] = np.array(changes)
    np.savez_compressed(target, **packed)


def completions(ranks, y, lengths):
    """Compute both success flags from distinct, ordered, within-pool candidate IDs."""
    require(ranks.shape == (len(SEEDS), len(y), 4) and ranks.dtype.kind in "iu"
            and np.all((ranks >= 0) & (ranks < lengths[None, :, None]))
            and np.all(np.diff(np.sort(ranks.astype(int), axis=-1), axis=-1) > 0),
            "Invalid top four")
    hits = np.take_along_axis(y[None, ...], ranks, axis=-1)
    return 100. * (np.cumsum(hits, axis=-1)[..., [1, 3]] == 2)


def summarize(scores, data, crossover, repeats=10_000):
    y, lengths = scores["y"], scores["lengths"]
    mask = np.arange(10) < lengths[:, None]
    require(np.array_equal(data["seeds"], SEEDS) and np.array_equal(scores["seeds"], SEEDS)
            and y.shape == mask.shape and np.isin(y, [0, 1]).all()
            and np.all(y.sum(1) == 2) and not y[~mask].any(), "Invalid reference data")
    require(all(np.array_equal(crossover[k], scores[k]) for k in ("y", "seeds", "lengths", "cluster"))
            and np.array_equal(crossover["source_sha256"], data["source_sha256"]),
            "Mismatched crossover data")
    report = dict(analysis="Exploratory. TAN checkpoints only. Native minus reordered and reordered minus weighted, in points.",
                  bootstrap="Marginal 95% intervals. Resample paired seeds and question clusters.",
                  draws=repeats, questions=len(lengths), sources=int(lengths.sum()),
                  seeds=list(SEEDS), encoders={})
    for enc in ENCODERS:
        native = metrics(scores[enc + "_tan"], y, mask)[..., :2]
        ordered = completions(data[enc], y, lengths)
        shared = metrics(crossover[enc + "_FS"], y, mask)[..., :2]
        require(np.array_equal(metrics(crossover[enc + "_FF"], y, mask)[..., :2], native),
                "Mismatched native decisions")
        delta = np.concatenate((native - ordered, ordered - shared), axis=-1)
        ci = limits(delta, scores["cluster"], repeats)
        counts = data[enc + "_changes"]
        require(counts.shape == (len(SEEDS),) and np.all((counts >= 0) & (counts <= lengths.sum())),
                "Bad row counts")
        section = report["encoders"][enc] = {"rows_changed_per_fit": counts.tolist()}
        for j, k in enumerate((2, 4)):
            section[f"complete{k}"] = dict(native=float(native[..., j].mean()),
                                           reordered=float(ordered[..., j].mean()),
                                           points=float(delta[..., j].mean()),
                                           seed_points=delta[..., j].mean(1).tolist(),
                                           ci95=ci[1:3, j].tolist(),
                                           weighted_inference=float(shared[..., j].mean()),
                                           reordered_minus_weighted=dict(
                                               points=float(delta[..., j+2].mean()),
                                               ci95=ci[1:3, j+2].tolist()))
    return report


def run(out, folder=None, threads=2):
    if folder:
        out.mkdir(exist_ok=True, parents=True)
        recover(folder, out / "order.npz", threads)
    source = (folder or out) / "scores.npz"
    with np.load(source, allow_pickle=False) as scores, np.load(out / "order.npz", allow_pickle=False) as data:
        require(data["source_sha256"].tobytes() == hashlib.sha256(source.read_bytes()).digest(),
                "Wrong source archive")
        with np.load(out / "crossover.npz", allow_pickle=False) as crossover:
            report = summarize(scores, data, crossover)
    dest = out / "order.json"
    if folder:
        dest.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    else:
        require(matches(report, json.loads(dest.read_bytes())), "Order analysis mismatch")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--folder", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if bool(args.out) != bool(args.folder):
        parser.error("Use --out only with --folder")
    run(args.out or args.replay, args.folder, args.threads)
