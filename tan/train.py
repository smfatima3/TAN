"""Train a new classifier on pinned official splits. Test scoring is opt-in."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import sys

import numpy as np
import sklearn
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .data import load, SOURCES
from .metrics import N_LABELS, score, select_on_validation, targets
from .model import TANClassifier


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.casefold())


def vocabulary(train, size):
    counts = Counter(t for row in train for t in tokenize(row["text"]))
    # 0 is padding, 1 covers unknown tokens and empty strings.
    return {word: i for i, (word, _) in enumerate(counts.most_common(size - 2), 2)}


def positive_weights(train_rows):
    """Smoothed negative/positive odds, fitted to the training subset alone."""
    counts = torch.from_numpy(targets(train_rows, "goemotions")).sum(0)
    return (len(train_rows) - counts + 1) / (counts + 1)


def support_indices(rows, task, shots, seed):
    """Sample k positives per class, then take their deduplicated union."""
    if shots < 1:
        raise ValueError("shots must be positive")
    buckets = [[] for _ in range(N_LABELS[task])]
    for index, row in enumerate(rows):
        labels = row["labels"] if task == "goemotions" else [row["label"]]
        for label in set(labels):
            buckets[label].append(index)
    minimum = min(map(len, buckets))
    if minimum < shots:
        raise ValueError(f"Requested {shots} positives per label but the rarest has {minimum}")
    rng = random.Random(seed)
    return sorted({i for bucket in buckets for i in rng.sample(bucket, shots)})


def subset_indices(n, limit, seed):
    if limit is None:
        return list(range(n))
    if not 1 <= limit <= n:
        raise ValueError(f"Requested subset must be between 1 and {n} rows")
    return sorted(random.Random(seed).sample(range(n), limit))


def indices_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))}


def collate(examples):
    ids, labels = zip(*examples)
    tokens = pad_sequence(ids, batch_first=True, padding_value=0)
    return tokens, tokens.ne(0), torch.stack(labels)


def loader(rows, task, vocab, length, batch_size, shuffle, seed):
    y = torch.from_numpy(targets(rows, task))
    encoded = []
    for i, row in enumerate(rows):
        ids = [vocab.get(t, 1) for t in tokenize(row["text"])[:length]]
        encoded.append((torch.tensor(ids or [1]), y[i]))
    # Use the same minibatch order even if two models initialize differently.
    return DataLoader(encoded, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def predict(model, batches, device, multilabel):
    model.eval()
    predictions, truth = [], []
    for ids, mask, y in batches:
        logits = model(ids.to(device), mask.to(device))
        predictions.append((logits.sigmoid() if multilabel else logits.softmax(1)).cpu())
        truth.append(y)
    return torch.cat(truth).numpy(), torch.cat(predictions).numpy()


def train(args, rows, manifest):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    multi = args.task == "goemotions"
    if args.validation_limit is not None and args.test:
        raise ValueError("Validation subsets are for smoke checks only. Test is disabled.")
    if args.shots is not None:
        indices = support_indices(rows["train"], args.task, args.shots, args.subset_seed)
    else:
        indices = subset_indices(len(rows["train"]), args.train_limit, args.subset_seed)
    val_indices = subset_indices(len(rows["validation"]), args.validation_limit, args.subset_seed)
    train_rows = [rows["train"][i] for i in indices]
    val_rows = [rows["validation"][i] for i in val_indices]
    vocab = vocabulary(train_rows, args.vocab_size)

    def make_loader(data, shuffle=False):
        return loader(data, args.task, vocab, args.max_length, args.batch_size, shuffle, args.seed)

    train_batches = make_loader(train_rows, True)
    val_batches = make_loader(val_rows)
    config = dict(vocab_size=len(vocab) + 2, num_labels=N_LABELS[args.task], dim=args.dim,
                  heads=args.heads, layers=args.layers, max_length=args.max_length,
                  dropout=args.dropout, k=args.k, variant=args.variant)
    model = TANClassifier(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    weights = positive_weights(train_rows).to(device) if args.balance else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights) if multi else nn.CrossEntropyLoss()
    grid = [i / 100 for i in (1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50)] if multi else [None]
    if multi:
        grid.extend([0.55, 0.60, 0.65, 0.70, 0.80, 0.90])
    report = {
        "task": args.task, "source": manifest, "train_rows": len(train_rows),
        "model": config, "parameters": sum(p.numel() for p in model.parameters()),
        "seed": args.seed, "subset_seed": args.subset_seed, "epochs": args.epochs,
        "lr": args.lr, "batch_size": args.batch_size, "device": str(device),
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__,
                     "python": platform.python_version(), "sklearn": sklearn.__version__},
        "source_sha256": source_hashes(),
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "cuda_build": torch.version.cuda, "precision": str(torch.get_default_dtype()),
        "shots": args.shots, "train_indices_sha256": indices_hash(indices),
        "validation_rows": len(val_indices), "validation_indices_sha256": indices_hash(val_indices),
        "selection": "validation macro F1, first threshold and epoch on ties",
        "validation_grid": grid, "balance": args.balance, "history": [],
    }
    if args.shots:
        y = targets(train_rows, args.task)
        report["support_counts"] = (y.sum(0).astype(int) if multi else
                                    np.bincount(y, minlength=100)).tolist()
    args.out.mkdir(parents=True, exist_ok=False)
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, y in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(ids.to(device), mask.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(ids)
        y_val, p_val = predict(model, val_batches, device, multi)
        val = select_on_validation(y_val, p_val, grid)
        val.update(epoch=epoch, train_loss=total_loss / len(train_rows))
        report["history"].append(val)
        print(json.dumps(val), file=sys.stderr, flush=True)
        if best is None or val["macro_f1"] > best["macro_f1"]:
            best = val
            torch.save({"model": model.state_dict(), "config": config, "vocab": vocab,
                        "epoch": epoch, "threshold": best["threshold"]}, args.out / "best.pt")
            np.savez_compressed(args.out / "validation.npz", truth=y_val, scores=p_val)

    report["validation"] = best
    report["checkpoint_sha256"] = hashlib.sha256((args.out / "best.pt").read_bytes()).hexdigest()
    if args.test:
        checkpoint = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        y_test, p_test = predict(model, make_loader(rows["test"]), device, multi)
        report["test"] = score(y_test, p_test, checkpoint["threshold"])
        np.savez_compressed(args.out / "test.npz", truth=y_test, scores=p_test)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=SOURCES)
    p.add_argument("--variant", choices=("dense", "self", "local", "knn"), default="knn")
    p.add_argument("--out", required=True, type=Path, help="A new directory, e.g. runs/knn-42")
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--seed", type=int, default=42)
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--train-limit", type=int, help="Pilot on a random subset of train only")
    subset.add_argument("--shots", type=int, help="Union of k positives drawn per label from train")
    p.add_argument("--validation-limit", type=int, help="Validation sample size for smoke checks only")
    p.add_argument("--balance", action="store_true", help="Weight GoEmotions positives by smoothed train odds")
    p.add_argument("--subset-seed", type=int, default=123)
    p.add_argument("--vocab-size", type=int, default=30000)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--test", action="store_true", help="Score selected checkpoint on test once")
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output directory to avoid overwriting an earlier run")
    if min(args.epochs, args.batch_size) < 1 or args.vocab_size < 3 or args.lr <= 0:
        p.error("Set positive epochs, batch size and learning rate, and vocab size >= 3")
    if args.train_limit is not None and args.train_limit <= 0:
        p.error("--train-limit must be positive")
    if args.balance and args.task != "goemotions":
        p.error("--balance applies to GoEmotions only")
    report = train(args, *load(args.task, args.cache))
    print(json.dumps({s: report[s] for s in ("validation", "test") if s in report}, indent=2))


if __name__ == "__main__":
    main()
