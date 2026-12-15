"""Colab experiment planning, integrity checks and restartable run directories."""
from pathlib import Path
import hashlib
import json
import platform
import tempfile

import numpy as np
import torch

from .metrics import score, targets
from .train import (indices_hash, parser, source_hashes, subset_indices, support_indices,
                    tokenize, train)

VARIANTS = ("dense", "self", "local", "knn")


def schedule(profile, task, seeds, extended=True):
    """Train matched controls, then vary one factor at a time on kNN."""
    if profile not in ("smoke", "pilot", "full") or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose a known profile and distinct seeds")
    smoke = profile == "smoke"
    go = task == "goemotions"
    length = (32 if go else 64) if smoke else (128 if go else 512)
    base = dict(dim=16 if smoke else 128, layers=1 if smoke else 2, heads=4, k=8,
                epochs={"smoke": 1, "pilot": 2, "full": 5}[profile],
                batch_size=16 if go or smoke else 8, max_length=length, balance=False,
                train_limit={"smoke": 128, "pilot": 2048, "full": None}[profile],
                validation_limit=128 if smoke else None, shots=None, subset_seed=123)
    runs = []

    def add(group, variant, seed, **delta):
        runs.append({"group": group, "task": task, "variant": variant, "seed": seed,
                     **base, **delta})

    for seed in seeds:
        for variant in VARIANTS:
            add("main", variant, seed)
        if not extended:
            continue
        if go:
            for variant in ("self", "knn"):
                add("weighted", variant, seed, balance=True)
        for k in ([4] if smoke else [4, 16, 32, 64]):
            add("k" + str(k), "knn", seed, k=k)
        # The rarest LEDGAR training class has 23 examples, GoEmotions has 77.
        shot_grid = [1, 5, 10, 25, 50] if go else [1, 5, 10, 20]
        for shots in ([1] if smoke else shot_grid):
            for variant in ("self", "knn"):
                add(f"shots{shots}", variant, seed, shots=shots, train_limit=None)
    return runs


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def run_one(spec, rows, source, out, device="cpu", test=False):
    """Publish only complete runs. An interrupted attempt is never reused as a result."""
    if test and (spec["validation_limit"] or spec["train_limit"]):
        raise ValueError("Pilot runs may not score test")
    out = Path(out)
    task = spec["task"]
    settings = {k: v for k, v in spec.items() if k not in ("group", "task")}
    request = {"spec": spec, "test": test, "source": source, "code": source_hashes(),
               "device": device, "torch": str(torch.__version__), "python": platform.python_version(),
               "hardware": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu"}
    path = out / f'{spec["group"]}-{spec["variant"]}-{spec["seed"]}'
    outputs = ["metrics.json", "best.pt", "validation.npz"] + (["test.npz"] if test else [])
    if path.exists():
        saved = json.loads((path / "complete.json").read_text(encoding="utf-8"))
        if saved["request"] != request:
            raise ValueError(f"Settings or source changed for {path}. Use a new experiment name.")
        for name in outputs:
            if file_digest(path / name) != saved["sha256"][name]:
                raise ValueError(f"Cached artifact failed verification: {path / name}")
        return path, json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".attempt-", dir=out) as temp:
        stage = Path(temp) / "run"
        args = parser().parse_args([task, "--out", str(stage), "--device", device])
        for k, v in settings.items():
            if not hasattr(args, k):
                raise ValueError("Unknown trainer option " + k)
            setattr(args, k, v)
        args.test = test
        report = train(args, rows, source)
        ids = (support_indices(rows["train"], task, args.shots, args.subset_seed) if args.shots
               else subset_indices(len(rows["train"]), args.train_limit, args.subset_seed))
        if indices_hash(ids) != report["train_indices_sha256"]:
            raise ValueError("Training row fingerprint differs")
        for split in ("validation", "test") if test else ("validation",):
            indices = subset_indices(len(rows[split]), args.validation_limit if split == "validation"
                                     else None, args.subset_seed)
            truth = targets([rows[split][i] for i in indices], task)
            with np.load(stage / (split + ".npz"), allow_pickle=False) as predictions:
                if not np.array_equal(predictions["truth"], truth):
                    raise ValueError("Prediction file does not follow the selected split order")
                actual = score(truth, predictions["scores"], report["validation"]["threshold"])
                if actual["macro_f1"] != report[split]["macro_f1"]:
                    raise ValueError("Prediction file disagrees with reported score")
        record = {"request": request, "sha256": {f: file_digest(stage / f) for f in outputs}}
        (stage / "complete.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        stage.rename(path)
    return path, report


def length_audit(rows, max_length, k, split="validation"):
    """Compare casefolded token prefixes before vocabulary mapping, leaving splits intact."""
    def digest(tokens):
        return hashlib.sha256(json.dumps(tokens[:max_length]).encode()).digest()
    seen = {digest(tokenize(row["text"])) for row in rows["train"]}
    sequences = [tokenize(row["text"]) for row in rows[split]]
    repeated = [digest(seq) for seq in sequences]
    return {"split": split, "max_length": max_length, "k": k, "examples": len(sequences),
            "distinct_prefixes_in_train": len(set(repeated) & seen),
            "examples_with_train_prefix": sum(d in seen for d in repeated),
            "clipped": sum(len(seq) > max_length for seq in sequences),
            "all_neighbors_fit": sum(min(len(seq), max_length) <= k + 1 for seq in sequences)}
