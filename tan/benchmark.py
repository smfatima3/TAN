"""Time forward passes on synthetic tokens. No training or task evaluation."""

import argparse
import json
import platform
import statistics
import time

import torch

from .model import TANClassifier


VARIANTS = ("dense", "self", "local", "knn")


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


@torch.inference_mode()
def _measure(args, device, variant, length):
    # A common position table keeps model size constant across the length sweep.
    torch.manual_seed(args.seed)
    model = TANClassifier(
        vocab_size=args.vocab_size, num_labels=args.num_labels, dim=args.dim,
        layers=args.layers, heads=args.heads, k=args.k, max_length=max(args.lengths),
        variant=variant,
    ).eval().to(device)
    # Allocate identical inputs across variants, independently of initialization.
    rng = torch.Generator().manual_seed(args.seed)
    ids = torch.randint(args.vocab_size, (args.batch_size, length), generator=rng).to(device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    cuda = device.type == "cuda"
    for _ in range(args.warmup):
        model(ids, mask)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    samples_ms = []
    for _ in range(args.iterations):
        start = time.perf_counter_ns()
        model(ids, mask)
        if cuda:
            torch.cuda.synchronize(device)
        samples_ms.append((time.perf_counter_ns() - start) / 1e6)

    median = statistics.median(samples_ms)
    return {
        "status": "ok",
        "parameters": sum(p.numel() for p in model.parameters()),
        "median_ms": median,
        "tokens_per_second": args.batch_size * length * 1000 / median,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "samples_ms": samples_ms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--lengths", nargs="+", type=_positive, default=[64, 128, 256])
    parser.add_argument("--batch-size", type=_positive, default=2)
    parser.add_argument("--dim", type=_positive, default=64)
    parser.add_argument("--heads", type=_positive, default=4)
    parser.add_argument("--layers", type=_positive, default=1)
    parser.add_argument("--k", type=_positive, default=8)
    parser.add_argument("--vocab-size", type=_positive, default=30522)
    parser.add_argument("--num-labels", type=_positive, default=28)
    parser.add_argument("--threads", type=_positive, default=2)
    parser.add_argument("--warmup", type=_positive, default=3)
    parser.add_argument("--iterations", type=_positive, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.dim < 2 or args.dim % args.heads:
        parser.error("--dim must be at least 2 and divisible by --heads")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    report = {
        "scope": "Forward inference on unpadded synthetic tokens with random weights. Performance only.",
        "timing": "Wall time per batch, excluding input preparation and warmup. CUDA synchronized.",
        "memory": "Peak CUDA allocated bytes including resident model and inputs. Null on CPU.",
        "config": vars(args),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "cuda_build": torch.version.cuda,
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda"
            else platform.processor() or platform.machine(),
            "dtype": str(torch.get_default_dtype()),
        },
        "results": [],
    }
    for variant in args.variants:
        for length in args.lengths:
            row = {"variant": variant, "length": length}
            try:
                row.update(_measure(args, device, variant, length))
            except (MemoryError, torch.cuda.OutOfMemoryError):
                row["status"] = "oom"
            except RuntimeError as exc:
                # CPU allocator failures can surface as plain RuntimeError.
                if not any(s in str(exc).lower() for s in ("out of memory", "can't allocate memory")):
                    raise
                row["status"] = "oom"
            if row["status"] == "oom" and device.type == "cuda":
                torch.cuda.empty_cache()
            report["results"].append(row)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
