"""Four-passage contrast training on MuSiQue using the H6 set scorer.

Both arms train a fresh set scorer and evaluate every four-element subset.
The tanjoint arm adds frozen, seed-matched TAN-1 passage logits during both
training and inference. It is an ensemble requiring an additional supervised
checkpoint. Only the new scorer is optimized. No validation ranking or gold
cardinality is used as a proposal or as a feature.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
from safetensors.torch import load, save_file
import torch

import h5_model
import h6_setce as prior
from h4_paraset import ranking_loss


MODES = ("joint4", "tanjoint")
K, EPOCHS, LR = prior.K, prior.EPOCHS, prior.LR
MARGIN, ADJACENT = prior.MARGIN, prior.ADJACENT
SCALE = .5


def _bytes(file):
    return file if isinstance(file, bytes) else Path(file).read_bytes()


def _backbone(mode, dim, path, device):
    if mode not in MODES:
        raise ValueError("Unknown joint mode")
    if mode == "joint4":
        return None, None
    if path is None:
        raise ValueError("tanjoint requires its frozen TAN-1 checkpoint")
    raw = _bytes(path)
    model = h5_model.Ranker(dim, "learned1")
    model.load_state_dict(load(raw), strict=True)
    return model.requires_grad_(False).eval().to(device), hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def _inputs(inputs, backbone):
    x, q, p, mask = inputs[:4]
    if x.shape[-1] != 12:
        raise ValueError("Expected twelve input features")
    if backbone is not None:
        # The extra column transports detached logits to the score function.
        # The trainable singleton network never reads this column.
        tan = backbone(*inputs)["logits"].masked_fill(~mask, 0.)
        x = torch.cat((x, tan[..., None]), dim=-1)
    return x, q, p, mask


class SetScorer(prior.SetScorer):
    def __init__(self, dim, mode):
        super().__init__(dim)
        if mode not in MODES:
            raise ValueError("Unknown joint mode")
        self.mode = mode

    def forward(self, x, q, p, mask):
        if x.shape[-1] != 12 + int(self.mode == "tanjoint"):
            raise ValueError("Frozen logit column and joint mode disagree")
        single, attention, values = super().forward(x[..., :12], q, p, mask)
        # H6 uses the first tensor to order members within the winning set
        # and its complement. Keep the last tensor for the raw listwise loss.
        total = single if self.mode == "joint4" else single + x[..., 12].detach()
        return total.masked_fill(~mask, -1e8), attention, values, single

    def score(self, cache, sets):
        # H6 adds the mean of cache[0] over members to the learned set term.
        # Use the same scale in both arms, including for the margin loss.
        return SCALE * super().score(cache[:3], sets)


@torch.no_grad()
def contrasts(y, mask, cosine, generator):
    """Uniformly complete the reference. Swap out each support in turn.

    Sample the replacement uniformly among the four highest query-cosine
    distractors outside the complete set (or all available if fewer than four).
    Slot 0 holds the complete set. Slots for non-support members have rank -1
    and contribute no gradient. Inputs must pass _validate_train first.
    """
    b = len(y)
    options = dict(device=y.device, generator=generator)
    keys = torch.rand(y.shape, **options).masked_fill(y.bool(), 2.).masked_fill(~mask, -1.)
    complete = keys.topk(K, dim=1).indices
    is_gold = y.gather(1, complete).bool()
    available = mask.scatter(1, complete, False)
    hard = cosine.masked_fill(~available, -torch.inf).argsort(
        dim=1, descending=True, stable=True)[:, :K]
    live = available.gather(1, hard)
    picks = torch.rand((b, K, K), **options).masked_fill(~live[:, None], -1.).argmax(2)
    replacements = hard.gather(1, picks)
    swap = torch.eye(K, dtype=torch.bool, device=y.device)[None] & is_gold[..., None]
    negatives = torch.where(swap, replacements[..., None], complete[:, None, :])
    sets = torch.cat((complete[:, None], negatives), dim=1).sort(dim=-1).values
    ranks = torch.cat((torch.zeros_like(is_gold[:, :1], dtype=torch.long),
                       2 * is_gold.long() - 1), dim=1)
    return sets, ranks


def _validate_train(train):
    tests = []
    for _, inputs, y, *_ in train:
        x, mask = inputs[0], inputs[3]
        if y.shape != mask.shape or x.shape[:2] != mask.shape or mask.dtype != torch.bool:
            raise ValueError("Misaligned training tensors")
        counts = y.sum(1)
        tests.append((((y == 1) | (y == 0)) & (mask | (y == 0))).all()
                     & ((counts >= 2) & (counts <= K) & (mask.sum(1) > K)).all()
                     & torch.isfinite(x[..., 10].masked_fill(~mask, 0.)).all())
    if not tests or not torch.stack(tests).all():
        raise ValueError("Need two to four live supports and at least five candidates")


def train_one(train, dim, mode, seed, device, backbone=None, epochs=EPOCHS):
    if epochs < 2 or (mode == "tanjoint") != (backbone is not None):
        raise ValueError("Invalid epoch count or frozen backbone")
    _validate_train(train)
    torch.manual_seed(seed)
    model = SetScorer(dim, mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01,
                            fused=True if torch.device(device).type == "cuda" else None)
    order = random.Random(seed)
    sampler = torch.Generator(device=device).manual_seed(seed)
    prepared = [(_inputs(inputs, backbone), y) for _, inputs, y, *_ in train]
    history = []
    for epoch in range(epochs):
        total, size = torch.zeros((), device=device), 0
        for inputs, y in order.sample(prepared, len(prepared)):
            opt.zero_grad(set_to_none=True)
            cache = model(*inputs)
            loss = -((cache[3].log_softmax(1) * y).sum(1) / y.sum(1)).mean()
            if epoch:
                # h5_data.load appends query-passage cosine at feature 10.
                sets, ranks = contrasts(y, inputs[3], inputs[0][..., 10], sampler)
                loss = loss + ranking_loss(model.score(cache, sets), ranks, ADJACENT, MARGIN)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += loss.detach() * len(y)
            size += len(y)
        history.append(float(total) / size)
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite joint training loss")
    return model.eval(), history


@torch.inference_mode()
def evaluate(model, val, rows, backbone=None):
    if model.training or (model.mode == "tanjoint") != (backbone is not None):
        raise ValueError("Invalid joint evaluation configuration")
    prepared = [(ids, _inputs(inputs, backbone)) for ids, inputs, *_ in val]
    return prior.evaluate(model, prepared, rows)


def replay(mode, weights, val, rows, tan_path=None, device="cpu"):
    """Reload saved trainable state and replay full search, accepting bytes or paths."""
    dim = rows[0]["p"].shape[-1]
    backbone, _ = _backbone(mode, dim, tan_path, device)
    model = SetScorer(dim, mode)
    model.load_state_dict(load(_bytes(weights)), strict=True)
    return evaluate(model.eval().to(device), val, rows, backbone)


@torch.inference_mode()
def benchmark(model, val, backbone=None):
    """Time complete ranking from resident inputs, including TAN when applicable."""
    inputs = tuple(t[:prior.SEARCH_BATCH] for t in val[0][1])
    device = inputs[0].device
    gpu = device.type == "cuda"
    for _ in range(3):
        prior.search(model, *_inputs(inputs, backbone))
    if gpu:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(10):
        start = time.perf_counter()
        prior.search(model, *_inputs(inputs, backbone))
        if gpu:
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.)
    peak = torch.cuda.max_memory_allocated(device) - baseline if gpu else None
    return dict(queries=len(inputs[0]), warmup=3, repeats=len(samples),
                median_ms=statistics.median(samples), samples_ms=samples,
                peak_extra_bytes=peak, device=str(device),
                candidates=int(inputs[3].sum()), padded_width=inputs[3].shape[1],
                includes_tan1=backbone is not None)


def fit(root, ds, mode, seed, train, val, rows, device, tan_path=None):
    """Train one matched model. The last JSON write marks a complete fit."""
    if ds != "musique" or mode not in MODES:
        raise ValueError("Expected MuSiQue joint4 or tanjoint")
    target = Path(root) / ds / "fits" / f"{mode}-{seed}"
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.with_suffix(".json").exists():
        raise FileExistsError("Fit already completed")
    start = time.monotonic()
    dim = rows[0]["p"].shape[-1]
    if tan_path is None:
        tan_path = Path(__file__).with_name(f"tan1-{seed}.safetensors")
    backbone, digest = _backbone(mode, dim, tan_path, device)
    model, hist = train_one(train, dim, mode, seed, device, backbone)
    trained = time.monotonic()
    result = evaluate(model, val, rows, backbone)
    scored = time.monotonic()
    weights, preds = target.with_suffix(".safetensors"), target.with_suffix(".npz")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(weights))
    np.savez_compressed(preds, **result)
    stats = dict(mode=mode, seed=seed, epochs=EPOCHS, losses=hist,
                 benchmark=benchmark(model, val, backbone),
                 parameters=sum(p.numel() for p in model.parameters()),
                 frozen_ranker_parameters=(sum(p.numel() for p in backbone.parameters())
                                           if backbone is not None else 0),
                 fit_seconds=trained-start, eval_seconds=scored-trained,
                 weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                 predictions_sha256=hashlib.sha256(preds.read_bytes()).hexdigest(),
                 method="Fixed-cardinality joint attention", score_scale=SCALE,
                 tan1_residual=backbone is not None, encoder_trainable=False,
                 token_limit=256, features=12, train_queries=sum(len(b[0]) for b in train),
                 optimizer="AdamW", lr=LR, clip=1., weight_decay=.01,
                 listwise_warmup_epochs=1, margin=MARGIN, adjacent=ADJACENT, budget=K,
                 contrasts="Resample uniform fillers and top-four cosine swaps per epoch",
                 search="exhaustive, singletons within blocks",
                 valid_sets=sum(math.comb(int(n), K) for n in result["lengths"]))
    if backbone is not None:
        stats["tan1_sha256"] = digest
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(stats, allow_nan=False), encoding="utf8")
    tmp.replace(target.with_suffix(".json"))
    return stats
