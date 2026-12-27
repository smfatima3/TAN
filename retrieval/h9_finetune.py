"""One supervised epoch of full cross-encoder adaptation on the fixed H9 fit set.

Call run(root, device, deadline) after CPU preparation. Each call resumes the
same epoch or the held-out scoring pass. Only completed outputs are exportable.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

import h9_encoder as enc

SEED, BATCH, LR, DECAY = 42, 256, 2e-5, .01


class Trainable(enc.FrozenBert):
    """Reuse the exact fused model. Remove the superseded unfused tensors."""
    def __init__(self, path):
        super().__init__(path, "ce")
        for name, value in list(self.named_buffers()):
            if "__attention__self__" in name:
                delattr(self, name)
            elif value.is_floating_point():
                delattr(self, name)
                self.register_parameter(name, torch.nn.Parameter(value.float()))

    def forward(self, packed):
        return super().forward(packed)[:, 0]


def _sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def _grid(root):
    n, m = [np.load(root/f"enc-lengths-{s}.npy") for s in enc.SPLITS]
    with np.load(root/"train.npz", allow_pickle=False) as z:
        y = z["y"].astype(np.float32)
        if "lengths" in z and not np.array_equal(n, z["lengths"]):
            raise ValueError("CE and fitting pool sizes disagree")
    order = np.load(root/"enc-ce"/"order.npy")
    size = int(n.sum()+m.sum())
    if (any(x.ndim != 1 or not len(x) or np.any((x < 4) | (x > 10)) for x in (n, m))
            or y.shape != (n.sum(),) or not np.all((y == 0) | (y == 1))
            or not np.all(np.add.reduceat(y, n.cumsum()-n) == 2)
            or order.dtype.kind != "i" or not np.array_equal(np.sort(order), np.arange(size))):
        raise ValueError("Invalid pair order, training labels or lengths")
    digest = hashlib.sha256()
    for values in (n, m, order, y):
        digest.update(values.tobytes())
    return y, m, order, digest.hexdigest()


def _pairs(root, device, order, n_train, train):
    """Partition by original pair index before batching. Keep length sort."""
    select = order < n_train if train else order >= n_train
    original = order[select] - (0 if train else n_train)
    packed = np.full((len(original), enc.WIDTH), -1, np.int32)
    offset = 0
    for i in range(0, len(order), enc.BLOCK):
        x = np.load(root/"enc-ce"/f"tokens-{i}.npy")
        x = x[select[i:i+enc.BLOCK]]
        packed[offset:offset+len(x), :x.shape[1]] = x
        offset += len(x)
    lengths = np.count_nonzero(packed >= 0, axis=1)
    if offset != len(original) or not lengths[0] or np.any(np.diff(lengths) < 0):
        raise ValueError("Unordered or missing CE inputs")
    batches = [(i, min(i+BATCH, len(original)),
                int((lengths[min(i+BATCH, len(original))-1]+7)//8*8))
               for i in range(0, len(original), BATCH)]
    if train:
        np.random.default_rng(SEED).shuffle(batches)
    return torch.from_numpy(packed).to(device), original, batches


def _fit(root, model, device, deadline, y, order, meta):
    state = root/"tuning.partial"
    cuda = device.type == "cuda"
    start = time.monotonic()
    x, ix, batches = _pairs(root, device, order, len(y), True)
    labels = torch.from_numpy(y[ix]).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY,
                                  fused=True if cuda else None)
    done, loss_sum = 0, 0.
    if state.exists():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        if saved["meta"]["grid_sha256"] != meta["grid_sha256"]:
            raise ValueError("Changed split while resuming CE training")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        meta, done, loss_sum = saved["meta"], saved["done"], saved["loss_sum"]
        del saved
    chunk = torch.zeros((), device=device)
    first = done
    for j in range(done, len(batches)):
        lo, hi, width = batches[j]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
            loss = F.binary_cross_entropy_with_logits(model(x[lo:hi, :width]).float(), labels[lo:hi])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        chunk += loss.detach()*(hi-lo)
        done = j+1
        if done % 8 == 0 or done == len(batches):
            loss_sum += float(chunk)
            chunk.zero_()
            if not np.isfinite(loss_sum):
                raise ValueError("Nonfinite adapted CE loss")
            if done % 80 == 0:
                print("CE optimizer steps", done, "/", len(batches), flush=True)
            if time.monotonic() >= deadline:
                break
    meta["training_calls"].append(dict(first_step=first+1, last_step=done,
                                       seconds=time.monotonic()-start))
    if done < len(batches):
        tmp = root/"tuning.tmp"
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        meta=meta, done=done, loss_sum=loss_sum), tmp)
        tmp.replace(state)
        return False
    if any(p.grad is None for p in model.parameters()):
        raise ValueError("An adapted parameter was disconnected")
    target = root/"tuned.safetensors"
    tmp = root/"adapted.tmp"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp))
    tmp.replace(target)
    meta.update(steps=done, mean_train_bce=loss_sum/len(y), weights_sha256=_sha(target))
    _write(root/"fit-complete.json", meta)
    state.unlink(missing_ok=True)
    return True


@torch.inference_mode()
def _score(root, model, device, deadline, order, n_train, m, meta):
    # No holdout labels are read. Recover input order before padding to ten.
    x, ix, batches = _pairs(root, device, order, n_train, False)
    model.eval()
    if device.type == "cuda":
        model.half()
    partial = root/"adapt-scoring.npy"
    scores = np.load(partial) if partial.exists() else np.full(len(ix), np.nan, np.float32)
    for j, (lo, hi, width) in enumerate(batches):
        if np.isfinite(scores[lo:hi]).all():
            continue
        if time.monotonic() >= deadline:
            enc._save(partial, scores)
            return False
        values = model(x[lo:hi, :width]).float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite adapted CE scores")
        scores[lo:hi] = values
    ordered = np.empty_like(scores)
    ordered[ix] = scores
    result = np.zeros((len(m), 10), np.float32)
    result[np.arange(10) < m[:, None]] = ordered
    enc._save(root/"tuned.npy", result)
    meta.update(scores_sha256=_sha(root/"tuned.npy"), holdout_pairs=len(ix), holdout_queries=len(m))
    _write(root/"tuned.json", meta)
    partial.unlink(missing_ok=True)
    return True


@torch.inference_mode(False)
@torch.enable_grad()
def run(root, device, deadline):
    """Return True only after writing all three outputs. Use a dedicated study root."""
    root, device = Path(root), torch.device(device)
    if (root/"tuned.json").exists():
        meta = json.loads((root/"tuned.json").read_bytes())
        if (_sha(root/"tuned.npy") != meta["scores_sha256"]
                or _sha(root/"tuned.safetensors") != meta["weights_sha256"]):
            raise ValueError("Changed CE outputs")
        return True
    if time.monotonic() >= deadline:
        return False
    torch.manual_seed(SEED)
    y, m, order, fingerprint = _grid(root)
    path = root/"enc-ce"/"model.safetensors"
    repo, revision, digest = enc.MODELS["ce"]
    if _sha(path) != digest:
        raise ValueError("Unexpected CE source weights")
    model = Trainable(path).to(device)
    record = root/"fit-complete.json"
    if record.exists():
        saved = json.loads(record.read_bytes())
        weights = root/"tuned.safetensors"
        if saved["grid_sha256"] != fingerprint or saved["weights_sha256"] != _sha(weights):
            raise ValueError("Changed split or weights while resuming CE scoring")
        model.load_state_dict(load_file(str(weights)))
    else:
        meta = dict(model=repo, revision=revision, initial_sha256=digest, grid_sha256=fingerprint,
                    train_pairs=len(y), epochs=1, seed=SEED, batch=BATCH, dropout=0.,
                    training_order="Shuffled length-sorted batches", loss="unweighted BCE with logits",
                    parameters=sum(p.numel() for p in model.parameters()), optimizer="AdamW",
                    learning_rate=LR, weight_decay=DECAY, gradient_clip=1., training_calls=[],
                    train_precision="bf16 autocast" if device.type == "cuda" else "fp32",
                    scoring_precision="fp16, fp32 classifier" if device.type == "cuda" else "fp32")
        if not _fit(root, model, device, deadline, y, order, meta):
            return False
        saved = json.loads(record.read_bytes())
    if time.monotonic() >= deadline:
        return False
    return _score(root, model, device, deadline, order, len(y), m, saved)
