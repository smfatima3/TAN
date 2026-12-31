"""Local CPU second-passage scorer for two-support reranking.

The symmetric score of {i,j} can be used to select a pair or to select a
partner given any first passage i. Fit uses only training features, masks and
support labels. The test-time anchor can come from any independent ranker.
Set OPENBLAS_NUM_THREADS=1 before starting Python for a single-threaded run.
"""
import numpy as np


BATCH = 192
HIDDEN = 24
EPOCHS = 10


def _check(x, link, valid):
    valid = np.asarray(valid, dtype=bool)
    if (valid.ndim != 2 or len(valid) == 0 or x.shape != (*valid.shape, 27)
            or link.shape[:3] != (*valid.shape, valid.shape[1])
            or link.ndim != 4 or link.shape[-1] < 12
            or (valid.sum(1) < 2).any()):
        raise ValueError("Expected 27 node features, 12 link features, and >=2 candidates")
    return valid


def _features(x, link, valid):
    """Compute one row per unordered pair with no dependence on candidate index."""
    i, j = np.triu_indices(valid.shape[1], 1)
    mask = valid[:, i] & valid[:, j]
    nodes = np.where(valid[..., None], np.asarray(x, dtype=np.float32), np.float32(0))
    # Thresholds mark exact and near-exact lexical matches that a linear
    # average would miss. The first 13 columns follow tree_control.BASE.
    coverage = nodes[:, :, [4, 5, 9, 10, 11, 12]]
    nodes = np.concatenate((nodes, (coverage >= 0.99999).astype(np.float32)), axis=-1)
    a, b = nodes[:, i], nodes[:, j]
    u = np.where(mask[..., None], link[:, i, j, :12], np.float32(0)).astype(np.float32, copy=False)
    v = np.where(mask[..., None], link[:, j, i, :12], np.float32(0)).astype(np.float32, copy=False)
    # A strong query anchor referring to the partner is different from the
    # reverse. Preserve this coupling before making the pair symmetric.
    anchor = (nodes[..., 4] + nodes[..., 5] + nodes[..., 8] + nodes[..., 11]) * 0.25
    forward = anchor[:, i, None] * u
    backward = anchor[:, j, None] * v
    z = np.concatenate((a+b, np.abs(a-b), u+v, np.abs(u-v), forward+backward), axis=2)
    z[~mask] = 0.
    if not np.isfinite(z).all():
        raise ValueError("Non-finite input in a live pair")
    return z, mask


def _nll(scores, mask, target):
    """Per-question NLL and derivative for one support distribution."""
    rows = np.arange(len(scores))
    s = np.where(mask, scores, -np.inf)
    s -= s.max(axis=1, keepdims=True)
    prob = np.exp(s)
    den = prob.sum(axis=1, keepdims=True)
    prob /= den
    prob[rows, target] -= 1.
    return np.log(den[:, 0]) - s[rows, target], prob


def _loss_grad(scores, valid, y):
    """Exact set likelihood plus both gold-conditioned partner likelihoods.

    Scores use the row-major upper triangle and exclude the diagonal. Each
    pair appears once in the set denominator. For each gold anchor, only
    valid pairs containing that anchor appear in the corresponding denominator.
    """
    i, j = np.triu_indices(valid.shape[1], 1)
    mask = valid[:, i] & valid[:, j]
    if (scores.shape != mask.shape or y.shape != valid.shape
            or not np.isin(y, [0, 1]).all() or not (y.sum(1) == 2).all()
            or np.any(y[~valid])):
        raise ValueError("Exactly two valid gold passages required")
    target = (y[:, i].astype(bool) & y[:, j].astype(bool)).argmax(axis=1)
    full, grad = _nll(scores, mask, target)
    conditional = np.zeros_like(full)
    for anchor in (i[target, None], j[target, None]):
        keep = mask & ((i == anchor) | (j == anchor))
        loss, g = _nll(scores, keep, target)
        conditional += 0.5 * loss
        grad += 0.5 * g
    grad *= 0.5 / len(y)
    joint = (full + conditional) * 0.5
    return np.array([joint.mean(), full.mean(), conditional.mean()]), grad


def _normalize(z, model):
    z -= model["mean"]
    z *= model["inv_sd"]
    np.clip(z, -6., 6., out=z)
    return z.reshape(-1, z.shape[-1])


def _forward(z, model):
    h = z @ model["w"]
    h += model["b"]
    np.maximum(h, 0., out=h)
    return h @ model["out"] + z @ model["skip"], h


def fit(x, link, valid, y, seed=42):
    """Fit on memory-mappable CPU arrays. No validation or test data needed."""
    valid = _check(x, link, valid)
    y = np.asarray(y)
    if (y.shape != valid.shape or not np.isin(y, [0, 1]).all()
            or not (y.sum(axis=1) == 2).all() or np.any(y[~valid])):
        raise ValueError("Exactly two valid gold passages required")
    y = y.astype(bool)
    rng = np.random.default_rng(seed)
    blocks = [slice(i, i+BATCH) for i in range(0, len(valid), BATCH)]
    # Estimate moments from live training pairs alone and never retain the
    # full pair-feature tensor. A floor prevents amplifying near-constants.
    count, total, sq = 0, 0., 0.
    for sl in blocks:
        z, mask = _features(x[sl], link[sl], valid[sl])
        total += z.sum((0, 1), dtype=np.float64)
        sq += (z*z).sum((0, 1), dtype=np.float64)
        count += int(mask.sum())
    mu = total / count
    scale = np.maximum(sq / count - mu*mu, 0.04**2)**-0.5
    d = len(mu)
    model = dict(mean=mu.astype(np.float32), inv_sd=scale.astype(np.float32),
                 w=rng.normal(0, np.sqrt(2./d), size=(d, HIDDEN)).astype(np.float32),
                 b=np.zeros(HIDDEN, np.float32),
                 out=rng.normal(0, .05, size=HIDDEN).astype(np.float32),
                 skip=np.zeros(d, np.float32))
    first = {k: np.zeros_like(model[k]) for k in ("w", "b", "out", "skip")}
    second = {k: np.zeros_like(v) for k, v in first.items()}
    history, step = [], 0
    for epoch in range(EPOCHS):
        acc = np.zeros(3, np.float64)
        # Shuffle contiguous blocks, retaining fast sequential memmap access.
        lr = .004 if epoch < 7 else .0015
        for block in rng.permutation(len(blocks)):
            sl = blocks[block]
            z, mask = _features(x[sl], link[sl], valid[sl])
            design = _normalize(z, model)
            s, h = _forward(design, model)
            losses, grad = _loss_grad(s.reshape(mask.shape), valid[sl], y[sl])
            acc += len(z) * losses
            grad = grad.ravel()
            dh = grad[:, None] * model["out"]
            dh[h <= 0] = 0.
            gradients = dict(out=h.T @ grad, skip=design.T @ grad,
                             w=design.T @ dh, b=dh.sum(0))
            step += 1
            for k, g in gradients.items():
                first[k] *= .9
                first[k] += .1*g
                second[k] *= .999
                second[k] += .001*(g*g)
                model[k] *= 1. - lr*.01
                model[k] -= (lr/(1.-.9**step))*first[k] / (np.sqrt(second[k]/(1.-.999**step)) + 1e-8)
        if not np.isfinite(acc).all():
            raise ValueError("Non-finite training objective")
        history.append(acc / len(valid))
    model["losses"], model["set_losses"], model["conditional_losses"] = np.array(history).T
    model["seed"] = np.asarray(seed)
    return model


def predict(model, x, link, valid):
    """Symmetric pair logits. Diagonal and padding have score -infinity."""
    valid = _check(x, link, valid)
    i, j = np.triu_indices(valid.shape[1], 1)
    result = np.full((*valid.shape, valid.shape[1]), -np.inf, dtype=np.float32)
    for start in range(0, len(valid), BATCH):
        sl = slice(start, start+BATCH)
        z, mask = _features(x[sl], link[sl], valid[sl])
        logits, _ = _forward(_normalize(z, model), model)
        logits = logits.reshape(mask.shape)
        if not np.isfinite(logits[mask]).all():
            raise ValueError("Non-finite predicted logit")
        logits[~mask] = -np.inf
        result[sl, i, j] = result[sl, j, i] = logits
    return result
