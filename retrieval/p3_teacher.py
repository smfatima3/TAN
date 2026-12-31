"""Train-only Phase 1 partner teacher and matched H10 lexical tree.

The teacher omits the 25% TAN term so no previous logits or external model
predictions enter distillation. For the separate tree-anchored hybrid, use
the best tree passage as anchor and add 25% tree logit to 75% teacher.
"""
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import h9_data
import p1_model
import p1_pair


PAD = -1.e8
KEYS = ("tree", "conditional", "pair")


def _inputs(x, links, valid):
    x, links = np.asarray(x, np.float32), np.asarray(links, np.float32)
    valid = np.asarray(valid)
    if (valid.ndim != 2 or not len(valid) or valid.shape[1] != 10
            or not np.isin(valid, (0, 1)).all() or np.any(valid.sum(1) < 3)
            or x.shape != (len(valid), 10, 27)
            or links.shape != (len(valid), 10, 10, 12)):
        raise ValueError("Expected padded 10-passage pools with 27 node and 12 link features")
    valid = valid.astype(bool, copy=False)
    if not np.isfinite(x[valid]).all():
        raise ValueError("Invalid node features")
    return x, links, valid


def _forest(features, labels):
    model = HistGradientBoostingClassifier(**h9_data.TREE_OPTIONS).fit(features, labels)
    # Check the numeric representation on a deterministic training-only sample.
    z = features[np.linspace(0, len(labels)-1, min(512, len(labels)), dtype=int)]
    replay = p1_model.tree_logits(p1_model.pack_forest(model), z)
    if not np.allclose(replay, model.decision_function(z), rtol=0., atol=1e-8):
        raise ValueError("Tree export mismatch")
    return model


def fit(x, links, valid, y):
    """Fit on only the supplied partition. All hyperparameters match Phase 1."""
    x, links, valid = _inputs(x, links, valid)
    y = np.asarray(y)
    if (y.shape != valid.shape or not np.isin(y, (0, 1)).all()
            or np.any(y.sum(1) != 2) or y[~valid].any()):
        raise ValueError("Exactly two distinct live support passages required")
    y = y.astype(bool, copy=False)
    with threadpool_limits(limits=1):
        tree = _forest(x[valid], y[valid])
        feats, labels = p1_model.training_rows(x, links, valid, y, True)
        conditional = _forest(feats, labels)
        del feats, labels
        pair = p1_pair.fit(x, links, valid, y, seed=42)
    return dict(tree=tree, conditional=conditional, pair=pair)


def _score(model, features):
    if isinstance(model, dict):
        return p1_model.tree_logits(model, features)
    return model.decision_function(features)


def predict(models, x, links, valid, anchors=None):
    """Score all permitted directed pairs, optionally restricted by anchor mask.

    Returns raw float32 logits. All padded and diagonal entries, and entire
    rows for unrequested anchors, have score PAD. Use the mask when obtaining
    soft targets and never take a softmax over an unrequested anchor row.
    """
    x, links, valid = _inputs(x, links, valid)
    if anchors is None:
        anchors = valid
    else:
        anchors = np.asarray(anchors)
        if anchors.shape != valid.shape or not np.isin(anchors, (0, 1)).all():
            raise ValueError("Expected one anchor mask entry per candidate")
        anchors = valid & anchors.astype(bool, copy=False)
    tree = np.full(valid.shape, PAD, np.float32)
    teacher = np.full(links.shape[:3], PAD, np.float32)
    # Bound peak memory and let sklearn score batches with its compiled traversal.
    with threadpool_limits(limits=1):
        tree[valid] = _score(models["tree"], x[valid])
        pair = p1_pair.predict(models["pair"], x, links, valid)
        for start in range(0, len(valid), 512):
            sl = slice(start, start+512)
            rows, a = np.nonzero(anchors[sl])
            rows += start
            if not len(rows):
                continue
            r, j = np.nonzero(valid[rows] & (np.arange(10) != a[:, None]))
            i, h = rows[r], a[r]
            z = p1_model.design(x, links, i, h, j, True)
            if not np.isfinite(z).all():
                raise ValueError("Invalid active link features")
            c = _score(models["conditional"], z)
            teacher[i, h, j] = (2. * c + pair[i, h, j]) / 3.
    if not (np.isfinite(tree).all() and np.isfinite(teacher).all()):
        raise ValueError("Non-finite teacher logits")
    return dict(tree=tree, teacher=teacher)


def save(models, path):
    """Store the three teachers as arrays without executable pickle data."""
    arrays = {}
    for name in KEYS:
        model = models[name]
        if not isinstance(model, dict):
            model = p1_model.pack_forest(model)
        arrays.update({name+"__"+k: v for k, v in model.items()})
    with Path(path).open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def load(path):
    """Reload the portable CPU scorers for numeric replay."""
    with np.load(path, allow_pickle=False) as z:
        return {m: {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(m+"__")}
                for m in KEYS}
