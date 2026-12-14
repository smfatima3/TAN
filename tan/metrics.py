"""Shared scoring for validation-time selection and frozen evaluation."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

N_LABELS = {"goemotions": 28, "ledgar": 100}


def targets(rows, task):
    if task == "ledgar":
        result = np.array([r["label"] for r in rows], dtype=np.int64)
        if (result < 0).any() or (result >= 100).any():
            raise ValueError("Expected LEDGAR label indices in [0, 99]")
        return result
    result = np.zeros((len(rows), 28), dtype=np.float32)
    for i, row in enumerate(rows):
        if not row["labels"] or any(j < 0 or j >= 28 for j in row["labels"]):
            raise ValueError("Expected GoEmotions label indices in [0, 27]")
        result[i, row["labels"]] = 1  # neutral (27) is a real label
    return result


def score(y, scores, threshold):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    if y.ndim == 1:
        if threshold is not None or scores.shape != (len(y), 100):
            raise ValueError("Expected 100 LEDGAR scores and no threshold")
        pred = scores.argmax(axis=1)
        labels = range(100)
    else:
        if threshold is None or scores.shape != y.shape or y.shape[1] != 28:
            raise ValueError("Expected 28 GoEmotions scores and one threshold")
        pred = scores >= threshold
        labels = range(28)
    result = {
        "n": len(y), "threshold": threshold,
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, pred, labels=labels, average="micro", zero_division=0)),
        "exact_match": float(accuracy_score(y, pred)),
    }
    if y.ndim == 2:
        result["mean_true_labels"] = float(y.sum(axis=1).mean())
        result["mean_predicted_labels"] = float(pred.sum(axis=1).mean())
        result["constant_prediction"] = bool((pred == pred[0]).all())
    return result


def select_on_validation(y_val, scores, grid):
    # Deterministically keep the first threshold on ties.
    return max((score(y_val, scores, t) for t in grid), key=lambda r: r["macro_f1"])
