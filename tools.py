"""Splits and metrics written by hand (no scikit-learn)."""
import numpy as np

def stratified_folds(idx, y, k, seed):
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(idx[y[idx] == c]) for c in (0, 1)])
    for f in range(k):
        test = order[f::k]
        yield np.setdiff1d(idx, test), test

def split(idx, y, share, seed):
    rng = np.random.default_rng(seed)
    test = np.concatenate([rng.permutation(idx[y[idx] == c])[:round(share * (y[idx] == c).sum())] for c in (0, 1)])
    return np.setdiff1d(idx, test), test

def confusion(true, pred):
    return np.array([[int(((true == i) & (pred == j)).sum()) for j in (0, 1)] for i in (0, 1)])

def metrics(true, pred):
    (tn, fp), (fn, tp) = confusion(true, pred).astype(float)
    root = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"F1": float(2 * tp / max(2 * tp + fp + fn, 1)), "MCC": float((tp * tn - fp * fn) / root) if root else 0.0,
            "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
            "accuracy": float((tp + tn) / len(true))}
