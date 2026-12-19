"""Multi-label metrics."""

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def class_aucs(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    """AUC per class from ranks (ties share a rank). NaN where a class has one label value."""
    ranks = rankdata(y_score, axis=0)
    pos = y_true.sum(axis=0).astype(np.float64)
    neg = len(y_true) - pos
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = ((ranks * y_true).sum(axis=0) - pos * (pos + 1) / 2) / (pos * neg)
    return np.where((pos > 0) & (neg > 0), auc, np.nan)


def macro_auc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean of per-class AUCs, skipping classes without both positives and negatives."""
    per_class = class_aucs(y_true, y_score)
    if np.isnan(per_class).all():
        raise ValueError("no class has both positive and negative examples")
    return float(np.nanmean(per_class)), per_class


def weighted_aucs(y: np.ndarray, p: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Macro AUC per row of weights (draws, records). Sorting once makes resampling fast.

    Ties are not shared, so use it for intervals and class_aucs for the score itself.
    """
    out = np.empty((len(weights), y.shape[1]))
    for c in range(y.shape[1]):
        order = np.argsort(p[:, c], kind="stable")
        w, pos = weights[:, order], y[order, c] > 0
        below = np.cumsum(w * ~pos, axis=1)
        up, down = (w * pos).sum(axis=1), below[:, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, c] = (w * pos * below).sum(axis=1) / (up * down)
    return np.nanmean(out, axis=1)


def macro_ap(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Macro average precision, and the no-skill value (mean class prevalence)."""
    keep = y_true.sum(axis=0) > 0
    ap = average_precision_score(y_true[:, keep], y_score[:, keep], average="macro")
    return float(ap), float(y_true[:, keep].mean())


def bootstrap_macro_auc(
    y_true: np.ndarray, y_score: np.ndarray, groups: np.ndarray, n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% interval, resampling whole patients because one patient can have several ECGs."""
    rng = np.random.default_rng(seed)
    order = np.argsort(groups, kind="stable")
    members = np.split(order, np.flatnonzero(np.diff(groups[order])) + 1)
    scores = []
    for _ in range(n):
        picked = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[i] for i in picked])
        scores.append(macro_auc(y_true[idx], y_score[idx])[0])
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)
