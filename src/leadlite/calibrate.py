"""Temperature scaling and calibration metrics. Temperatures and thresholds use fold 9 only."""

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    """Above 1 makes scores less extreme, below 1 more extreme. Ranking never changes."""
    return 1 / (1 + np.exp(-logit(p) / t))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(((p - y) ** 2).mean())


def fit_temperature(y: np.ndarray, p: np.ndarray) -> float:
    z = logit(p)

    def loss(log_t: float) -> float:
        s = z / np.exp(log_t)
        return float((np.logaddexp(0, s) - y * s).mean())

    return float(np.exp(minimize_scalar(loss, bounds=(-2.5, 2.5), method="bounded").x))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Mean score against observed share in equal-width bins, all labels pooled."""
    y, p = y.ravel(), p.ravel()
    which = np.minimum((p * bins).astype(int), bins - 1)
    return [
        {
            "n": int((which == b).sum()),
            "score": float(p[which == b].mean()),
            "observed": float(y[which == b].mean()),
        }
        for b in range(bins)
        if (which == b).any()
    ]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error per label, averaged over labels."""
    per_label = []
    for c in range(y.shape[1]):
        rows = reliability(y[:, c], p[:, c], bins)
        per_label.append(sum(r["n"] * abs(r["score"] - r["observed"]) for r in rows) / len(y))
    return float(np.mean(per_label))


def best_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per label, the score cut-off with the highest F1. NaN where there are no positives."""
    out = np.full(y.shape[1], np.nan)
    for c in range(y.shape[1]):
        order = np.argsort(-p[:, c], kind="stable")
        score, hit = p[order, c], np.cumsum(y[order, c])
        if hit[-1] == 0:
            continue
        f1 = 2 * hit / (np.arange(1, len(y) + 1) + hit[-1])
        last_of_tie = np.append(score[1:] != score[:-1], True)
        out[c] = score[np.argmax(np.where(last_of_tie, f1, -1))]
    return out


def f1_scores(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """F1 per label. NaN where the label has no positives or no threshold."""
    pred = p >= thresholds
    tp = (pred & (y > 0)).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = 2 * tp / (pred.sum(axis=0) + y.sum(axis=0))
    return np.where((y.sum(axis=0) > 0) & np.isfinite(thresholds), f1, np.nan)


def patient_parts(patients: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    """Part number per record. A patient's records always share a part."""
    unique, inverse = np.unique(patients, return_inverse=True)
    parts = np.random.default_rng(seed).permutation(len(unique)) % k
    return parts[inverse]
