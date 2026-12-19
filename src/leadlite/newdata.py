"""Read ECGs the model has never seen, check that they look usable, and measure the answers.

CSV: a header row of lead names (I, II, ... V6), then one row per sample. WFDB: the .hea file.
Missing leads are fine. The model uses the first ten seconds.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly

from leadlite.data.ptbxl import LEADS, N_SAMPLES
from leadlite.metrics import class_aucs

TO_MV = {"mv": 1.0, "uv": 0.001, "µv": 0.001, "μv": 0.001, "v": 1000.0}


def read_ecg(
    path: Path, rate: float | None = None, unit: str = "mV"
) -> tuple[np.ndarray, np.ndarray]:
    """Millivolts at 100 Hz, shape (12, 1000), and 1 for each lead that was in the file.

    rate and unit describe CSV files. A WFDB header already holds both.
    """
    if path.suffix == ".hea":
        signal, fields = wfdb.rdsamp(str(path.with_suffix("")))
        names, rate = fields["sig_name"], fields["fs"]
        scale = np.array([TO_MV[u.lower()] for u in fields["units"]])
    elif path.suffix == ".csv":
        frame = pd.read_csv(path)
        if rate is None:
            raise ValueError("a CSV needs its sampling rate, for example --rate 500")
        signal, names, scale = frame.to_numpy(dtype=float), list(frame.columns), TO_MV[unit.lower()]
    else:
        raise ValueError(f"{path.name}: expected .csv or .hea")
    names = [str(n).strip().upper() for n in names]
    unknown = [n for n in names if n not in LEADS]
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"{path.name}: columns must be lead names, each once; found {names}")
    if rate < 100:
        raise ValueError(f"{path.name}: needs at least 100 samples a second, has {rate:g}")
    if len(signal) < 10 * rate:
        raise ValueError(f"{path.name}: needs 10 seconds, has {len(signal) / rate:.1f}")
    signal = (signal * scale)[: round(10 * rate)].T
    ratio = Fraction(100 / rate).limit_denominator(2000)
    if ratio != 1:
        signal = resample_poly(signal, ratio.numerator, ratio.denominator, axis=1, padtype="line")
    x, present = np.zeros((12, N_SAMPLES), np.float32), np.zeros(12, np.float32)
    for name, row in zip(names, signal, strict=True):
        if np.isfinite(row).all():  # a lead with gaps counts as missing
            x[LEADS.index(name)] = row[:N_SAMPLES]
            present[LEADS.index(name)] = 1
    if not present.any():
        raise ValueError(f"{path.name}: no complete lead")
    return x, present


def warnings_for(x: np.ndarray, present: np.ndarray) -> list[str]:
    """Simple signs that a recording is not a usable ECG. Passing them proves nothing."""
    found = []
    names = [n for n, p in zip(LEADS, present, strict=True) if p]
    spread = {n: float(np.ptp(x[LEADS.index(n)])) for n in names}
    flat = [n for n in names if spread[n] < 0.05]
    if flat:
        found.append(f"almost flat: {', '.join(flat)}")
    if max(spread.values()) > 20:
        found.append("far too large for an ECG in mV; check the unit")
    if {"I", "II", "III"} <= set(names):
        one, two, three = (x[LEADS.index(n)] for n in ("I", "II", "III"))
        if np.std(three - (two - one)) > 0.3 * max(np.std(three), 0.05):
            found.append("lead III is not II minus I; wrong lead names, or not an ECG")
    return found


def accuracy(y: np.ndarray, p: np.ndarray, yes: np.ndarray, n_boot: int = 1000) -> list[dict]:
    """Per label: AUC with a 95% range, and the four yes/no counts. One row per ECG."""
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(y), (n_boot, len(y)))
    boot = np.array([class_aucs(y[d], p[d]) for d in draws])
    rows = []
    for c, auc in enumerate(class_aucs(y, p)):
        true, said = y[:, c] > 0, yes[:, c]
        ci = np.nanpercentile(boot[:, c], [2.5, 97.5]).tolist() if np.isfinite(auc) else None
        rows.append(
            {
                "auc": float(auc),
                "ci95": ci,
                "found": int((true & said).sum()),
                "missed": int((true & ~said).sum()),
                "false_alarm": int((~true & said).sum()),
                "cleared": int((~true & ~said).sum()),
            }
        )
    return rows
