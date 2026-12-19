"""Georgia and Chapman-Shaoxing ECGs from PhysioNet/CinC Challenge 2021. External test only.

Labels are kept only where a SNOMED code and an SCP statement clearly mean the same thing. The
Challenge scores complete and unspecified bundle branch block as one diagnosis, and likewise the
two codes each for PVC and PAC, so both codes count here.
"""

import re
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from leadlite.data.ptbxl import LEADS, N_SAMPLES

SOURCES = ("georgia", "chapman_shaoxing")

MAIN_LABELS: dict[str, tuple[str, ...]] = {
    "SR": ("426783006",),
    "AFIB": ("164889003",),
    "SBRAD": ("426177001",),
    "STACH": ("427084000",),
    "1AVB": ("270492004",),
    "CLBBB": ("733534002", "164909002"),
    "CRBBB": ("713427006", "59118001"),
}
EXTRA_LABELS: dict[str, tuple[str, ...]] = {
    "AFLT": ("164890007",),
    "SARRH": ("427393009",),
    "IRBBB": ("713426002",),
    "LAFB": ("445118002",),
    "PAC": ("284470004", "63593006"),
    "PVC": ("427172004", "17338001"),
}
LABELS = MAIN_LABELS | EXTRA_LABELS

_GAIN = re.compile(r"^([\d.eE+-]+)(?:\((-?\d+)\))?(?:/mV)?$")


def read_header(text: str) -> dict:
    """Lead names, sampling rate, gains, baselines and SNOMED codes from a Challenge header."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    _, n_leads, rate, n_samples = lines[0].split()[:4]
    leads, gains, baselines, first, checksum = [], [], [], [], []
    for line in lines[1 : 1 + int(n_leads)]:
        parts = line.split()
        if parts[1] not in ("16+24", "16x1+24"):  # 16-bit samples after a 24-byte start
            raise ValueError(f"unexpected signal format {parts[1]!r}")
        match = _GAIN.match(parts[2])
        if not match:
            raise ValueError(f"unexpected gain {parts[2]!r}")
        gains.append(float(match[1]))
        # WFDB: without an explicit baseline, the ADC zero value is the baseline.
        baselines.append(float(match[2]) if match[2] is not None else float(parts[4]))
        first.append(int(parts[5]))
        checksum.append(int(parts[6]))
        leads.append(parts[-1].upper())
    codes: set[str] = set()
    for line in lines[1 + int(n_leads) :]:
        found = re.match(r"#\s*Dx:\s*(.*)", line)
        if found:
            codes = {c.strip() for c in found[1].split(",") if c.strip()}
    return {
        "leads": tuple(leads),
        "rate": float(rate),
        "n_samples": int(n_samples),
        "gain": np.array(gains),
        "baseline": np.array(baselines),
        "first": np.array(first),
        "checksum": np.array(checksum),
        "codes": codes,
    }


def read_signal(path: Path, header: dict) -> np.ndarray:
    """Millivolts, shape (12, n_samples), in our lead order.

    The header holds each lead's first value and 16-bit sum, which prove we decode it correctly.
    """
    raw = np.fromfile(path, dtype="<i2", offset=24)
    raw = raw.reshape(header["n_samples"], len(header["leads"]))
    if (raw[0] != header["first"]).any():
        raise ValueError(f"{path.name}: first samples do not match the header")
    if ((raw.sum(axis=0, dtype=np.int64) - header["checksum"]) % 65536).any():
        raise ValueError(f"{path.name}: signal checksum does not match the header")
    mv = (raw - header["baseline"]) / header["gain"]
    return mv.T[[header["leads"].index(lead) for lead in LEADS]]


def to_100hz(x: np.ndarray, rate: float) -> np.ndarray:
    """Anti-aliased resampling to 100 Hz, first 10 seconds, shape (12, 1000)."""
    if rate != 500:
        raise ValueError(f"expected 500 Hz, got {rate}")
    return resample_poly(x[:, : N_SAMPLES * 5], 1, 5, axis=1, padtype="line").astype(np.float32)


def external_labels(codes: set[str]) -> np.ndarray:
    return np.array([float(any(c in codes for c in LABELS[name])) for name in LABELS], np.float32)
