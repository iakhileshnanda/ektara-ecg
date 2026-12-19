"""Cache the extracted 100 Hz PTB-XL records as one array per fold.

Usage: python scripts/prepare.py (after scripts/extract.py)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import wfdb

from leadlite.data.ptbxl import LEADS, N_LEADS, N_SAMPLES, TRAIN_FOLDS, load_metadata


def read_record(path: Path) -> np.ndarray:
    signal, fields = wfdb.rdsamp(str(path))
    names = tuple(n.upper() for n in fields["sig_name"])
    if names != LEADS or fields["fs"] != 100 or signal.shape != (N_SAMPLES, N_LEADS):
        raise ValueError(f"unexpected record {path}: {names}, {fields['fs']}, {signal.shape}")
    if not np.isfinite(signal).all():
        raise ValueError(f"non-finite samples in {path}")
    return signal.T.astype(np.float32)


def cache_folds(raw: Path, processed: Path) -> None:
    processed.mkdir(parents=True, exist_ok=True)
    df = load_metadata(raw)
    total, total_sq, count = np.zeros(N_LEADS), np.zeros(N_LEADS), 0
    with ThreadPoolExecutor(8) as pool:
        for fold in sorted(df["strat_fold"].unique()):
            part = df[df["strat_fold"] == fold]
            x = np.stack(list(pool.map(read_record, [raw / p for p in part["filename_lr"]])))
            np.save(processed / f"x_fold{fold}.npy", x)
            np.save(processed / f"id_fold{fold}.npy", part.index.to_numpy())
            if fold in TRAIN_FOLDS:
                x64 = x.astype(np.float64)
                total += x64.sum(axis=(0, 2))
                total_sq += (x64**2).sum(axis=(0, 2))
                count += x.shape[0] * x.shape[2]
            print(f"fold {fold}: {x.shape}", flush=True)
    mean = total / count
    std = np.sqrt(total_sq / count - mean**2)
    np.savez(processed / "norm_stats.npz", mean=mean.astype(np.float32), std=std.astype(np.float32))
    print("train mean", mean.round(4), "std", std.round(4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/ptbxl"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    if not (args.raw / ".verified").exists():
        raise SystemExit("run scripts/extract.py first")
    cache_folds(args.raw, args.processed)


if __name__ == "__main__":
    main()
