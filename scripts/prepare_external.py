"""Cache the external ECGs at 100 Hz with the mapped labels. Records under 10 seconds are dropped.

Usage: python scripts/prepare_external.py [--raw DIR] [--out DIR]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from leadlite.data.external import (
    LABELS,
    SOURCES,
    external_labels,
    read_header,
    read_signal,
    to_100hz,
)


def load(path: Path):
    header = read_header(path.read_text())
    if header["n_samples"] < 10 * header["rate"]:
        return None
    x = to_100hz(read_signal(path.with_suffix(".mat"), header), header["rate"])
    return path.stem, x, external_labels(header["codes"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/challenge2021/training"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    for source in SOURCES:
        paths = sorted((args.raw / source).glob("g*/*.hea"))
        if not paths:
            raise SystemExit(f"no headers found in {args.raw / source}")
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(load, paths))
        kept = [r for r in rows if r is not None]
        names, x, y = (np.stack(part) for part in zip(*kept, strict=True))
        assert x.shape[1:] == (12, 1000) and np.isfinite(x).all()
        np.savez(args.out / f"external_{source}.npz", name=names, x=x, y=y, labels=list(LABELS))
        flat = (x.std(axis=2) < 1e-6).any(axis=1).sum()
        print(f"{source}: {len(paths)} read, {len(paths) - len(kept)} under 10 s dropped")
        unlabelled = (y.sum(axis=1) == 0).sum()
        print(f"  a flat lead in {flat}, no mapped label in {unlabelled}")
        print(f"  largest value {np.abs(x).max():.1f} mV, "
              f"median lead SD {np.median(x.std(axis=2)):.3f} mV")  # fmt: skip
        print("  positives", dict(zip(LABELS, y.sum(axis=0).astype(int).tolist(), strict=True)))


if __name__ == "__main__":
    main()
