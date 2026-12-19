"""Save the six ECGs bundled with the demo, from PTB-XL fold 10.

Fixed rule, so nobody can pick flattering ones: for each label, the lowest ECG number that has
only that label, then the lowest ECG number with three or more labels. Scores play no part.

Usage: python scripts/demo_examples.py
"""

from pathlib import Path

import numpy as np

from leadlite.data.ptbxl import TEST_FOLD, load_split


def main() -> None:
    split, classes = load_split(
        Path("data/processed"), Path("data/raw/ptbxl"), (TEST_FOLD,), "superclass"
    )
    order = np.argsort(split.ecg_id)
    count = split.y.sum(axis=1)
    picked = [next(i for i in order if split.y[i, c] and count[i] == 1) for c in range(5)]
    picked.append(next(i for i in order if count[i] >= 3))
    out = Path("demo/examples.npz")
    np.savez_compressed(
        out, x=split.x[picked].astype(np.float32), y=split.y[picked], ecg_id=split.ecg_id[picked]
    )
    for i in picked:
        print(split.ecg_id[i], [c for c, v in zip(classes, split.y[i], strict=True) if v])
    print(f"saved {out} ({out.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
