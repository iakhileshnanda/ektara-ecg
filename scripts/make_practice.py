"""Write ECGs to practise with scripts/try_ecg.py, in data/practice/.

with_answers/   200 random PTB-XL fold 10 ECGs as CSV (one per patient), plus labels.csv
not_an_ecg/     a flat line, random noise, and an ECG in the wrong unit

Usage: python scripts/make_practice.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from leadlite.data.ptbxl import LEADS, TEST_FOLD, load_metadata, load_split


def save(path: Path, x: np.ndarray) -> None:
    pd.DataFrame(x.T, columns=LEADS).to_csv(path, index=False, float_format="%.3f")


def main() -> None:
    raw, out = Path("data/raw/ptbxl"), Path("data/practice")
    split, classes = load_split(Path("data/processed"), raw, (TEST_FOLD,), "superclass")
    patients = load_metadata(raw).loc[split.ecg_id, "patient_id"].to_numpy()
    rng = np.random.default_rng(0)
    order = rng.permutation(len(patients))
    _, first = np.unique(patients[order], return_index=True)
    picked = np.sort(order[np.sort(first)[:200]])

    good, bad = out / "with_answers", out / "not_an_ecg"
    good.mkdir(parents=True, exist_ok=True)
    bad.mkdir(parents=True, exist_ok=True)
    names = [f"ecg_{split.ecg_id[i]:05d}.csv" for i in picked]
    for name, i in zip(names, picked, strict=True):
        save(good / name, split.x[i])
    labels = pd.DataFrame(split.y[picked].astype(int), columns=classes)
    labels.insert(0, "file", names)
    labels.to_csv(good / "labels.csv", index=False)

    save(bad / "flat_line.csv", np.zeros((12, 1000)))
    save(bad / "random_noise.csv", rng.normal(0, 0.2, (12, 1000)))
    save(bad / "wrong_unit.csv", split.x[picked[0]] * 1000)
    print(f"wrote {len(picked)} ECGs and 3 fakes to {out}")


if __name__ == "__main__":
    main()
