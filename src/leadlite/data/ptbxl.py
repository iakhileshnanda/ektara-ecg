"""PTB-XL metadata, label sets, folds and the cached 100 Hz signals."""

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
LABEL_SETS = ("superclass", "rhythm", "all")

TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10

N_LEADS = 12
N_SAMPLES = 1000  # 10 seconds at 100 Hz


def load_metadata(root: Path) -> pd.DataFrame:
    """Read ptbxl_database.csv, indexed by ecg_id, with scp_codes parsed to dicts."""
    df = pd.read_csv(Path(root) / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    df["patient_id"] = df["patient_id"].astype(int)
    df["strat_fold"] = df["strat_fold"].astype(int)
    return df


def load_statements(root: Path) -> pd.DataFrame:
    """Read scp_statements.csv, indexed by SCP code."""
    return pd.read_csv(Path(root) / "scp_statements.csv", index_col=0)


def make_labels(
    df: pd.DataFrame, statements: pd.DataFrame, label_set: str
) -> tuple[np.ndarray, list[str]]:
    """Multi-hot label matrix, shape (len(df), n_classes), and the class names.

    A statement counts as present whenever it is listed for the record, whatever its
    likelihood value (0 means "unknown" in PTB-XL, not "absent").
    """
    if label_set == "superclass":
        diagnostic = statements[statements["diagnostic"] == 1]
        mapping = diagnostic["diagnostic_class"].to_dict()
        classes = list(SUPERCLASSES)
    elif label_set == "rhythm":
        mapping = {code: code for code in statements.index[statements["rhythm"] == 1]}
        classes = sorted(mapping)
    elif label_set == "all":
        mapping = {code: code for code in statements.index}
        classes = sorted(mapping)
    else:
        raise ValueError(f"unknown label set {label_set!r}, expected one of {LABEL_SETS}")

    column = {name: i for i, name in enumerate(classes)}
    y = np.zeros((len(df), len(classes)), dtype=np.float32)
    for row, codes in enumerate(df["scp_codes"]):
        for code in codes:
            if code in mapping:
                y[row, column[mapping[code]]] = 1.0
    return y, classes


@dataclass
class Split:
    x: np.ndarray  # (n, 12, 1000), raw millivolts
    y: np.ndarray  # (n, n_classes)
    ecg_id: np.ndarray


def load_split(
    processed: Path, raw: Path, folds: tuple[int, ...], label_set: str
) -> tuple[Split, list[str]]:
    """Load cached folds. Records with no label in the chosen set are dropped."""
    df = load_metadata(raw)
    statements = load_statements(raw)
    xs, ys, ids = [], [], []
    classes: list[str] = []
    for fold in folds:
        x = np.load(Path(processed) / f"x_fold{fold}.npy")
        ecg_id = np.load(Path(processed) / f"id_fold{fold}.npy")
        part = df.loc[ecg_id]
        if not (part["strat_fold"] == fold).all():
            raise ValueError(f"cached fold {fold} does not match strat_fold")
        y, classes = make_labels(part, statements, label_set)
        keep = y.sum(axis=1) > 0
        xs.append(x[keep])
        ys.append(y[keep])
        ids.append(ecg_id[keep])
    return Split(np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)), classes


def load_norm_stats(processed: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per-lead mean and standard deviation, computed on the training folds only."""
    stats = np.load(Path(processed) / "norm_stats.npz")
    return stats["mean"], stats["std"]
