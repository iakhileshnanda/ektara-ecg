"""Checks on the real PTB-XL files. Skipped when the data has not been prepared."""

from pathlib import Path

import numpy as np
import pytest

from leadlite.data.ptbxl import (
    TEST_FOLD,
    TRAIN_FOLDS,
    VAL_FOLD,
    load_metadata,
    load_norm_stats,
    load_statements,
    make_labels,
)

ROOT = Path(__file__).parents[1]
RAW = ROOT / "data/raw/ptbxl"
PROCESSED = ROOT / "data/processed"

pytestmark = pytest.mark.skipif(
    not (PROCESSED / "norm_stats.npz").exists(), reason="PTB-XL not prepared"
)


@pytest.fixture(scope="module")
def df():
    return load_metadata(RAW)


@pytest.fixture(scope="module")
def cached_ids():
    return {f: np.load(PROCESSED / f"id_fold{f}.npy") for f in range(1, 11)}


def test_published_size(df):
    assert len(df) == 21799
    assert df["patient_id"].nunique() == 18869


def test_no_patient_in_two_folds(df):
    assert (df.groupby("patient_id")["strat_fold"].nunique() == 1).all()


def test_cached_splits_share_no_patient(df, cached_ids):
    groups = [TRAIN_FOLDS, (VAL_FOLD,), (TEST_FOLD,)]
    patients = [
        set(df.loc[np.concatenate([cached_ids[f] for f in folds]), "patient_id"])
        for folds in groups
    ]
    assert not patients[0] & patients[1]
    assert not patients[0] & patients[2]
    assert not patients[1] & patients[2]


def test_cache_holds_every_record_once(df, cached_ids):
    ids = np.concatenate(list(cached_ids.values()))
    assert len(ids) == len(df)
    assert set(ids) == set(df.index)


def test_superclass_counts_match_the_dataset_page(df):
    y, classes = make_labels(df, load_statements(RAW), "superclass")
    counts = dict(zip(classes, y.sum(axis=0).astype(int).tolist(), strict=True))
    assert counts == {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649}


def test_label_set_sizes(df):
    statements = load_statements(RAW)
    y_all, classes = make_labels(df, statements, "all")
    assert len(classes) == 71
    assert (y_all.sum(axis=0) > 0).all()
    assert len(make_labels(df, statements, "rhythm")[1]) == 12


def test_norm_stats_come_from_training_folds_only():
    x = np.concatenate([np.load(PROCESSED / f"x_fold{f}.npy") for f in TRAIN_FOLDS])
    mean, std = load_norm_stats(PROCESSED)
    np.testing.assert_allclose(x.mean(axis=(0, 2), dtype=np.float64), mean, atol=1e-5)
    np.testing.assert_allclose(x.std(axis=(0, 2), dtype=np.float64), std, rtol=1e-4)
