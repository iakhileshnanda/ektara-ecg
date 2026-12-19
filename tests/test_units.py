"""Checks that need no dataset."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score, roc_auc_score

from leadlite.calibrate import (
    apply_temperature,
    best_thresholds,
    ece,
    f1_scores,
    fit_temperature,
    patient_parts,
)
from leadlite.data.augment import augment
from leadlite.data.external import LABELS, external_labels, read_header, read_signal, to_100hz
from leadlite.data.leads import LEAD_SETS, lead_mask, named_masks, random_masks
from leadlite.data.ptbxl import LEADS, make_labels
from leadlite.explain import integrated_gradients
from leadlite.metrics import bootstrap_macro_auc, class_aucs, macro_auc
from leadlite.models import build_model
from leadlite.models.leadlite import LeadLite
from leadlite.models.resnet1d import ResNet1d
from leadlite.newdata import accuracy, read_ecg, warnings_for
from leadlite.release import FullRecord, cutoffs_for
from leadlite.train import predict, random_crops

STATEMENTS = pd.DataFrame(
    {
        "diagnostic": [1, 1, np.nan],
        "rhythm": [np.nan, np.nan, 1],
        "diagnostic_class": ["NORM", "MI", np.nan],
    },
    index=["NORM", "IMI", "SR"],
)


def test_labels_keep_zero_likelihood_and_ignore_other_sets():
    df = pd.DataFrame({"scp_codes": [{"NORM": 100.0, "SR": 0.0}, {"IMI": 0.0}, {"SR": 0.0}]})
    y, classes = make_labels(df, STATEMENTS, "superclass")
    assert classes == ["NORM", "MI", "STTC", "CD", "HYP"]
    assert y.tolist() == [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]]
    y, classes = make_labels(df, STATEMENTS, "rhythm")
    assert classes == ["SR"]
    assert y[:, 0].tolist() == [1, 0, 1]


def test_model_shapes_for_crop_and_full_record():
    model = ResNet1d(5).eval()
    assert model(torch.randn(2, 12, 250)).shape == (2, 5)
    assert model(torch.randn(2, 12, 1000)).shape == (2, 5)


def test_random_crops_are_contiguous_and_aligned_across_leads():
    ramp = torch.arange(1000.0).expand(64, 12, 1000)
    crops = random_crops(ramp, 250)
    assert crops.shape == (64, 12, 250)
    assert (crops.diff(dim=-1) == 1).all()
    assert (crops == crops[:, :1]).all()
    assert crops[:, 0, 0].unique().numel() > 1


def test_predict_windows_cover_the_whole_record():
    class LastSample(torch.nn.Module):
        def forward(self, x):
            return x[:, :1, -1]

    x = torch.full((3, 12, 1000), -20.0)
    x[:, :, -1] = 20.0
    probs = predict(LastSample(), x, crop=250, stride=125, pool="max", batch_size=2)
    assert probs.shape == (3, 1)
    assert (probs > 0.99).all()


def test_macro_auc_known_values_and_skipped_class():
    y = np.array([[0, 1, 0], [0, 0, 0], [1, 1, 0], [1, 0, 0]])
    score = np.array([[0.1, 0.1, 0.5], [0.2, 0.9, 0.5], [0.8, 0.2, 0.5], [0.9, 0.8, 0.5]])
    mean, per_class = macro_auc(y, score)
    assert per_class[0] == 1.0
    assert per_class[1] == 0.0
    assert np.isnan(per_class[2])
    assert mean == pytest.approx(0.5)


def test_rank_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (300, 4))
    score = rng.random((300, 4)).round(1)
    np.testing.assert_allclose(class_aucs(y, score), roc_auc_score(y, score, average=None))


def test_bootstrap_interval_contains_the_score_and_keeps_patients_whole():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (400, 3)).astype(float)
    score = y + rng.normal(0, 1, y.shape)
    low, high = bootstrap_macro_auc(y, score, np.arange(400), n=200)
    assert low < macro_auc(y, score)[0] < high
    # the same 100 patients repeated 4 times carry less information, so the interval is wider
    y4, score4 = np.tile(y[:100], (4, 1)), np.tile(score[:100], (4, 1))
    grouped = bootstrap_macro_auc(y4, score4, np.tile(np.arange(100), 4), n=200)
    naive = bootstrap_macro_auc(y4, score4, np.arange(400), n=200)
    assert grouped[1] - grouped[0] > 1.5 * (naive[1] - naive[0])


@pytest.mark.parametrize("stem_stride", [1, 2])
def test_leadlite_shapes_and_gradients(stem_stride):
    model = LeadLite(71, stem_stride=stem_stride)
    model(torch.randn(4, 12, 250)).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert model.eval()(torch.randn(2, 12, 1000)).shape == (2, 71)


def test_configs_without_a_model_key_build_the_baseline():
    assert isinstance(build_model({"width": 128, "dropout": 0.5}, 5), ResNet1d)


def test_lead_sets_have_the_right_size_and_known_names():
    for size, names in LEAD_SETS.items():
        assert len(set(names)) == size
        assert set(names) <= set(LEADS)
        assert lead_mask(names).sum() == size


@pytest.mark.parametrize("mode", ["random", "mix"])
def test_random_masks_keep_a_lead_and_respect_p(mode):
    torch.manual_seed(0)
    masks = random_masks(20000, 0.5, mode)
    count = masks.sum(dim=1)
    assert set(masks.unique().tolist()) == {0.0, 1.0}
    assert count.min() == 1
    assert 0.48 < (count == 12).float().mean() < 0.52
    assert set(count.int().tolist()) == set(range(1, 13))
    assert (random_masks(100, 0.0, mode) == 1).all()
    only_lead_i = (masks == named_masks()[-1]).all(dim=1).float().mean()
    assert (only_lead_i > 0.03) == (mode == "mix")


@pytest.mark.parametrize("mask_input", [False, True])
def test_hidden_leads_cannot_change_the_output(mask_input):
    model = LeadLite(5, mask_input=mask_input)
    x = torch.randn(3, 12, 1000)
    other = x.clone()
    other[:, 1:] = torch.randn(3, 11, 1000) * 50
    mask = lead_mask(("I",))
    a, b = (predict(model, v, 250, 125, "mean", 2, mask) for v in (x, other))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, predict(model, x, 250, 125, "mean", 2))


def test_mask_input_changes_the_output_and_defaults_to_all_present():
    model = LeadLite(5, mask_input=True).eval()
    x = torch.randn(2, 12, 250)
    torch.testing.assert_close(model(x), model(x, torch.ones(2, 12)))
    assert not torch.allclose(model(x), model(x, torch.zeros(2, 12)))


def test_temperature_recovers_known_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1.5, (40000, 3))
    y = (rng.random(z.shape) < 1 / (1 + np.exp(-z))).astype(np.float32)
    too_sure = 1 / (1 + np.exp(-2 * z))
    t = fit_temperature(y, too_sure)
    assert abs(t - 2) < 0.06
    fixed = apply_temperature(too_sure, t)
    assert ece(y, fixed) < 0.015 < 0.05 < ece(y, too_sure)
    np.testing.assert_allclose(class_aucs(y, fixed), class_aucs(y, too_sure))


def test_ece_of_a_constant_wrong_score():
    y = np.zeros((10, 1))
    y[:2] = 1
    assert ece(y, np.full((10, 1), 0.7)) == pytest.approx(0.5)


def test_thresholds_give_the_best_f1():
    rng = np.random.default_rng(1)
    y = (rng.random((300, 2)) < 0.3).astype(np.float32)
    y[:, 1] = 0
    p = np.round(np.clip(0.3 * y + rng.random(y.shape) * 0.7, 0, 1), 2)
    t = best_thresholds(y, p)
    got = f1_scores(y, p, t)
    assert got[0] == pytest.approx(max(f1_score(y[:, 0], p[:, 0] >= c) for c in np.unique(p)))
    assert np.isnan(t[1]) and np.isnan(got[1])


def test_patient_parts_keep_patients_together():
    patients = np.random.default_rng(2).integers(0, 50, 400)
    parts = patient_parts(patients)
    assert set(parts) == set(range(5))
    assert all(len(set(parts[patients == p])) == 1 for p in set(patients))


def make_header(leads, gain="1000/mV", dx="426783006,59118001", raw=None, fmt="16x1+24"):
    raw = np.zeros((1, len(leads)), int) if raw is None else raw.astype(int)
    body = [
        f"E1.mat {fmt} {gain} 16 0 {raw[0, i]} {raw[:, i].sum() % 65536} 0 {lead}"
        for i, lead in enumerate(leads)
    ]
    return "\n".join(["E1 12 500 5000", *body, "#Age: 60", f"# Dx: {dx}"])


def test_external_header_signal_and_labels(tmp_path):
    order = [*reversed(LEADS)]
    names = [{"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}.get(n, n) for n in order]
    raw = np.tile(np.arange(12, dtype="<i2") * 1000 + 100, (5000, 1))
    header = read_header(make_header(names, gain="1000.0(100)/mV", raw=raw))
    (tmp_path / "E1.mat").write_bytes(b"\0" * 24 + raw.tobytes())
    x = to_100hz(read_signal(tmp_path / "E1.mat", header), header["rate"])
    assert x.shape == (12, 1000)
    np.testing.assert_allclose(x, np.arange(11, -1, -1)[:, None] * np.ones((1, 1000)), atol=1e-3)
    y = dict(zip(LABELS, external_labels(header["codes"]), strict=True))
    assert {k for k, v in y.items() if v} == {"SR", "CRBBB"}
    raw[7, 3] += 1
    (tmp_path / "E1.mat").write_bytes(b"\0" * 24 + raw.tobytes())
    with pytest.raises(ValueError, match="checksum"):
        read_signal(tmp_path / "E1.mat", header)


def test_external_codes_are_not_shared_between_labels():
    codes = [c for group in LABELS.values() for c in group]
    assert len(codes) == len(set(codes))


def test_resampling_keeps_heart_frequencies_and_removes_aliases():
    t = np.arange(5000) / 500
    low, high = (to_100hz(np.tile(np.sin(2 * np.pi * f * t), (12, 1)), 500) for f in (10, 90))
    want = np.sin(2 * np.pi * 10 * np.arange(1000) / 100)
    np.testing.assert_allclose(low[0, 20:-20], want[20:-20], atol=0.02)
    assert np.abs(high[0, 20:-20]).max() < 0.02


def test_augment_is_off_by_default_and_bounded():
    x = torch.randn(64, 12, 250)
    state = torch.get_rng_state()
    assert torch.equal(augment(x), x)
    assert torch.equal(torch.get_rng_state(), state)  # old recipes train exactly as before
    factor = (augment(x, scale=0.2) / x).mean(dim=(1, 2))
    assert factor.min() >= 0.799 and factor.max() <= 1.201 and factor.std() > 0.05
    zero = torch.zeros(64, 12, 1000)
    assert 0.3 < augment(zero, wander=0.5).abs().max() <= 0.5
    spread = augment(zero, noise=0.1).std(dim=(1, 2))
    assert spread.max() < 0.11 and spread.std() > 0.01


def test_integrated_gradients_add_up_to_the_score_change():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12 * 250, 3))
    x = torch.randn(12, 1000)
    x[4] = 0
    saliency, change = integrated_gradients(model, x, target=1, crop=250, stride=125)
    assert saliency.shape == x.shape and abs(change) > 1e-3
    assert saliency.sum().item() == pytest.approx(change, abs=1e-3)
    assert saliency[4].abs().max() == 0


def test_release_matches_the_evaluation_path_and_ignores_missing_leads():
    torch.manual_seed(0)
    model = LeadLite(5, mask_input=True).eval()
    mean, std = np.linspace(-0.1, 0.1, 12), np.linspace(0.1, 0.4, 12)
    full = FullRecord(model, mean, std, crop=250, stride=125, temperature=1.3).eval()
    x, mask = torch.randn(3, 12, 1000), lead_mask(("I", "V2"))
    norm = (x - torch.tensor(mean).float()[:, None]) / torch.tensor(std).float()[:, None]
    expected = apply_temperature(predict(model, norm, 250, 125, "mean", 8, mask), 1.3)
    broken = x.clone()
    broken[:, mask == 0] = float("nan")
    with torch.no_grad():
        actual = full(broken, mask.expand(3, -1)).numpy()
    assert np.abs(actual - expected).max() < 0.01


def test_cutoffs_come_from_the_largest_named_set_present():
    cfg = {"thresholds": {str(k): [k] for k in LEAD_SETS}}
    assert cutoffs_for(cfg, set(LEADS)) == ([12], True)
    assert cutoffs_for(cfg, {"I", "II"}) == ([2], True)
    assert cutoffs_for(cfg, {"I", "II", "V2", "V6"}) == ([3], False)
    assert cutoffs_for(cfg, {"V5"}) == ([1], False)


def test_saliency_is_zero_on_missing_leads():
    torch.manual_seed(0)
    model, mask = LeadLite(5, mask_input=True), lead_mask(("I", "II"))
    x = torch.randn(12, 1000) * mask[:, None]
    saliency, change = integrated_gradients(model, x, 0, 250, 125, steps=128, mask=mask)
    assert saliency[2:].abs().max() == 0 and saliency[:2].abs().max() > 0
    assert saliency.sum().item() == pytest.approx(change, abs=0.02)


def test_new_ecg_is_read_resampled_and_checked(tmp_path):
    t = np.arange(5500) / 500
    one, two = np.sin(2 * np.pi * 1.2 * t), 0.5 * np.sin(2 * np.pi * 3 * t)
    frame = pd.DataFrame({"i": one, "II": two, "III": two - one}) * 1000
    frame.to_csv(tmp_path / "a.csv", index=False)
    x, present = read_ecg(tmp_path / "a.csv", rate=500, unit="uV")
    assert present.tolist() == [1, 1, 1] + [0] * 9
    assert np.abs(x[0] - one[:5000:5]).max() < 0.02
    assert warnings_for(x, present) == []
    assert "check the unit" in warnings_for(x * 1000, present)[0]
    assert "lead names" in warnings_for(x[[1, 2, 0, *range(3, 12)]], present)[0]
    with pytest.raises(ValueError, match="10 seconds"):
        read_ecg(tmp_path / "a.csv", rate=1000)
    frame.rename(columns={"i": "time"}).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="lead names"):
        read_ecg(tmp_path / "b.csv", rate=500)


def test_accuracy_counts():
    y, p = np.array([[1.0], [1], [0], [0]]), np.array([[0.9], [0.4], [0.6], [0.1]])
    (row,) = accuracy(y, p, p >= 0.5, n_boot=50)
    assert row["auc"] == pytest.approx(0.75)
    assert [row[k] for k in ("found", "missed", "false_alarm", "cleared")] == [1, 1, 1, 1]
