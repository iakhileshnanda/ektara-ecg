"""Score trained runs on fold 9 (default) or, with --final-test, on fold 10.

Usage: python -m leadlite.evaluate runs/<run> [runs/<run> ...] [--final-test]
"""

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml

from leadlite.data.leads import LEAD_SETS, lead_mask
from leadlite.data.ptbxl import (
    N_LEADS,
    TEST_FOLD,
    VAL_FOLD,
    load_metadata,
    load_norm_stats,
    load_split,
)
from leadlite.metrics import bootstrap_macro_auc, macro_ap, macro_auc
from leadlite.models import build_model
from leadlite.train import predict


@lru_cache(maxsize=4)
def load_fold(raw: str, processed: str, label_set: str, fold: int):
    """Normalised signals on the device, the split, class names and patient ids."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split, classes = load_split(Path(processed), Path(raw), (fold,), label_set)
    mean, std = load_norm_stats(Path(processed))
    x = torch.from_numpy((split.x - mean[:, None]) / std[:, None]).to(device)
    patients = load_metadata(Path(raw)).loc[split.ecg_id, "patient_id"].to_numpy()
    return x, split, classes, patients


def predict_signals(
    run: Path, x: torch.Tensor, n_classes: int, lead_names: tuple[str, ...], pool: str | None = None
) -> np.ndarray:
    """Probabilities of a trained run on normalised signals, with only these leads present."""
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    model = build_model(cfg, n_classes).to(x.device)
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True))
    mask = None if len(lead_names) == N_LEADS else lead_mask(lead_names, x.device)
    return predict(
        model, x, cfg["crop"], cfg["eval_stride"], pool or cfg["eval_pool"], cfg["batch_size"], mask
    )


def predict_run(
    run: Path, fold: int, lead_names: tuple[str, ...], pool: str | None = None
) -> np.ndarray:
    """The same, on one PTB-XL fold."""
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    x, _, classes, _ = load_fold(cfg["raw"], cfg["processed"], cfg["label_set"], fold)
    return predict_signals(run, x, len(classes), lead_names, pool)


def evaluate(
    run: Path, fold: int, pool: str | None = None, n_boot: int = 1000, leads: int | None = None
) -> dict:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    _, split, classes, patients = load_fold(cfg["raw"], cfg["processed"], cfg["label_set"], fold)
    pool, leads = pool or cfg["eval_pool"], leads or cfg.get("leads", 12)
    probs = predict_run(run, fold, LEAD_SETS[leads], pool)
    auc, per_class = macro_auc(split.y, probs)
    ap, no_skill = macro_ap(split.y, probs)
    result = {
        "run": run.name,
        "fold": fold,
        "label_set": cfg["label_set"],
        "seed": cfg["seed"],
        "pool": pool,
        "leads": leads,
        "n": len(probs),
        "macro_auc": auc,
        "macro_ap": ap,
        "no_skill_ap": no_skill,
        "classes_scored": int(np.isfinite(per_class).sum()),
        "auc_per_class": dict(zip(classes, per_class.round(5).tolist(), strict=True)),
    }
    if n_boot:
        result["auc_ci95"] = bootstrap_macro_auc(split.y, probs, patients, n_boot)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--final-test", action="store_true", help="open fold 10; milestones only")
    args = parser.parse_args()
    fold = TEST_FOLD if args.final_test else VAL_FOLD
    results = [evaluate(run, fold) for run in args.runs]
    for r in results:
        print(r["label_set"], "seed", r["seed"], "AUC", round(r["macro_auc"], 4),
              "CI", np.round(r["auc_ci95"], 4), "AP", round(r["macro_ap"], 4),
              "classes", r["classes_scored"])  # fmt: skip
    out = Path("runs") / f"eval_fold{fold}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
