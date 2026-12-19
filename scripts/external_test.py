"""Score frozen 71-label models on other hospitals' ECGs, with no retraining or retuning.

Temperatures and yes/no thresholds come from PTB-XL fold 9. Fold 9 scores on the same labels are
shown as the home reference. Intervals resample records, as these files give no patient ids.

Usage: python scripts/external_test.py --robust RUNS --lite RUNS --base RUNS
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from leadlite.calibrate import apply_temperature, brier, ece, f1_scores, reliability
from leadlite.data.external import LABELS, MAIN_LABELS, SOURCES
from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import VAL_FOLD, load_norm_stats
from leadlite.evaluate import load_fold, predict_signals
from leadlite.metrics import class_aucs, macro_ap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for group in ("robust", "lite", "base"):
        parser.add_argument(f"--{group}", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()

    cfg = yaml.safe_load((args.robust[0] / "config.yaml").read_text())
    if cfg["label_set"] != "all":
        raise SystemExit("the external test needs 71-label models")
    x9, split, classes, _ = load_fold(cfg["raw"], cfg["processed"], "all", VAL_FOLD)
    cols = [classes.index(name) for name in LABELS]
    main_idx = [list(LABELS).index(name) for name in MAIN_LABELS]
    mean, std = load_norm_stats(Path(cfg["processed"]))
    rng = np.random.default_rng(0)

    def load(source: str):
        if source == "ptbxl_fold9":
            return x9, split.y[:, cols]
        data = np.load(args.data / f"external_{source}.npz")
        if data["labels"].tolist() != list(LABELS):
            raise SystemExit("label table changed, rerun prepare_external.py")
        x = (data["x"] - mean[:, None]) / std[:, None]
        return torch.from_numpy(x).to(x9.device), data["y"]

    rows = []
    for source in ("ptbxl_fold9", *SOURCES):
        x, y = load(source)
        draws = [rng.integers(0, len(y), len(y)) for _ in range(args.n)]
        base12 = None
        for group, k in [("base", 12), ("lite", 12), *(("robust", k) for k in LEAD_SETS)]:
            runs = getattr(args, group)
            probs = [predict_signals(r, x, len(classes), LEAD_SETS[k])[:, cols] for r in runs]
            aucs = np.array([class_aucs(y, p) for p in probs])
            boot = np.array(
                [
                    np.mean([np.nanmean(class_aucs(y[d], p[d])[main_idx]) for p in probs])
                    for d in draws
                ]
            )
            row = {
                "source": source,
                "group": group,
                "leads": k,
                "n": len(y),
                "main_auc": float(np.nanmean(aucs[:, main_idx])),
                "main_auc_seeds": np.nanmean(aucs[:, main_idx], axis=1).tolist(),
                "ci95": np.nanpercentile(boot, [2.5, 97.5]).tolist(),
                "auc": dict(zip(LABELS, aucs.mean(axis=0).tolist(), strict=True)),
                "main_ap": float(
                    np.mean([macro_ap(y[:, main_idx], p[:, main_idx])[0] for p in probs])
                ),
                "positives": dict(zip(LABELS, y.sum(axis=0).astype(int).tolist(), strict=True)),
            }
            if group == "base":
                base12 = boot
            elif k == 12:
                row["minus_base_ci95"] = np.nanpercentile(boot - base12, [2.5, 97.5]).tolist()
            if group == "robust":
                ym, cal = y[:, main_idx], []
                for r, p in zip(runs, probs, strict=True):
                    c = json.loads((r / "calibration.json").read_text())
                    q = apply_temperature(p, c["temperature"][str(k)])
                    cut = np.array(c["thresholds"][str(k)], dtype=float)[cols]
                    cal.append((p[:, main_idx], q[:, main_idx], f1_scores(y, q, cut)))
                f1 = np.mean([c[2] for c in cal], axis=0)
                row |= {
                    "ece_before": float(np.mean([ece(ym, c[0]) for c in cal])),
                    "ece_after": float(np.mean([ece(ym, c[1]) for c in cal])),
                    "brier_before": float(np.mean([brier(ym, c[0]) for c in cal])),
                    "brier_after": float(np.mean([brier(ym, c[1]) for c in cal])),
                    "main_f1": float(np.nanmean(f1[main_idx])),
                    "f1": dict(zip(LABELS, f1.tolist(), strict=True)),
                    "reliability": reliability(
                        np.concatenate([ym] * len(cal)), np.concatenate([c[1] for c in cal])
                    ),
                }
            rows.append(row)
            print(source, group, k, "AUC", round(row["main_auc"], 4), np.round(row["ci95"], 4),
                  *(f"{m} {row[m]:.3f}" for m in ("main_ap", "ece_after", "main_f1") if m in row),
                  flush=True)  # fmt: skip
            print("   ", {c: round(v, 3) for c, v in row["auc"].items()}, flush=True)
        del x
    out = args.out / f"external_{time.strftime('%Y%m%d-%H%M%S')}.json"
    runs = {g: [r.name for r in getattr(args, g)] for g in ("robust", "lite", "base")}
    out.write_text(json.dumps({"runs": runs, "rows": rows}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
