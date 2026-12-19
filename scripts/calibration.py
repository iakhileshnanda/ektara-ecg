"""Fit temperatures and thresholds on fold 9, and measure them on patients they were not fitted on.

Fold 9 is cut into five parts by patient. Each part is scored with values fitted on the other
four. The shipped values are then fitted on all of fold 9 and saved as calibration.json in the run.

Rule set in advance: one shared temperature for all lead sets, unless a temperature per lead set
lowers the held-out log loss by more than 1%.

Usage: python scripts/calibration.py runs/<run> [runs/<run> ...]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from leadlite.calibrate import (
    apply_temperature,
    best_thresholds,
    brier,
    ece,
    f1_scores,
    fit_temperature,
    log_loss,
    patient_parts,
    reliability,
)
from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import VAL_FOLD
from leadlite.evaluate import load_fold, predict_run
from leadlite.metrics import macro_ap, macro_auc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    cfg = yaml.safe_load((args.runs[0] / "config.yaml").read_text())
    _, split, classes, patients = load_fold(cfg["raw"], cfg["processed"], cfg["label_set"], 9)
    y, parts = split.y, patient_parts(patients)
    sizes = list(LEAD_SETS)

    raw, held_out, saved, f1 = {}, {"shared": {}, "per_set": {}}, {}, {}
    for run in args.runs:
        p = {k: predict_run(run, VAL_FOLD, LEAD_SETS[k]) for k in sizes}
        out = {name: {k: np.zeros(y.shape) for k in sizes} for name in held_out}
        f1_run = {k: np.zeros(y.shape, dtype=bool) for k in sizes}
        for part in range(5):
            fit, use = parts != part, parts == part
            shared = fit_temperature(
                np.concatenate([y[fit]] * len(sizes)), np.concatenate([p[k][fit] for k in sizes])
            )
            for k in sizes:
                own = fit_temperature(y[fit], p[k][fit])
                out["shared"][k][use] = apply_temperature(p[k][use], shared)
                out["per_set"][k][use] = apply_temperature(p[k][use], own)
                cut = best_thresholds(y[fit], p[k][fit])
                f1_run[k][use] = p[k][use] >= np.where(np.isfinite(cut), cut, np.inf)
        raw[run] = p
        for name in held_out:
            held_out[name][run] = out[name]
        f1[run] = {
            k: f1_scores(y, f1_run[k].astype(float), np.full(y.shape[1], 0.5)) for k in sizes
        }
        saved[run] = {
            "shared": fit_temperature(
                np.concatenate([y] * len(sizes)), np.concatenate([p[k] for k in sizes])
            ),
            "per_set": {k: fit_temperature(y, p[k]) for k in sizes},
        }

    def mean(fn, source) -> dict:
        return {k: float(np.mean([fn(y, source[r][k]) for r in args.runs])) for k in sizes}

    variants = {"before": raw, **held_out}
    table = {
        name: {"ece": mean(ece, src), "brier": mean(brier, src), "log_loss": mean(log_loss, src)}
        for name, src in variants.items()
    }
    loss = {name: np.mean(list(t["log_loss"].values())) for name, t in table.items()}
    gain = float(1 - loss["per_set"] / loss["shared"])
    chosen = "per_set" if gain > 0.01 else "shared"

    for run in args.runs:
        temps = saved[run]
        t = {k: temps["per_set"][k] if chosen == "per_set" else temps["shared"] for k in sizes}
        cuts = {k: best_thresholds(y, apply_temperature(raw[run][k], t[k])).tolist() for k in sizes}
        (run / "calibration.json").write_text(
            json.dumps({"classes": classes, "temperature": t, "thresholds": cuts}, indent=1)
        )

    result = {
        "label_set": cfg["label_set"],
        "runs": [r.name for r in args.runs],
        "n": len(y),
        "chosen": chosen,
        "per_set_log_loss_gain": gain,
        "temperatures": {r.name: saved[r] for r in args.runs},
        "metrics": table,
        "macro_auc": mean(lambda a, b: macro_auc(a, b)[0], raw),
        "macro_ap": mean(lambda a, b: macro_ap(a, b)[0], raw),
        "macro_f1": {k: float(np.mean([np.nanmean(f1[r][k]) for r in args.runs])) for k in sizes},
        "f1_per_class_12": dict(
            zip(classes, np.mean([f1[r][12] for r in args.runs], axis=0).tolist(), strict=True)
        ),
        "reliability": {
            name: {
                k: reliability(
                    np.concatenate([y] * len(args.runs)),
                    np.concatenate([variants[key][r][k] for r in args.runs]),
                )
                for k in sizes
            }
            for name, key in (("before", "before"), ("after", chosen))
        },
    }
    out = Path("runs") / f"calibration_{cfg['label_set']}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(result, indent=1))
    print("chosen", chosen, "per-set gain", round(gain, 5))
    for r in args.runs:
        print(r.name, {k: round(v, 3) for k, v in saved[r]["per_set"].items()},
              "shared", round(saved[r]["shared"], 3))  # fmt: skip
    for name, t in table.items():
        for metric, values in t.items():
            print(name, metric, {k: round(v, 4) for k, v in values.items()})
    print("AP", {k: round(v, 3) for k, v in result["macro_ap"].items()})
    print("F1", {k: round(v, 3) for k, v in result["macro_f1"].items()})
    for name in ("before", "after"):
        rows = result["reliability"][name][12]
        points = [(r["n"], round(r["score"], 3), round(r["observed"], 3)) for r in rows]
        print(name, "12 leads", points)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
