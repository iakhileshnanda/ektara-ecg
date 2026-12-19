"""Final numbers on PTB-XL fold 10. Opened once, after every design choice was frozen.

Temperatures and cut-offs come from calibration.json, fitted on fold 9. Nothing is fitted here.
Without --final-test this is a rehearsal on fold 9. With it, the script refuses to run twice.

Usage: python scripts/final_test.py --five runs/lead_curve_*.json --all runs/external_*.json
The two files only supply the run names for each group.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from leadlite.calibrate import apply_temperature, brier, ece, f1_scores, reliability
from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import TEST_FOLD, VAL_FOLD
from leadlite.evaluate import load_fold, predict_run
from leadlite.metrics import class_aucs, macro_ap, weighted_aucs

N_BOOT = 1000


def score(runs_by_group: dict[str, list[str]], fold: int) -> dict:
    configs = {
        r: yaml.safe_load((Path("runs") / r / "config.yaml").read_text())
        for runs in runs_by_group.values()
        for r in runs
    }
    cfg = configs[runs_by_group["robust"][0]]
    _, split, classes, patients = load_fold(cfg["raw"], cfg["processed"], cfg["label_set"], fold)
    y = split.y
    unique, member = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(0)
    weights = np.stack(
        [np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[member]
         for _ in range(N_BOOT)]
    ).astype(np.float64)  # fmt: skip

    rows, diffs, boots = [], [], {}
    for group, runs in runs_by_group.items():
        for size, names in LEAD_SETS.items():
            # Specialists are scored on their own lead set only.
            use = [r for r in runs if group in ("robust", "plain")
                   or configs[r].get("leads", 12) == size]  # fmt: skip
            if not use:
                continue
            if sorted(configs[r]["seed"] for r in use) != [0, 1, 2]:
                raise SystemExit(f"{group} {size}: expected seeds 0, 1, 2")
            probs = [predict_run(Path("runs") / r, fold, names) for r in use]
            each = np.array([class_aucs(y, p) for p in probs])
            seeds = np.nanmean(each, axis=1)
            boots[group, size] = np.mean([weighted_aucs(y, p, weights) for p in probs], axis=0)
            aps = [macro_ap(y, p) for p in probs]
            row = {
                "group": group,
                "leads": size,
                "auc": float(seeds.mean()),
                "seeds": seeds.tolist(),
                "ci95": np.percentile(boots[group, size], [2.5, 97.5]).tolist(),
                "ap": float(np.mean([a for a, _ in aps])),
                "no_skill_ap": aps[0][1],
                "auc_per_class": dict(zip(classes, each.mean(axis=0).tolist(), strict=True)),
            }
            if group == "robust":
                after, f1 = [], []
                for r, p in zip(use, probs, strict=True):
                    saved = json.loads((Path("runs") / r / "calibration.json").read_text())
                    after.append(apply_temperature(p, saved["temperature"][str(size)]))
                    cuts = np.array(saved["thresholds"][str(size)], dtype=float)
                    f1.append(f1_scores(y, after[-1], cuts))
                row |= {
                    "ece_before": float(np.mean([ece(y, p) for p in probs])),
                    "ece": float(np.mean([ece(y, p) for p in after])),
                    "brier_before": float(np.mean([brier(y, p) for p in probs])),
                    "brier": float(np.mean([brier(y, p) for p in after])),
                    "f1": float(np.nanmean(np.mean(f1, axis=0))),
                    "f1_per_class": dict(zip(classes, np.mean(f1, axis=0).tolist(), strict=True)),
                    "reliability": reliability(np.concatenate([y] * 3), np.concatenate(after)),
                }
            rows.append(row)
            print(group, size, f"{row['auc']:.4f}", np.round(row["ci95"], 4),
                  {k: round(row[k], 4) for k in ("ap", "f1", "ece_before", "ece") if k in row},
                  flush=True)  # fmt: skip
    point = {(r["group"], r["leads"]): r["auc"] for r in rows}
    for group, size in boots:
        if group != "robust":
            d = boots["robust", size] - boots[group, size]
            diff = point["robust", size] - point[group, size]
            ci = np.percentile(d, [2.5, 97.5]).tolist()
            diffs.append({"rival": group, "leads": size, "diff": diff, "ci95": ci})
            print("robust minus", group, size, f"{diff:+.4f}", np.round(ci, 4))
    return {"n": len(y), "patients": len(unique), "classes": classes, "runs": runs_by_group,
            "rows": rows, "diffs": diffs}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--five", type=Path, required=True)
    parser.add_argument("--all", type=Path, required=True)
    parser.add_argument("--final-test", action="store_true", help="open fold 10, once")
    args = parser.parse_args()
    out = Path("runs") / ("final_test.json" if args.final_test else "final_test_rehearsal.json")
    if args.final_test and out.exists():
        raise SystemExit(f"{out} exists: fold 10 was already opened")
    fold = TEST_FOLD if args.final_test else VAL_FOLD
    result = {"fold": fold}
    for name, path in (("superclass", args.five), ("all", args.all)):
        print(name)
        result[name] = score(json.loads(path.read_text())["runs"], fold)
    out.write_text(json.dumps(result, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
