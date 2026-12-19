"""Lead curve on fold 9: one lead-robust model against specialists for each lead set.

Every group has three seeds. Differences are paired: all models see the same resampled patients.

Usage: python scripts/lead_curve.py --robust RUNS --plain RUNS --lite RUNS --base RUNS
  --robust  one model trained with hidden leads
  --plain   LeadLite trained on 12 leads only, then tested with leads missing
  --lite    LeadLite specialists (all lead sets), --base  baseline specialists (all lead sets)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import VAL_FOLD
from leadlite.evaluate import load_fold, predict_run
from leadlite.metrics import class_aucs

# Never used as a named training set, to test the "any leads" claim.
OTHER_SETS = {
    "II only": ("II",),
    "V5 only": ("V5",),
    "V1-V6": ("V1", "V2", "V3", "V4", "V5", "V6"),
    "AVR+V3+V6": ("AVR", "V3", "V6"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for group in ("robust", "plain", "lite", "base"):
        parser.add_argument(f"--{group}", type=Path, nargs="+", required=True)
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()

    cfg = yaml.safe_load((args.robust[0] / "config.yaml").read_text())
    _, split, classes, patients = load_fold(
        cfg["raw"], cfg["processed"], cfg["label_set"], VAL_FOLD
    )
    y = split.y

    def specialists(runs: list[Path], size: int) -> list[Path]:
        found = [
            r
            for r in runs
            if yaml.safe_load((r / "config.yaml").read_text()).get("leads", 12) == size
        ]
        if len(found) != 3:
            raise SystemExit(f"expected 3 specialists for {size} leads, found {len(found)}")
        return found

    probs: dict[tuple[str, str], list[np.ndarray]] = {}
    for size, names in LEAD_SETS.items():
        groups = {
            "robust": args.robust,
            "plain": args.plain,
            "lite": specialists(args.lite, size),
            "base": specialists(args.base, size),
        }
        for group, runs in groups.items():
            probs[group, str(size)] = [predict_run(r, VAL_FOLD, names) for r in runs]
    for label, names in OTHER_SETS.items():
        for group, runs in {"robust": args.robust, "plain": args.plain}.items():
            probs[group, label] = [predict_run(r, VAL_FOLD, names) for r in runs]

    order = np.argsort(patients, kind="stable")
    members = np.split(order, np.flatnonzero(np.diff(patients[order])) + 1)
    rng = np.random.default_rng(0)
    draws = [
        np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        for _ in range(args.n)
    ]

    def auc(p: np.ndarray, idx: np.ndarray | slice = slice(None)) -> float:
        return float(np.nanmean(class_aucs(y[idx], p[idx])))

    boot = {key: np.array([np.mean([auc(p, d) for p in ps]) for d in draws])
            for key, ps in probs.items()}  # fmt: skip
    rows = []
    for (group, leads), ps in probs.items():
        seeds = [auc(p) for p in ps]
        per_class = np.mean([class_aucs(y, p) for p in ps], axis=0)
        rows.append(
            {
                "group": group,
                "leads": leads,
                "auc": float(np.mean(seeds)),
                "seeds": seeds,
                "ci95": np.percentile(boot[group, leads], [2.5, 97.5]).tolist(),
                "auc_per_class": dict(zip(classes, per_class.tolist(), strict=True)),
            }
        )
        print(group, leads, round(rows[-1]["auc"], 4), np.round(seeds, 4), flush=True)
    diffs = []
    for rival in ("lite", "base", "plain"):
        sizes = [leads for group, leads in probs if group == rival]
        for leads in sizes:
            d = boot["robust", leads] - boot[rival, leads]
            point = np.mean([auc(p) for p in probs["robust", leads]]) - np.mean(
                [auc(p) for p in probs[rival, leads]]
            )
            diffs.append(
                {
                    "rival": rival,
                    "leads": leads,
                    "diff": float(point),
                    "ci95": np.percentile(d, [2.5, 97.5]).tolist(),
                }
            )
            print("robust minus", rival, leads, round(float(point), 4),
                  np.round(diffs[-1]["ci95"], 4), flush=True)  # fmt: skip
    out = Path("runs") / f"lead_curve_{time.strftime('%Y%m%d-%H%M%S')}.json"
    runs = {g: [r.name for r in getattr(args, g)] for g in ("robust", "plain", "lite", "base")}
    out.write_text(
        json.dumps({"fold": VAL_FOLD, "runs": runs, "rows": rows, "diffs": diffs}, indent=2)
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
