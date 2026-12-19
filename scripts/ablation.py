"""Change one thing at a time in the lead-robust recipe, and score on fold 9.

Each group has three seeds. The score is the macro AUC averaged over the six lead sets.
Differences are paired: all models see the same resampled patients.
"noisy" adds strong drift and white noise (twice the training maximum) to the same ECGs.

Usage: python scripts/ablation.py --group final=RUN,RUN,RUN --group no_mask=RUN,RUN,RUN ...
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from leadlite.data.augment import drift
from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import VAL_FOLD
from leadlite.evaluate import load_fold, predict_signals
from leadlite.metrics import class_aucs, weighted_aucs

WANDER, NOISE = 1.0, 0.2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", required=True, metavar="NAME=RUN,RUN,RUN")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    groups = {}
    for item in args.group:
        name, runs = item.split("=", 1)
        groups[name] = [Path(r) for r in runs.split(",")]
        seeds = [yaml.safe_load((r / "config.yaml").read_text())["seed"] for r in groups[name]]
        if sorted(seeds) != [0, 1, 2]:
            raise SystemExit(f"{name}: expected seeds 0, 1, 2, found {seeds}")
    if next(iter(groups)) != "final":
        raise SystemExit("the first group must be final")

    cfg = yaml.safe_load((groups["final"][0] / "config.yaml").read_text())
    x, split, classes, patients = load_fold(
        cfg["raw"], cfg["processed"], cfg["label_set"], VAL_FOLD
    )
    torch.manual_seed(0)
    noisy = x + WANDER * drift(*x.shape, x) + NOISE * torch.randn_like(x)
    y = split.y
    unique, member = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(0)
    weights = np.stack(
        [np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[member]
         for _ in range(args.n)]
    ).astype(np.float64)  # fmt: skip

    rows, boots = [], {}
    for condition, signals in (("clean", x), ("noisy", noisy)):
        for name, runs in groups.items():
            aucs, boot = np.empty((3, len(LEAD_SETS))), np.zeros(args.n)
            per_class = np.zeros(len(classes))
            for i, run in enumerate(runs):
                for j, leads in enumerate(LEAD_SETS.values()):
                    p = predict_signals(run, signals, len(classes), leads)
                    each = class_aucs(y, p)
                    aucs[i, j] = each.mean()
                    per_class += each / aucs.size
                    whole = weighted_aucs(y, p, np.ones((1, len(y))))[0]
                    assert abs(whole - aucs[i, j]) < 1e-4
                    boot += weighted_aucs(y, p, weights) / aucs.size
            boots[condition, name] = boot
            row = {
                "condition": condition,
                "group": name,
                "auc": float(aucs.mean()),
                "seeds": aucs.mean(axis=1).tolist(),
                "by_leads": dict(zip(map(str, LEAD_SETS), aucs.mean(axis=0).tolist(), strict=True)),
                "per_class": dict(zip(classes, per_class.tolist(), strict=True)),
            }
            if name != "final":
                base = next(r for r in rows if r["condition"] == condition)
                d = boot - boots[condition, "final"]
                row["minus_final"] = row["auc"] - base["auc"]
                row["ci95"] = np.percentile(d, [2.5, 97.5]).tolist()
                row["minus_final_by_seed"] = (np.array(row["seeds"]) - base["seeds"]).tolist()
            rows.append(row)
            extra = (
                f"{row['minus_final']:+.4f} {np.round(row['ci95'], 4)} "
                f"seeds {np.round(row['minus_final_by_seed'], 4)}"
                if name != "final"
                else ""
            )
            print(condition, name, f"{row['auc']:.4f}", extra,
                  {k: round(v, 3) for k, v in row["by_leads"].items()}, flush=True)  # fmt: skip
    out = args.out / f"ablation_{time.strftime('%Y%m%d-%H%M%S')}.json"
    names = {k: [r.name for r in v] for k, v in groups.items()}
    out.write_text(json.dumps({"fold": VAL_FOLD, "runs": names, "rows": rows}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
