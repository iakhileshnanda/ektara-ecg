"""Find which labels break the confidence at other hospitals. Diagnosis only, nothing is refitted.

Per label, 12 leads: the mean calibrated score, the true rate, and the calibration error (ECE).
Also the share of each rhythm group that the model calls sinus rhythm (SR).

Usage: python scripts/external_confidence.py --robust RUNS
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from leadlite.calibrate import apply_temperature, ece
from leadlite.data.external import LABELS, MAIN_LABELS, SOURCES
from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import VAL_FOLD, load_norm_stats
from leadlite.evaluate import load_fold, predict_signals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robust", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    cfg = yaml.safe_load((args.robust[0] / "config.yaml").read_text())
    processed = Path(cfg["processed"])
    x9, split, classes, _ = load_fold(cfg["raw"], cfg["processed"], "all", VAL_FOLD)
    cols = [classes.index(name) for name in LABELS]
    mean, std = load_norm_stats(processed)
    index = {name: i for i, name in enumerate(LABELS)}
    other = [index[c] for c in MAIN_LABELS if c not in ("SR", "SBRAD")]

    result = {}
    for source in ("ptbxl_fold9", *SOURCES):
        if source == "ptbxl_fold9":
            x, y = x9, split.y[:, cols]
        else:
            data = np.load(processed / f"external_{source}.npz")
            x = torch.from_numpy((data["x"] - mean[:, None]) / std[:, None]).to(x9.device)
            y = data["y"]
        probs, cuts = [], []
        for run in args.robust:
            c = json.loads((run / "calibration.json").read_text())
            p = predict_signals(run, x, len(classes), LEAD_SETS[12])[:, cols]
            probs.append(apply_temperature(p, c["temperature"]["12"]))
            cuts.append(np.array(c["thresholds"]["12"], dtype=float)[cols])
        labels = {}
        for c in MAIN_LABELS:
            i = index[c]
            labels[c] = {
                "true_rate": float(y[:, i].mean()),
                "mean_score": float(np.mean([p[:, i].mean() for p in probs])),
                "flagged": float(
                    np.mean([(p[:, i] >= t[i]).mean() for p, t in zip(probs, cuts, strict=True)])
                ),
                "ece": float(np.mean([ece(y[:, [i]], p[:, [i]]) for p in probs])),
            }
        called_sr = {}
        for c in ("SR", "SBRAD", "STACH", "AFIB"):
            rows = y[:, index[c]] == 1
            j = index["SR"]
            called_sr[c] = float(
                np.mean([(p[rows, j] >= t[j]).mean() for p, t in zip(probs, cuts, strict=True)])
            )
        both = float((y[:, index["SR"]] * y[:, index["SBRAD"]]).sum())
        rest = float(np.mean([ece(y[:, other], p[:, other]) for p in probs]))
        neither = y[:, [index[c] for c in ("SR", "SBRAD", "STACH", "AFIB", "AFLT", "SARRH")]]
        result[source] = {
            "labels": labels,
            "called_sr": called_sr,
            "sr_and_sbrad": both,
            "no_rhythm_label": float((neither.sum(axis=1) == 0).mean()),
            "ece_without_sr_sbrad": rest,
        }
        print(source, f"| ECE without SR and SBRAD {rest:.4f} | labelled both {both:.0f}",
              f"| no rhythm label {result[source]['no_rhythm_label']:.3f}")  # fmt: skip
        for c, v in labels.items():
            print("  ", c, {k: round(a, 3) for k, a in v.items()})
        print("   called SR:", {k: round(v, 3) for k, v in called_sr.items()})
        del x
    out = args.out / f"confidence_by_label_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"runs": [r.name for r in args.robust], "sources": result}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
