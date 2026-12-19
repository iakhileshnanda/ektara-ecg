"""Check our 500 -> 100 Hz conversion on PTB-XL fold 9, where official 100 Hz files exist.

Usage: python scripts/check_resampling.py runs/<run> [runs/<run> ...]
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import yaml

from leadlite.data.external import to_100hz
from leadlite.data.ptbxl import LEADS, VAL_FOLD, load_metadata, load_norm_stats
from leadlite.evaluate import load_fold, predict_signals
from leadlite.metrics import macro_auc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    cfg = yaml.safe_load((args.runs[0] / "config.yaml").read_text())
    x, split, classes, _ = load_fold(cfg["raw"], cfg["processed"], cfg["label_set"], VAL_FOLD)
    names = load_metadata(Path(cfg["raw"])).loc[split.ecg_id, "filename_hr"]

    ours = []
    with zipfile.ZipFile("data/raw/ptb-xl-1.0.3.zip") as z:
        root = next(n for n in z.namelist() if n.endswith("ptbxl_database.csv")).rpartition("/")[0]
        for name in names:
            header = z.read(f"{root}/{name}.hea").decode().splitlines()
            rows = [line.split() for line in header[1:13]]
            assert tuple(r[-1].upper() for r in rows) == LEADS
            assert all(r[1] == "16" and r[2] == "1000.0(0)/mV" for r in rows), rows[0]
            raw = np.frombuffer(z.read(f"{root}/{name}.dat"), dtype="<i2").reshape(5000, 12)
            ours.append(to_100hz(raw.T / 1000.0, 500))
    ours = np.stack(ours)
    diff = ours - split.x
    flat = split.x.std(axis=2) < 1e-6
    corr = np.array(
        [np.corrcoef(a, b)[0, 1] for a, b in zip(ours[~flat], split.x[~flat], strict=True)]
    )
    mean, std = load_norm_stats(Path(cfg["processed"]))
    x500 = torch.from_numpy((ours - mean[:, None]) / std[:, None]).to(x.device)
    lead = tuple(LEADS)
    result = {
        "records": len(ours),
        "median_abs_diff_mv": float(np.median(np.abs(diff))),
        "correlation_median": float(np.median(corr)),
        "correlation_1st_percentile": float(np.percentile(corr, 1)),
        "auc_official_100hz": [
            macro_auc(split.y, predict_signals(r, x, len(classes), lead))[0] for r in args.runs
        ],
        "auc_our_100hz": [
            macro_auc(split.y, predict_signals(r, x500, len(classes), lead))[0] for r in args.runs
        ],
    }
    Path("runs/check_resampling.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
