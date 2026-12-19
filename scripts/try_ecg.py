"""Score ECGs the model has never seen, and check the answers if the true labels are known.

Research only, not for diagnosis. Everything stays on this computer.

One ECG:    python scripts/try_ecg.py my_ecg.csv --rate 500
A folder:   python scripts/try_ecg.py my_folder --rate 500 --labels labels.csv --out results.csv
Fewer leads: add --leads I II

labels.csv has a column "file" and one 0/1 column per label, such as NORM,MI,STTC,CD,HYP.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from leadlite.data.ptbxl import LEADS
from leadlite.newdata import accuracy, read_ecg, warnings_for
from leadlite.release import cutoffs_for

NAMES = {
    "NORM": "Normal",
    "MI": "Heart attack signs",
    "STTC": "ST/T change",
    "CD": "Conduction problem",
    "HYP": "Enlarged muscle",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("path", type=Path, help="a .csv or .hea file, or a folder of them")
    parser.add_argument("--rate", type=float, help="samples a second, for CSV files")
    parser.add_argument("--unit", default="mV", choices=["mV", "uV"], help="for CSV files")
    parser.add_argument("--leads", nargs="+", metavar="LEAD", help="use only these leads")
    parser.add_argument("--labels", type=Path, help="true labels, to measure accuracy")
    parser.add_argument("--out", type=Path, help="save every score to this CSV")
    parser.add_argument("--model", type=Path, default=Path("release/leadlite-5"))
    args = parser.parse_args()

    cfg = json.loads((args.model / "config.json").read_text())
    classes = cfg["classes"]
    keep = {n.upper() for n in args.leads or LEADS}
    if not keep <= set(LEADS):
        raise SystemExit(f"unknown leads: {', '.join(sorted(keep - set(LEADS)))}")
    files = [args.path]
    if args.path.is_dir():
        files = sorted(
            f for f in args.path.iterdir() if f.suffix in (".csv", ".hea") and f != args.labels
        )
        files = [f for f in files if f.name != "labels.csv"]
    session = ort.InferenceSession(
        str(args.model / "model.onnx"), providers=["CPUExecutionProvider"]
    )

    rows = []
    for file in files:
        try:
            x, present = read_ecg(file, args.rate, args.unit)
        except (ValueError, KeyError, OSError) as error:
            print(f"SKIPPED {file.name}: {error}")
            continue
        present *= [float(n in keep) for n in LEADS]
        if not present.any():
            print(f"SKIPPED {file.name}: none of the chosen leads are in it")
            continue
        p = session.run(None, {"ecg_mv": x[None], "lead_present": present[None]})[0][0]
        used = {n for n, on in zip(LEADS, present, strict=True) if on}
        cuts, tuned = cutoffs_for(cfg, used)
        cuts = np.array([np.inf if c is None else c for c in cuts])
        rows.append(
            {"file": file.name, "p": p, "yes": p >= cuts, "cuts": cuts, "tuned": tuned,
             "leads": len(used), "warnings": warnings_for(x, present)}
        )  # fmt: skip
    if not rows:
        raise SystemExit("no usable ECG")

    if len(rows) == 1:
        r = rows[0]
        print(f"\n{r['file']}: {r['leads']} lead{'s' if r['leads'] > 1 else ''}\n")
        for text in r["warnings"]:
            print(f"DO NOT TRUST THESE SCORES: {text}\n")
        print(f"{'Finding':<20}{'Score':>7}{'Cut-off':>9}   Answer")
        order = range(len(classes)) if len(classes) <= 5 else np.argsort(-r["p"])[:8]
        for c in order:
            cut = f"{r['cuts'][c]:.0%}" if np.isfinite(r["cuts"][c]) else "none"
            answer = "YES" if r["yes"][c] else "no"
            name = NAMES.get(classes[c], classes[c])
            print(f"{name:<20}{r['p'][c]:>7.0%}{cut:>9}   {answer}")
        if not r["tuned"]:
            print("\nThe cut-offs were not tuned for this set of leads.")
    else:
        print(f"\nScored {len(rows)} of {len(files)} files")
    flagged = [r for r in rows if r["warnings"]] if len(rows) > 1 else []
    for r in flagged[:20]:
        print(f"WARNING {r['file']}: {'; '.join(r['warnings'])}")
    if len(flagged) > 20:
        print(f"... and {len(flagged) - 20} more files with warnings")

    if args.out:
        pd.DataFrame(
            [{"file": r["file"],
              **{c: round(float(v), 4) for c, v in zip(classes, r["p"], strict=True)},
              "says_yes": " ".join(c for c, v in zip(classes, r["yes"], strict=True) if v),
              "warnings": "; ".join(r["warnings"])} for r in rows]
        ).to_csv(args.out, index=False)  # fmt: skip
        print(f"saved {args.out}")

    if args.labels:
        truth = pd.read_csv(args.labels).set_index("file")
        shared = [c for c in classes if c in truth.columns]
        rows = [r for r in rows if r["file"] in truth.index]
        if not shared or len(rows) < 2:
            raise SystemExit("labels.csv does not match the files or the model's labels")
        at = [classes.index(c) for c in shared]
        y = truth.loc[[r["file"] for r in rows], shared].to_numpy(dtype=float)
        result = accuracy(y, np.stack([r["p"][at] for r in rows]),
                          np.stack([r["yes"][at] for r in rows]))  # fmt: skip
        print(f"\nChecked against true labels: {len(rows)} ECGs\n")
        print(f"{'Finding':<20}{'AUC':>6}  {'95% range':<14}{'Found':>10}{'False alarms':>16}")
        for c, r in zip(shared, result, strict=True):
            have, lack = r["found"] + r["missed"], r["false_alarm"] + r["cleared"]
            ci = f"{r['ci95'][0]:.2f} to {r['ci95'][1]:.2f}" if r["ci95"] else "-"
            print(f"{NAMES.get(c, c):<20}{r['auc']:>6.2f}  {ci:<14}"
                  f"{r['found']:>4} of {have:<3}{r['false_alarm']:>8} of {lack:<4}"
                  + ("  few cases, rough" if min(have, lack) < 30 else ""))  # fmt: skip
        print(f"{'Average':<20}{np.nanmean([r['auc'] for r in result]):>6.2f}")


if __name__ == "__main__":
    main()
