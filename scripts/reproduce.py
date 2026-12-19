"""One command from the PTB-XL zip to an exported, calibrated LeadLite.

Put ptb-xl-1.0.3.zip in data/raw/ first. Finished data steps are skipped.
Three full trainings take about 15 to 30 minutes on an RTX 4060.

Usage: python scripts/reproduce.py [--max-epochs 1 for a quick check]
"""

import argparse
import subprocess
import sys
from pathlib import Path


def call(*args: str) -> None:
    print("+ python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--tag", default="_reproduce")
    args = parser.parse_args()
    if not Path("data/raw/ptbxl/.verified").exists():
        call("scripts/extract.py")
    if not Path("data/processed/norm_stats.npz").exists():
        call("scripts/prepare.py")
    pattern = f"2*_leadlite_robust_superclass_s*{args.tag}"
    before = set(Path("runs").glob(pattern))
    short = ["--max-epochs", str(args.max_epochs)] if args.max_epochs else []
    for seed in ("0", "1", "2"):
        call("-m", "leadlite.train", "--config", "configs/leadlite_robust.yaml",
             "--seed", seed, "--tag", args.tag, *short)  # fmt: skip
    runs = sorted(set(Path("runs").glob(pattern)) - before, key=lambda r: r.name.split("_s")[-1])
    call("scripts/calibration.py", *map(str, runs))
    call("-m", "leadlite.export", str(runs[0]))
    print(f"exported {runs[0] / 'model.onnx'}")


if __name__ == "__main__":
    main()
