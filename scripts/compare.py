"""Paired comparison of two groups of exported runs on fold 9.

Both groups are scored on the same resampled patients, so the interval is for the difference.
It uses the exported ONNX files, the same ones that would be shipped.

Usage: python scripts/compare.py --a runs/<run> ... --b runs/<run> ...
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from leadlite.data.ptbxl import VAL_FOLD, load_metadata, load_split
from leadlite.metrics import class_aucs, macro_ap


def scores(run: Path, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(run / "model.onnx"), providers=["CPUExecutionProvider"])
    parts = np.array_split(x, max(1, len(x) // 64))
    return np.concatenate([session.run(None, {"ecg_mv": part})[0] for part in parts])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, nargs="+", required=True)
    parser.add_argument("--b", type=Path, nargs="+", required=True)
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()

    configs = [yaml.safe_load((r / "config.yaml").read_text()) for r in args.a + args.b]
    label_sets = {c["label_set"] for c in configs}
    if len(label_sets) != 1:
        raise SystemExit(f"runs use different label sets: {label_sets}")
    label_set = label_sets.pop()
    raw = Path(configs[0]["raw"])
    split, _ = load_split(Path(configs[0]["processed"]), raw, (VAL_FOLD,), label_set)
    patients = load_metadata(raw).loc[split.ecg_id, "patient_id"].to_numpy()
    probs = {"a": [scores(r, split.x) for r in args.a], "b": [scores(r, split.x) for r in args.b]}

    def group_auc(group: str, idx: np.ndarray) -> float:
        return float(np.mean([np.nanmean(class_aucs(split.y[idx], p[idx])) for p in probs[group]]))

    everyone = np.arange(len(split.y))
    rng = np.random.default_rng(0)
    order = np.argsort(patients, kind="stable")
    members = np.split(order, np.flatnonzero(np.diff(patients[order])) + 1)
    diffs = []
    for _ in range(args.n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        diffs.append(group_auc("a", idx) - group_auc("b", idx))
    result = {
        "label_set": label_set,
        "fold": VAL_FOLD,
        "a": [r.name for r in args.a],
        "b": [r.name for r in args.b],
        "auc_a": group_auc("a", everyone),
        "auc_b": group_auc("b", everyone),
        "ap_a": float(np.mean([macro_ap(split.y, p)[0] for p in probs["a"]])),
        "ap_b": float(np.mean([macro_ap(split.y, p)[0] for p in probs["b"]])),
        "diff": group_auc("a", everyone) - group_auc("b", everyone),
        "diff_ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
    }
    print({k: v for k, v in result.items() if k not in ("a", "b")})
    out = Path("runs") / f"compare_{label_set}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
