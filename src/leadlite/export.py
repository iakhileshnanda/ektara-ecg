"""Export a run to ONNX + safetensors, and check the ONNX file gives the same scores.

Inputs: "ecg_mv", raw millivolts, shape (batch, 12, 1000). Models trained with a lead mask also
take "lead_present", shape (batch, 12). The output is one probability per label, calibrated if the
run has a calibration.json.

Usage: python -m leadlite.export runs/<run> [--release release/<name>]
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from safetensors.torch import save_file

from leadlite.calibrate import apply_temperature
from leadlite.data.leads import LEAD_SETS, lead_mask
from leadlite.data.ptbxl import LEADS, VAL_FOLD, load_norm_stats, load_split
from leadlite.models import build_model
from leadlite.release import FullRecord
from leadlite.train import predict

ARCHITECTURE = ("model", "width", "widths", "stem_stride", "kernel", "dropout", "mask_input")


def export(run: Path) -> dict:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    if cfg["eval_pool"] != "mean":
        raise ValueError("export supports mean pooling only")
    raw, processed = Path(cfg["raw"]), Path(cfg["processed"])
    split, classes = load_split(processed, raw, (VAL_FOLD,), cfg["label_set"])
    model = build_model(cfg, len(classes))
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True, map_location="cpu"))
    mean, std = load_norm_stats(processed)
    temperature, thresholds = 1.0, None
    if (run / "calibration.json").exists():
        saved = json.loads((run / "calibration.json").read_text())
        if len(set(saved["temperature"].values())) != 1:
            raise ValueError("export needs one temperature shared by all lead sets")
        temperature = saved["temperature"]["12"]
        # A label with no positives in fold 9 has no cut-off.
        thresholds = {
            k: [None if np.isnan(t) else t for t in row] for k, row in saved["thresholds"].items()
        }
    full = FullRecord(model, mean, std, cfg["crop"], cfg["eval_stride"], temperature).eval()
    masked = cfg.get("mask_input", False)

    save_file(model.state_dict(), run / "model.safetensors")
    path = run / "model.onnx"
    names = ["ecg_mv", "lead_present"][: 1 + masked]
    sample = (torch.from_numpy(split.x[:2]), torch.ones(2, len(LEADS)))[: 1 + masked]
    torch.onnx.export(
        full,
        sample,
        str(path),
        input_names=names,
        output_names=["probabilities"],
        dynamic_axes={n: {0: "batch"} for n in [*names, "probabilities"]},
        opset_version=17,
        dynamo=False,
    )

    # Compare with the code every reported score came from, at full precision.
    x = split.x[:256]
    norm = torch.from_numpy((x - mean[:, None]) / std[:, None])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    gap = 0.0
    for lead_names in LEAD_SETS.values() if masked else [LEADS]:
        mask = lead_mask(lead_names)
        expected = predict(
            model, norm, cfg["crop"], cfg["eval_stride"], "mean", 128,
            mask if masked else None, precise=True,
        )  # fmt: skip
        feed = {"ecg_mv": x}
        if masked:
            feed["lead_present"] = mask.numpy()[None].repeat(len(x), 0)
        actual = session.run(None, feed)[0]
        gap = max(gap, float(np.abs(apply_temperature(expected, temperature) - actual).max()))
    if gap > 1e-4:
        raise RuntimeError(f"ONNX differs from the evaluation code by {gap}")
    return {
        "run": run.name,
        "label_set": cfg["label_set"],
        "classes": classes,
        "leads": list(LEADS),
        "sampling_rate": 100,
        "unit": "mV",
        "architecture": {k: cfg[k] for k in ARCHITECTURE if k in cfg},
        "crop": cfg["crop"],
        "stride": cfg["eval_stride"],
        "mean": mean.tolist(),
        "std": std.tolist(),
        "temperature": temperature,
        "thresholds": thresholds,
        "parameters": sum(p.numel() for p in model.parameters()),
        "onnx_mb": round(path.stat().st_size / 1e6, 3),
        "max_gap_vs_evaluation": gap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--release", type=Path, help="also copy the files to this folder")
    args = parser.parse_args()
    if args.release and len(args.runs) != 1:
        raise SystemExit("--release takes exactly one run")
    for run in args.runs:
        result = export(run)
        (run / "export.json").write_text(json.dumps(result, indent=2))
        print({k: result[k] for k in ("run", "parameters", "onnx_mb",
                                      "max_gap_vs_evaluation", "temperature")})  # fmt: skip
        if args.release:
            args.release.mkdir(parents=True, exist_ok=True)
            for name in ("model.onnx", "model.safetensors"):
                shutil.copyfile(run / name, args.release / name)
            (args.release / "config.json").write_text(json.dumps(result, indent=2))
            print(f"released to {args.release}")


if __name__ == "__main__":
    main()
