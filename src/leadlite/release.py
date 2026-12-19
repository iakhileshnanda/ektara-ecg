"""The shipped model: raw millivolts and a list of present leads in, calibrated scores out.

A release folder holds config.json, model.safetensors and model.onnx. See export.py.
"""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import N_LEADS, N_SAMPLES
from leadlite.models import build_model

EPS = 1e-6


class FullRecord(nn.Module):
    """Ten seconds at 100 Hz, shape (batch, 12, 1000), in; probabilities out.

    present: (batch, 12), 1 for a real lead and 0 for a missing one. Whatever is stored in a
    missing lead is ignored, even NaN. Normalising, windowing and calibration happen in here.
    """

    def __init__(
        self,
        model: nn.Module,
        mean: np.ndarray,
        std: np.ndarray,
        crop: int,
        stride: int,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.model = model
        self.crop = crop
        self.stride = stride
        self.temperature = temperature
        self.starts = list(range(0, N_SAMPLES - crop + 1, stride))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32)[None, :, None])
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32)[None, :, None])

    def normalise(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        return torch.where(present[:, :, None] > 0, (x - self.mean) / self.std, 0.0)

    def forward(self, x: torch.Tensor, present: torch.Tensor | None = None) -> torch.Tensor:
        if present is None:
            x, args = (x - self.mean) / self.std, ()
        else:
            x = self.normalise(x, present)
            args = (present[:, None].expand(-1, len(self.starts), -1).reshape(-1, N_LEADS),)
        windows = torch.stack([x[:, :, s : s + self.crop] for s in self.starts], dim=1)
        logits = self.model(windows.reshape(-1, N_LEADS, self.crop), *args)
        p = logits.sigmoid().reshape(-1, len(self.starts), logits.shape[-1]).mean(dim=1)
        if self.temperature != 1.0:
            p = p.clamp(EPS, 1 - EPS)
            p = ((p / (1 - p)).log() / self.temperature).sigmoid()
        return p


def load_release(folder: Path) -> tuple[FullRecord, dict]:
    cfg = json.loads((Path(folder) / "config.json").read_text())
    model = build_model(cfg["architecture"], len(cfg["classes"]))
    model.load_state_dict(load_file(Path(folder) / "model.safetensors"))
    full = FullRecord(
        model, cfg["mean"], cfg["std"], cfg["crop"], cfg["stride"], cfg["temperature"]
    )
    return full.eval(), cfg


def cutoffs_for(cfg: dict, present: set[str]) -> tuple[list[float], bool]:
    """Yes/no cut-offs, and whether they were tuned for exactly these leads.

    Only the six named sets have their own. Any other set borrows from the largest named set it
    contains, or from lead I alone.
    """
    for size, names in LEAD_SETS.items():  # largest first
        if set(names) <= present:
            return cfg["thresholds"][str(size)], set(names) == present
    return cfg["thresholds"]["1"], False
