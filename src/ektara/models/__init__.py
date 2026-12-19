"""Model registry. Configs without a "model" key are the week 2 baseline."""

from torch import nn

from ektara.models.ektara import Ektara
from ektara.models.resnet1d import ResNet1d


def build_model(cfg: dict, n_classes: int) -> nn.Module:
    name = cfg.get("model", "resnet1d")
    if name == "resnet1d":
        return ResNet1d(n_classes, width=cfg["width"], dropout=cfg["dropout"])
    if name in ("ektara", "leadlite"):  # leadlite: its name in runs made before the rename
        return Ektara(
            n_classes,
            widths=tuple(cfg["widths"]),
            stem_stride=cfg["stem_stride"],
            kernel=cfg["kernel"],
            dropout=cfg["dropout"],
            mask_input=cfg.get("mask_input", False),
        )
    raise ValueError(f"unknown model {name!r}")
