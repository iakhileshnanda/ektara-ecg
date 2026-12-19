"""Baseline 1D ResNet, in the style of the PTB-XL benchmark's resnet1d_wang."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, kernels: tuple[int, int] = (5, 3)):
        super().__init__()
        k1, k2 = kernels
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, k1, stride=stride, padding=k1 // 2, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv1d(c_out, c_out, k2, padding=k2 // 2, bias=False),
            nn.BatchNorm1d(c_out),
        )
        if stride == 1 and c_in == c_out:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class ResNet1d(nn.Module):
    """Input (batch, leads, samples), output logits (batch, n_classes)."""

    def __init__(
        self, n_classes: int, in_channels: int = 12, width: int = 128, dropout: float = 0.5
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, width, 7, padding=3, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(width, width, stride=1),
            ResidualBlock(width, width, stride=2),
            ResidualBlock(width, width, stride=2),
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * width), nn.Dropout(dropout), nn.Linear(2 * width, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1))
