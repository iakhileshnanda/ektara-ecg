"""LeadLite: a compact 1D ResNet with depthwise filters and squeeze-and-excitation."""

import torch
from torch import nn


class SqueezeExcite(nn.Module):
    """Lets the block turn whole channels up or down, based on the full window."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.gate = nn.Sequential(
            nn.Conv1d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x.mean(dim=-1, keepdim=True))


class LiteBlock(nn.Module):
    """Long per-channel filter (time), then 1x1 mixing (channels), with a shortcut."""

    def __init__(self, c_in: int, c_out: int, stride: int, kernel: int, expand: int = 2):
        super().__init__()
        hidden = expand * c_in
        self.body = nn.Sequential(
            nn.Conv1d(
                c_in, c_in, kernel, stride=stride, padding=kernel // 2, groups=c_in, bias=False
            ),
            nn.BatchNorm1d(c_in),
            nn.Conv1d(c_in, hidden, 1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            SqueezeExcite(hidden),
            nn.Conv1d(hidden, c_out, 1, bias=False),
            nn.BatchNorm1d(c_out),
        )
        if stride == 1 and c_in == c_out:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.skip(x))


class LeadLite(nn.Module):
    """Input (batch, leads, samples), output logits (batch, n_classes)."""

    def __init__(
        self,
        n_classes: int,
        in_channels: int = 12,
        widths: tuple[int, ...] = (48, 80, 112),
        stem_stride: int = 1,
        kernel: int = 9,
        blocks_per_stage: int = 2,
        dropout: float = 0.5,
        mask_input: bool = False,
    ):
        super().__init__()
        self.mask_input = mask_input
        if mask_input:
            in_channels *= 2  # one extra 0/1 channel per lead
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, widths[0], 7, stride=stem_stride, padding=3, bias=False),
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
        )
        blocks, c_in = [], widths[0]
        for stage, width in enumerate(widths):
            for i in range(blocks_per_stage):
                stride = 2 if stage > 0 and i == 0 else 1
                blocks.append(LiteBlock(c_in, width, stride, kernel))
                c_in = width
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.BatchNorm1d(2 * c_in), nn.Dropout(dropout), nn.Linear(2 * c_in, n_classes)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """mask: (batch, leads), 1 where a lead is present. None means all are present."""
        if self.mask_input:
            flags = torch.ones_like(x) if mask is None else mask[:, :, None].expand_as(x)
            x = torch.cat([x, flags], dim=1)
        h = self.blocks(self.stem(x))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1))
