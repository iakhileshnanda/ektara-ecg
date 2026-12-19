"""Optional training noise, on normalised signals (1.0 is one standard deviation of a lead).

Each strength is a maximum: every record draws its own strength between 0 and that value.
"""

import math

import torch

SAMPLE_RATE = 100


def augment(
    x: torch.Tensor, scale: float = 0.0, wander: float = 0.0, noise: float = 0.0
) -> torch.Tensor:
    """x: (batch, leads, samples).

    scale: 0.2 multiplies a whole record by 0.8 to 1.2.
    wander: slow baseline drift, 0.05 to 0.5 Hz, with its own size and phase in each lead.
    noise: white noise.
    """
    n, leads, length = x.shape
    if scale:
        x = x * (1 + scale * (2 * torch.rand(n, 1, 1, device=x.device) - 1))
    if wander:
        x = x + wander * torch.rand(n, leads, 1, device=x.device) * drift(n, leads, length, x)
    if noise:
        x = x + noise * torch.rand(n, 1, 1, device=x.device) * torch.randn_like(x)
    return x


def drift(n: int, leads: int, length: int, like: torch.Tensor) -> torch.Tensor:
    """Unit-size slow sine waves, one frequency per record and one phase per lead."""
    t = torch.arange(length, device=like.device) / SAMPLE_RATE
    freq = 0.05 + 0.45 * torch.rand(n, 1, 1, device=like.device)
    phase = 2 * math.pi * torch.rand(n, leads, 1, device=like.device)
    return torch.sin(2 * math.pi * freq * t + phase)
