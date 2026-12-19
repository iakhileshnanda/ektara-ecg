"""Integrated gradients: how much each moment in each lead pushed a score up or down."""

import torch
from torch import nn


def integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    target: int,
    crop: int,
    stride: int,
    steps: int = 64,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """x: one normalised record (leads, samples). mask: (leads,), 1 where a lead is present; hidden
    leads must already be zero in x. None means all leads are present.

    The score is the one LeadLite reports: the mean probability over all windows. The starting
    point is a flat line, which is the average signal. Returns the contribution of every sample,
    and the score change they should add up to.
    """
    model.eval()

    def score(batch: torch.Tensor) -> torch.Tensor:
        windows = batch.unfold(2, crop, stride).transpose(1, 2)
        n, w = windows.shape[:2]
        args = () if mask is None else (mask.expand(n * w, -1),)
        return model(windows.flatten(0, 1), *args)[:, target].sigmoid().view(n, w).mean(1)

    path = (torch.arange(steps, device=x.device) + 0.5) / steps
    points = (path[:, None, None] * x[None]).requires_grad_(True)
    (grad,) = torch.autograd.grad(score(points).sum(), points)
    with torch.no_grad():
        change = score(x[None]) - score(torch.zeros_like(x)[None])
    return (grad.mean(0) * x).detach(), change.item()
