"""Lead sets, and random lead masks for training.

A mask is 1 for a present lead and 0 for a hidden one.
Hidden leads are set to zero after normalisation, which is the training mean of that lead.
"""

import torch

from leadlite.data.ptbxl import LEADS, N_LEADS

# The PhysioNet/CinC 2021 sets, plus lead I alone as a stand-in for a watch.
LEAD_SETS: dict[int, tuple[str, ...]] = {
    12: LEADS,
    6: ("I", "II", "III", "AVR", "AVL", "AVF"),
    4: ("I", "II", "III", "V2"),
    3: ("I", "II", "V2"),
    2: ("I", "II"),
    1: ("I",),
}


def lead_mask(names: tuple[str, ...], device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.tensor([float(lead in names) for lead in LEADS], device=device)


def named_masks(device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.stack([lead_mask(names, device) for names in LEAD_SETS.values()])


def random_masks(n: int, p: float, mode: str, device: torch.device | str = "cpu") -> torch.Tensor:
    """One mask per record, shape (n, 12). With probability 1 - p a record keeps all leads.

    "random": keep k leads, k uniform on 1..11, chosen at random.
    "mix": half the hidden records use that rule, half use one of the named sets.
    """
    if mode not in ("random", "mix"):
        raise ValueError(f"unknown lead mode {mode!r}")
    keep = torch.randint(1, N_LEADS, (n, 1), device=device)
    rank = torch.rand(n, N_LEADS, device=device).argsort(dim=1).argsort(dim=1)
    masks = (rank < keep).float()
    if mode == "mix":
        smaller = named_masks(device)[1:]
        named = smaller[torch.randint(0, len(smaller), (n,), device=device)]
        masks = torch.where(torch.rand(n, 1, device=device) < 0.5, named, masks)
    return torch.where(torch.rand(n, 1, device=device) < p, masks, torch.ones_like(masks))
