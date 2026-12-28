from __future__ import annotations


import torch


def apply_lapse(prob: torch.Tensor, lapse: float) -> torch.Tensor:
    return prob * (1 - lapse) + 0.5 * lapse if lapse > 0 else prob
