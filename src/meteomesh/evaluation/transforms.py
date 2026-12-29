from __future__ import annotations

import torch


def tp_log_to_physical(x: torch.Tensor, *, clamp_min: float = 0.0) -> torch.Tensor:
    """Convert denormalised log1p precipitation to raw precipitation-like units."""
    y = torch.expm1(x.float())
    if clamp_min is not None:
        y = torch.clamp(y, min=float(clamp_min))
    return y


def maybe_physical_precip(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    return tp_log_to_physical(x) if enabled else x
