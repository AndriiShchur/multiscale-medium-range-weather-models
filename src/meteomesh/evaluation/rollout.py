from __future__ import annotations

from typing import Dict, Optional, Literal

import torch

RolloutMode = Literal["member_trajectory", "segmentwise_mean_window"]

def update_autoregressive_window(x_roll: torch.Tensor, y_seq: torch.Tensor) -> torch.Tensor:
    """Update one deterministic autoregressive window.

    Args:
        x_roll: [B, Tin, C, N]
        y_seq:  [B, K,   C, N] where K is the newly predicted sequence length.

    Returns:
        Updated [B, Tin, C, N] window.
    """
    tin = int(x_roll.size(1))
    k = int(y_seq.size(1))
    if k >= tin:
        return y_seq[:, -tin:].detach()
    return torch.cat([x_roll[:, k:], y_seq], dim=1).detach()
