from __future__ import annotations
from typing import Optional, Sequence
import torch

def boundary_indices_for_horizons(horizons: Sequence[int], predict_window: int) -> list[list[int]]:
    out: list[list[int]] = []
    for horizon in horizons:
        h = int(horizon)
        start = h - int(predict_window)
        stop = h
        if start < 0:
            raise ValueError(f"horizon={h} is too small for predict_window={predict_window}")
        out.append(list(range(start, stop)))
    return out

def _weighted_mean_over_nodes(x: torch.Tensor, node_weight: Optional[torch.Tensor]) -> torch.Tensor:
    """Mean over all dims, with optional node weights on the last dimension.

    x shape: [..., N]
    node_weight shape: [N]
    """

    if node_weight is None:
        return x.mean()

    N = x.size(-1)
    if node_weight.numel() != N:
        raise ValueError(f"node_weight must have N={N} elements, got {node_weight.numel()}")

    w = node_weight.to(device=x.device, dtype=x.dtype)
    view_shape = [1] * x.ndim
    view_shape[-1] = N
    w = w.view(*view_shape)

    # Average over all non-node dimensions, weighted average over nodes.
    # denominator = sum_w * number_of_non_node_elements
    denom = w.sum() * (x.numel() // N) + 1e-12
    return (x * w).sum() / denom
