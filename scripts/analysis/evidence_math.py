"""Small, dependency-light numerical helpers for the evidence experiment."""

from __future__ import annotations
import numpy as np


def coefficient_policies(table_stats, caps, original_global_stats=None):
    """Stats[...,4] = residual^2, residual*delta, delta^2, N.

    caps has [anchor, window-position, channel, evaluation-region] shape.
    A matched global scalar is clipped to each cell's cap. Its piecewise
    quadratic validation objective is minimised exactly over cap breakpoints
    and each interval's stationary point. Granular alpha uses the same caps.
    No test losses enter either fit.
    """
    stats = np.asarray(table_stats, dtype=np.float64)
    caps = np.broadcast_to(np.asarray(caps, dtype=np.float64), stats.shape[:-1])
    if np.any((caps < 0) | (caps > 1)):
        raise ValueError("Caps must lie in [0,1]")
    global_stats = (
        stats.sum(axis=tuple(range(stats.ndim - 1)))
        if original_global_stats is None
        else np.asarray(original_global_stats)
    )
    alpha = np.clip(global_stats[1] / global_stats[2], 0, 1) if global_stats[2] > 1e-12 else 0.0
    raw_opt = np.divide(
        stats[..., 1], stats[..., 2], out=np.full(caps.shape, alpha), where=stats[..., 2] > 1e-12
    )
    breaks = np.unique(np.r_[0.0, caps.ravel(), 1.0])
    candidates = list(breaks)
    for lower, upper in zip(breaks[:-1], breaks[1:]):
        free = caps > (lower + upper) / 2
        denominator = np.sum(stats[..., 2][free])
        if denominator > 1e-12:
            candidates.append(float(np.clip(np.sum(stats[..., 1][free]) / denominator, lower, upper)))

    def objective(a):
        coefficient = np.minimum(a, caps)
        return np.sum(-2 * stats[..., 1] * coefficient + stats[..., 2] * coefficient**2)

    matched_alpha = min(sorted(set(candidates)), key=lambda a: (objective(a), a))
    # A denominator-zero cell carries no signal; use the capped global fit.
    matched = np.where(stats[..., 2] > 1e-12, np.clip(raw_opt, 0, caps), np.minimum(matched_alpha, caps))
    return dict(
        original_global=float(alpha),
        original_granular=np.clip(raw_opt, 0, 1),
        matched_global_alpha=float(matched_alpha),
        matched_global=np.minimum(matched_alpha, caps),
        matched_granular=matched,
    )


def moving_block_indices(times, block_steps, replicates, seed, step_seconds=21600, strata=None):
    """Paired moving blocks on verified regular time grids; never cross gaps.

    Each continuous segment is resampled to its own original length. A segment
    shorter than a requested block is rejected instead of inventing adjacency.
    All methods in a comparison use the identical returned resample indices.
    """
    times = np.asarray(times, dtype=np.int64)
    if times.ndim != 1 or not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Initialisation times must be non-empty, unique and sorted")
    breaks = np.diff(times) != step_seconds
    if strata is not None:
        strata = np.asarray(strata)
        if strata.shape != times.shape:
            raise ValueError("Strata must match forecast origins")
        breaks |= strata[1:] != strata[:-1]
    boundaries = np.r_[0, np.flatnonzero(breaks) + 1, len(times)]
    rng = np.random.default_rng(seed)
    result = np.empty((replicates, len(times)), dtype=np.int64)
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        length = last - first
        if length < block_steps:
            raise ValueError(f"Continuous segment has {length} origins, shorter than block {block_steps}")
        starts = rng.integers(
            first, last - block_steps + 1, size=(replicates, int(np.ceil(length / block_steps)))
        )
        result[:, first:last] = (starts[..., None] + np.arange(block_steps)).reshape(replicates, -1)[
            :, :length
        ]
    return result


def pooled_error(absolute, squared, counts):
    count = np.sum(counts, axis=-1)
    if np.any(count <= 0):
        raise ValueError("Verification counts must be positive")
    return np.sum(absolute, axis=-1) / count, np.sqrt(np.sum(squared, axis=-1) / count)
