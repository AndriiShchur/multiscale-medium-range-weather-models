from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class RegularGrid:
    lat: np.ndarray          # [H]
    lon: np.ndarray          # [W]
    lat2d: np.ndarray        # [H,W]
    lon2d: np.ndarray        # [H,W]
    area: tuple[float, float, float, float]
    resolution_deg: float


def make_regular_grid_from_cds_area(area: Sequence[float], resolution_deg: float) -> RegularGrid:
    """Create a regular lat/lon grid from CDS-style area [N, W, S, E]."""
    north, west, south, east = [float(x) for x in area]
    step = float(resolution_deg)
    if north < south:
        raise ValueError(f"Expected north >= south in CDS area, got {area}")
    if east < west:
        raise ValueError(f"Expected east >= west in CDS area, got {area}")
    # Latitude descending follows common CDS/ERA5 order. Visualisation uses pcolormesh with real coords.
    lat = np.round(np.arange(north, south - 0.5 * step, -step), 10).astype(np.float32)
    lon = np.round(np.arange(west, east + 0.5 * step, step), 10).astype(np.float32)
    lon2d, lat2d = np.meshgrid(lon, lat)
    return RegularGrid(lat=lat, lon=lon, lat2d=lat2d.astype(np.float32), lon2d=lon2d.astype(np.float32), area=(north, west, south, east), resolution_deg=step)


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0088
    p1 = np.deg2rad(lat1)
    p2 = np.deg2rad(lat2)
    dp = p2 - p1
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return (2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))).astype(np.float32)


def build_knn_idw_mapping(
    node_lat: np.ndarray,
    node_lon: np.ndarray,
    grid: RegularGrid,
    *,
    k: int = 16,
    chunk: int = 8192,
    node_mask: Optional[np.ndarray] = None,
    power: float = 2.0,
    eps_km: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Build KNN-IDW mapping from graph nodes to regular grid points.

    Args:
        node_lat/node_lon: graph node coordinates [N].
        grid: target regular grid.
        k: number of nearest graph nodes per grid point.
        node_mask: optional mask selecting source nodes, e.g. Sub-ROI graph nodes only.

    Returns:
        dict with idx [G,k], weight [G,k], flat grid coordinates and shape.
    """
    node_lat = np.asarray(node_lat, dtype=np.float32).reshape(-1)
    node_lon = np.asarray(node_lon, dtype=np.float32).reshape(-1)
    if node_mask is not None:
        src_idx = np.flatnonzero(np.asarray(node_mask, dtype=bool).reshape(-1))
    else:
        src_idx = np.arange(node_lat.shape[0], dtype=np.int64)
    if src_idx.size == 0:
        raise ValueError("No source graph nodes selected for KNN-IDW mapping.")

    k_eff = min(int(k), int(src_idx.size))
    src_lat = node_lat[src_idx]
    src_lon = node_lon[src_idx]
    tgt_lat = grid.lat2d.reshape(-1).astype(np.float32)
    tgt_lon = grid.lon2d.reshape(-1).astype(np.float32)
    G = tgt_lat.shape[0]
    out_idx = np.empty((G, k_eff), dtype=np.int64)
    out_w = np.empty((G, k_eff), dtype=np.float32)

    for start in range(0, G, int(chunk)):
        end = min(start + int(chunk), G)
        # [M,Nsrc]
        dist = haversine_km(tgt_lat[start:end, None], tgt_lon[start:end, None], src_lat[None, :], src_lon[None, :])
        part = np.argpartition(dist, kth=k_eff - 1, axis=1)[:, :k_eff]
        d_part = np.take_along_axis(dist, part, axis=1)
        order = np.argsort(d_part, axis=1)
        part = np.take_along_axis(part, order, axis=1)
        d_part = np.take_along_axis(d_part, order, axis=1)
        w = 1.0 / np.maximum(d_part, eps_km) ** float(power)
        exact = d_part[:, 0] <= eps_km
        if np.any(exact):
            w[exact, :] = 0.0
            w[exact, 0] = 1.0
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        out_idx[start:end] = src_idx[part]
        out_w[start:end] = w.astype(np.float32)

    return {
        "idx": out_idx,
        "weight": out_w,
        "grid_lat": grid.lat,
        "grid_lon": grid.lon,
        "grid_lat2d": grid.lat2d,
        "grid_lon2d": grid.lon2d,
        "grid_shape": np.asarray(grid.lat2d.shape, dtype=np.int64),
        "area": np.asarray(grid.area, dtype=np.float32),
        "resolution_deg": np.asarray(grid.resolution_deg, dtype=np.float32),
    }


def save_knn_idw_mapping(mapping: dict[str, np.ndarray], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **mapping)
    return path


def load_or_build_knn_idw_mapping(
    cache_npz: str | Path,
    node_lat: np.ndarray,
    node_lon: np.ndarray,
    grid: RegularGrid,
    *,
    k: int = 16,
    chunk: int = 8192,
    node_mask: Optional[np.ndarray] = None,
    overwrite: bool = False,
) -> dict[str, np.ndarray]:
    path = Path(cache_npz)
    if path.exists() and not overwrite:
        d = np.load(path, allow_pickle=True)
        return {key: d[key] for key in d.files}
    mapping = build_knn_idw_mapping(node_lat, node_lon, grid, k=k, chunk=chunk, node_mask=node_mask)
    save_knn_idw_mapping(mapping, path)
    return mapping


def apply_idw_torch(values: torch.Tensor, idx: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Apply graph->grid IDW interpolation.

    values: [..., N]
    idx:    [G, K]
    weight: [G, K]
    returns [..., G]
    """
    if values.ndim < 1:
        raise ValueError("values must have at least one dimension ending in N")
    idx = idx.to(device=values.device, dtype=torch.long)
    weight = weight.to(device=values.device, dtype=values.dtype)
    flat = values.reshape(-1, values.shape[-1])
    gathered = flat[:, idx]  # [M,G,K]
    out = (gathered * weight.unsqueeze(0)).sum(dim=-1)
    return out.reshape(*values.shape[:-1], idx.shape[0])


def reshape_flat_grid(values_flat: torch.Tensor | np.ndarray, grid_shape: Sequence[int]):
    h, w = int(grid_shape[0]), int(grid_shape[1])
    return values_flat.reshape(*values_flat.shape[:-1], h, w)
