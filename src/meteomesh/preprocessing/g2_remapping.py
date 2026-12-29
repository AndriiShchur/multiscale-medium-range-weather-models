"""Precomputed regular-grid to G1-mesh remapping and source-blending operators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


EARTH_RADIUS_KM = 6371.0


def cds_regular_axes(area: Sequence[float], resolution_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical ascending latitude/longitude axes for an ERA5 request.

    CDS commonly writes latitude north-to-south, but the preprocessing pipeline
    sorts every xarray source to ascending latitude before remapping. Keeping the
    operator in that same canonical orientation also matches the static grids.
    """

    north, west, south, east = (float(v) for v in area)
    step = float(resolution_deg)
    if not (north >= south and east >= west and step > 0.0):
        raise ValueError(f"Invalid CDS area/resolution: area={area}, resolution={resolution_deg}")
    lat = np.round(np.arange(south, north + 0.5 * step, step), 10).astype(np.float32)
    # Global ERA5 grids store 360 unique longitudes, e.g. -180..179 for 1°,
    # rather than a duplicated physical meridian at both -180 and +180.
    if np.isclose(east - west, 360.0):
        lon = np.round(np.arange(west, east, step), 10).astype(np.float32)
    else:
        lon = np.round(np.arange(west, east + 0.5 * step, step), 10).astype(np.float32)
    if lat.size < 2 or lon.size < 2:
        raise ValueError(f"Grid must have at least two points per axis: area={area}, resolution={resolution_deg}")
    return lat, lon


def _lon_in_area(lon: np.ndarray, west: float, east: float) -> np.ndarray:
    if west <= east:
        return (lon >= west) & (lon <= east)
    return (lon >= west) | (lon <= east)


def in_cds_area(lon: np.ndarray, lat: np.ndarray, area: Sequence[float]) -> np.ndarray:
    """Return the point mask within a CDS-style rectangle."""

    north, west, south, east = (float(v) for v in area)
    return _lon_in_area(np.asarray(lon), west, east) & (np.asarray(lat) >= south) & (np.asarray(lat) <= north)


def smoothstep5(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x**3 * (x * (x * 6.0 - 15.0) + 10.0)


def distance_to_cds_boundary_inside_km(lon: np.ndarray, lat: np.ndarray, area: Sequence[float]) -> np.ndarray:
    """Approximate geodesic distance to the nearest boundary for points in a rectangle.

    It is used solely to define a blending buffer that is small compared with
    the source footprint; the meteorological values themselves are interpolated
    bilinearly on their native latitude/longitude grids.
    """

    north, west, south, east = (float(v) for v in area)
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    inside = in_cds_area(lon, lat, area)
    out = np.zeros(lon.shape, dtype=np.float64)
    if west > east:
        raise NotImplementedError("Dateline-crossing regional blending areas are not configured for G2.")

    lat_distance = np.minimum(lat - south, north - lat) * np.pi / 180.0 * EARTH_RADIUS_KM
    lon_distance = (
        np.minimum(lon - west, east - lon)
        * np.pi
        / 180.0
        * EARTH_RADIUS_KM
        * np.cos(np.radians(lat))
    )
    out[inside] = np.maximum(0.0, np.minimum(lat_distance[inside], lon_distance[inside]))
    return out.astype(np.float32)


def build_bilinear_operator(
    node_lon: np.ndarray,
    node_lat: np.ndarray,
    *,
    area: Sequence[float],
    resolution_deg: float,
) -> dict[str, np.ndarray]:
    """Build a compact bilinear operator from one regular source grid to mesh nodes."""

    node_lon = np.asarray(node_lon, dtype=np.float64).reshape(-1)
    node_lat = np.asarray(node_lat, dtype=np.float64).reshape(-1)
    lat_axis, lon_axis = cds_regular_axes(area, resolution_deg)
    active_node_idx = np.flatnonzero(in_cds_area(node_lon, node_lat, area)).astype(np.int32)
    if active_node_idx.size == 0:
        raise ValueError(f"No G1 nodes lie inside source area={list(area)}")

    lon = node_lon[active_node_idx]
    lat = node_lat[active_node_idx]
    # axes are latitude and longitude ascending
    i0 = np.clip(np.searchsorted(lat_axis, lat, side="right") - 1, 0, len(lat_axis) - 2)
    is_global_longitude = np.isclose(float(area[3]) - float(area[1]), 360.0)
    if is_global_longitude:
        # ERA5 stores only one copy of the -180/+180 meridian. Interpolate
        # periodically between the final stored longitude and the first one
        # instead of extrapolating nodes in the final longitudinal cell.
        lon_start = float(lon_axis[0])
        lon_wrapped = np.mod(lon - lon_start, 360.0) + lon_start
        lon_position = (lon_wrapped - lon_start) / float(resolution_deg)
        j0_unwrapped = np.floor(lon_position).astype(np.int64)
        j0 = j0_unwrapped % len(lon_axis)
        j1 = (j0 + 1) % len(lon_axis)
        tx = lon_position - j0_unwrapped
    else:
        j0 = np.clip(np.searchsorted(lon_axis, lon, side="right") - 1, 0, len(lon_axis) - 2)
        j1 = j0 + 1
        tx = (lon - lon_axis[j0]) / (lon_axis[j1] - lon_axis[j0] + 1e-12)

    i1 = i0 + 1
    ty = (lat - lat_axis[i0]) / (lat_axis[i1] - lat_axis[i0] + 1e-12)

    width = len(lon_axis)
    flat_idx = np.column_stack((
        i0 * width + j0,
        i0 * width + j1,
        i1 * width + j0,
        i1 * width + j1,
    )).astype(np.int32)
    weight = np.column_stack((
        (1.0 - ty) * (1.0 - tx),
        (1.0 - ty) * tx,
        ty * (1.0 - tx),
        ty * tx,
    )).astype(np.float32)

    return {
        "node_idx": active_node_idx,
        "flat_idx": flat_idx,
        "weight": weight,
        "lat_axis": lat_axis,
        "lon_axis": lon_axis,
        "grid_shape": np.asarray([len(lat_axis), len(lon_axis)], dtype=np.int32),
        "area": np.asarray(area, dtype=np.float32),
        "resolution_deg": np.float32(resolution_deg),
    }


def build_hierarchical_blend_weights(
    node_lon: np.ndarray,
    node_lat: np.ndarray,
    sources: Sequence[Mapping[str, Any]],
    *,
    transition_km: Mapping[str, float],
) -> np.ndarray:
    """Build weights for the ordered hierarchy global -> 0.25 degree -> 0.1 degree."""

    names = [str(source["name"]) for source in sources]
    if names != ["global_1deg", "coverage_025deg", "subroi_01deg"]:
        raise ValueError(f"Expected G2 source hierarchy, got {names}")
    if float(transition_km["coverage_025deg"]) <= 0 or float(transition_km["subroi_01deg"]) <= 0:
        raise ValueError("All G2 blending transition widths must be positive.")

    def activation(source: Mapping[str, Any]) -> np.ndarray:
        name = str(source["name"])
        distance = distance_to_cds_boundary_inside_km(node_lon, node_lat, source["area"])
        return smoothstep5(distance / float(transition_km[name])).astype(np.float32)

    a025 = activation(sources[1])
    a01 = activation(sources[2])
    weight = np.column_stack(((1.0 - a01) * (1.0 - a025), (1.0 - a01) * a025, a01)).astype(np.float32)
    if not np.allclose(weight.sum(axis=1), 1.0, atol=2e-6):
        raise RuntimeError("G2 blend weights do not sum to one.")
    return weight


def build_g2_remapping_operators(
    node_lon: np.ndarray,
    node_lat: np.ndarray,
    sources: Sequence[Mapping[str, Any]],
    *,
    transition_km: Mapping[str, float],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Build all source interpolation operators and their hierarchical blend weights."""

    node_lon = np.asarray(node_lon, dtype=np.float32).reshape(-1)
    node_lat = np.asarray(node_lat, dtype=np.float32).reshape(-1)
    names = [str(source["name"]) for source in sources]
    blend_weight = build_hierarchical_blend_weights(node_lon, node_lat, sources, transition_km=transition_km)

    arrays: dict[str, np.ndarray] = {
        "schema_version": np.bytes_("g2_remapping_operators_v2"),
        "N_mesh": np.int32(len(node_lon)),
        "coord_lon": node_lon,
        "coord_lat": node_lat,
        "source_names": np.asarray(names, dtype=object),
        "blend_weight": blend_weight,
    }
    source_meta: list[dict[str, Any]] = []
    for source in sources:
        name = str(source["name"])
        operator = build_bilinear_operator(
            node_lon,
            node_lat,
            area=source["area"],
            resolution_deg=float(source["resolution_deg"]),
        )
        for key, value in operator.items():
            arrays[f"source_{name}_{key}"] = value
        source_meta.append({
            "name": name,
            "label": str(source.get("label", name)),
            "area": [float(v) for v in source["area"]],
            "resolution_deg": float(source["resolution_deg"]),
            "active_nodes": int(len(operator["node_idx"])),
        })

    meta = {
        "description": "Bilinear regular-grid to G1-node operators with smooth hierarchical source blending.",
        "source_hierarchy": names,
        "blend_profile": "smoothstep5 inside each valid regional source coverage",
        "transition_km": {str(k): float(v) for k, v in transition_km.items()},
        "sources": source_meta,
    }
    if metadata:
        meta.update(dict(metadata))
    arrays["metadata_json"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    return arrays


def save_g2_remapping_operators(arrays: Mapping[str, np.ndarray], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load_g2_remapping_operators(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def align_grid_to_operator(
    values: np.ndarray,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    operators: Mapping[str, np.ndarray],
    source_name: str,
    *,
    atol: float = 2e-4,
) -> np.ndarray:
    """Reorient a source grid to the operator's canonical ascending axes.

    The function accepts any leading dimensions followed by ``[H, W]``. It
    permits an input latitude and/or longitude axis in reverse order, but
    refuses subtly different coordinates instead of silently applying a stale
    operator to a changed ERA5 grid.
    """

    prefix = f"source_{source_name}_"
    values = np.asarray(values)
    lat_axis = np.asarray(lat_axis, dtype=np.float64).reshape(-1)
    lon_axis = np.asarray(lon_axis, dtype=np.float64).reshape(-1)
    expected_lat = np.asarray(operators[prefix + "lat_axis"], dtype=np.float64)
    expected_lon = np.asarray(operators[prefix + "lon_axis"], dtype=np.float64)
    if values.ndim < 2 or values.shape[-2:] != (lat_axis.size, lon_axis.size):
        raise ValueError(
            f"{source_name}: values shape {values.shape} does not match provided axes "
            f"({lat_axis.size}, {lon_axis.size})."
        )

    if lat_axis.shape != expected_lat.shape:
        raise ValueError(
            f"{source_name}: latitude length {lat_axis.size} does not match the G2 operator "
            f"length {expected_lat.size}. Check the input grid and rebuild G2 operators if its "
            "ERA5 definition changed."
        )

    # Static global grids may contain both -180 and +180, whereas ERA5 stores
    # only one physical copy of that meridian. Remove the redundant final
    # column before the standard coordinate-orientation checks below.
    if lon_axis.size == expected_lon.size + 1:
        has_duplicate_endpoint = np.isclose(lon_axis[-1] - lon_axis[0], 360.0, atol=atol)
        if has_duplicate_endpoint and np.allclose(lon_axis[:-1], expected_lon, rtol=0.0, atol=atol):
            values = values[..., :-1]
            lon_axis = lon_axis[:-1]
    if lon_axis.shape != expected_lon.shape:
        raise ValueError(
            f"{source_name}: longitude length {lon_axis.size} does not match the G2 operator "
            f"length {expected_lon.size}. Check the input grid and rebuild G2 operators if its "
            "ERA5 definition changed."
        )

    if np.allclose(lat_axis, expected_lat, rtol=0.0, atol=atol):
        pass
    elif np.allclose(lat_axis[::-1], expected_lat, rtol=0.0, atol=atol):
        values = np.flip(values, axis=-2)
    else:
        raise ValueError(
            f"{source_name}: latitude axis does not match the saved G2 operator. "
            "Rebuild operators if the ERA5 grid definition changed."
        )

    if np.allclose(lon_axis, expected_lon, rtol=0.0, atol=atol):
        pass
    elif np.allclose(lon_axis[::-1], expected_lon, rtol=0.0, atol=atol):
        values = np.flip(values, axis=-1)
    else:
        raise ValueError(
            f"{source_name}: longitude axis does not match the saved G2 operator. "
            "Rebuild operators if the ERA5 grid definition changed."
        )
    return values


def apply_bilinear_numpy(values: np.ndarray, operators: Mapping[str, np.ndarray], source_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Apply one source operator to values shaped ``[..., H, W]``.

    Returns the interpolated values ``[..., M]`` and their corresponding G1
    node indices ``[M]``. It intentionally validates spatial shape so a changed
    ERA5 grid cannot silently reuse an incompatible operator.
    """

    prefix = f"source_{source_name}_"
    shape = tuple(int(v) for v in operators[prefix + "grid_shape"])
    values = np.asarray(values)
    if values.ndim < 2 or tuple(values.shape[-2:]) != shape:
        raise ValueError(f"{source_name}: expected trailing grid shape {shape}, got {values.shape}")
    flat = values.reshape(*values.shape[:-2], -1)
    flat_idx = np.asarray(operators[prefix + "flat_idx"], dtype=np.int64)
    weight = np.asarray(operators[prefix + "weight"], dtype=values.dtype)
    mapped = (flat[..., flat_idx] * weight).sum(axis=-1)
    return mapped, np.asarray(operators[prefix + "node_idx"], dtype=np.int32)


def apply_g2_blend_numpy(source_values: Mapping[str, np.ndarray], operators: Mapping[str, np.ndarray]) -> np.ndarray:
    """Map all sources and blend them into one ``[..., N_mesh]`` G1 tensor."""

    source_names = [str(v) for v in operators["source_names"].tolist()]
    missing = [name for name in source_names if name not in source_values]
    if missing:
        raise KeyError(f"Missing G2 source values: {missing}")
    n_mesh = int(operators["N_mesh"])
    blend_weight = np.asarray(operators["blend_weight"], dtype=np.float32)
    first = np.asarray(source_values[source_names[0]])
    out = np.zeros((*first.shape[:-2], n_mesh), dtype=np.result_type(first.dtype, np.float32))
    for source_idx, name in enumerate(source_names):
        mapped, node_idx = apply_bilinear_numpy(source_values[name], operators, name)
        w = blend_weight[node_idx, source_idx]
        out[..., node_idx] += mapped * w
    return out


def summarise_g2_operators(operators: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Return a small diagnostics table suitable for a notebook."""

    source_names = [str(v) for v in operators["source_names"].tolist()]
    blend = np.asarray(operators["blend_weight"], dtype=np.float32)
    rows = []
    for source_idx, name in enumerate(source_names):
        prefix = f"source_{name}_"
        rows.append({
            "source": name,
            "active_nodes": int(len(operators[prefix + "node_idx"])),
            "grid_shape": tuple(int(v) for v in operators[prefix + "grid_shape"]),
            "mean_blend_weight": float(blend[:, source_idx].mean()),
            "positive_blend_nodes": int(np.count_nonzero(blend[:, source_idx] > 0.0)),
            "full_blend_nodes": int(np.count_nonzero(blend[:, source_idx] >= 1.0 - 1e-6)),
        })
    return rows
