"""Train-period statistics for G2-remapped ERA5 fields on the G1 mesh."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import xarray as xr

from .g2_remapping import align_grid_to_operator, apply_g2_blend_numpy
from .shards import open_pressure_month, open_surface_month
from .stats import Welford1D


def build_channel_order(variables: Mapping[str, Any]) -> list[str]:
    """Return the legacy stats order shared with the deterministic pipeline."""

    surface = [str(v) for v in variables["surface"]]
    precip = str(variables["precipitation"].get("output_name", "tp_log"))
    pressure = variables["pressure"]
    return surface + [precip] + [
        f"{var}_{level}"
        for level in pressure["levels"]
        for var in pressure["variables"]
    ]


def build_channel_names(channel_order: Sequence[str]) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Build model channel labels and level metadata from stats order."""

    sfc, by_level = [], {}
    for name in channel_order:
        name = str(name)
        if "_" in name and name.rsplit("_", 1)[-1].isdigit():
            var, level = name.rsplit("_", 1)
            by_level.setdefault(level, []).append(var)
        else:
            sfc.append(name)
    ordered_pressure = [level for level in ("850", "500", "300") if level in by_level]
    ordered_pressure += [level for level in by_level if level not in ordered_pressure]
    levels = ["sfc", *ordered_pressure]
    vars_by_level = {"sfc": sfc, **{level: by_level[level] for level in ordered_pressure}}
    channel_names = [f"{var}@sfc" for var in sfc]
    for level in ordered_pressure:
        channel_names.extend(f"{var}@{level}" for var in by_level[level])
    return channel_names, levels, vars_by_level


def _common_times(datasets: Mapping[str, Mapping[str, xr.Dataset]]) -> np.ndarray:
    common: np.ndarray | None = None
    for source, parts in datasets.items():
        t_surface = np.asarray(parts["surface"]["valid_time"].values).astype("datetime64[s]")
        t_pressure = np.asarray(parts["pressure"]["valid_time"].values).astype("datetime64[s]")
        times = np.intersect1d(t_surface, t_pressure)
        common = times if common is None else np.intersect1d(common, times)
    if common is None or common.size == 0:
        raise RuntimeError("No common surface/pressure timestamps across all G2 sources.")
    return np.asarray(common).astype("datetime64[s]")


def open_g2_month(source_roots: Mapping[str, str | Path], year: int, month: int) -> tuple[dict[str, dict[str, xr.Dataset]], np.ndarray]:
    """Open one month and select timestamps common to every G2 source."""

    datasets: dict[str, dict[str, xr.Dataset]] = {}
    try:
        for name, root_value in source_roots.items():
            root = Path(root_value)
            surface = open_surface_month(root, year, month)
            pressure = open_pressure_month(root, year, month)
            if surface is None or pressure is None:
                raise FileNotFoundError(f"{name}: missing surface or pressure files for {year}-{month:02d}")
            datasets[name] = {"surface": surface, "pressure": pressure}
        common = _common_times(datasets)
        for parts in datasets.values():
            parts["surface"] = parts["surface"].sel(valid_time=common)
            parts["pressure"] = parts["pressure"].sel(valid_time=common)
        return datasets, common
    except Exception:
        close_g2_month(datasets)
        raise


def close_g2_month(datasets: Mapping[str, Mapping[str, xr.Dataset]]) -> None:
    """Close all xarray datasets opened by :func:`open_g2_month`."""

    for parts in datasets.values():
        for dataset in parts.values():
            try:
                dataset.close()
            except Exception:
                pass


def _to_time_lat_lon(data: xr.DataArray, *, source_name: str, operators: Mapping[str, np.ndarray]) -> np.ndarray:
    required = {"valid_time", "lat", "lon"}
    if not required.issubset(data.dims):
        raise ValueError(f"{source_name}: expected dimensions {required}, got {data.dims}")
    values = data.transpose("valid_time", "lat", "lon").values.astype(np.float32)
    return align_grid_to_operator(
        values,
        np.asarray(data["lat"].values),
        np.asarray(data["lon"].values),
        operators,
        source_name,
    )


def _raw_channel_from_source(
    parts: Mapping[str, xr.Dataset],
    channel_key: str,
    *,
    source_name: str,
    operators: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Extract one unnormalised source field as ``[T, H, W]``."""

    surface = parts["surface"]
    pressure = parts["pressure"]
    if channel_key == "tp_log":
        variable = "tp"
        data = surface[variable]
    elif "_" in channel_key and channel_key.rsplit("_", 1)[-1].isdigit():
        variable, level = channel_key.rsplit("_", 1)
        if variable not in pressure:
            raise KeyError(f"{source_name}: pressure variable '{variable}' is missing")
        data = pressure[variable].sel(pressure_level=int(level))
    else:
        variable = channel_key
        if variable not in surface:
            raise KeyError(f"{source_name}: surface variable '{variable}' is missing")
        data = surface[variable]
    return _to_time_lat_lon(data, source_name=source_name, operators=operators)


def remap_channel_to_g1(
    datasets: Mapping[str, Mapping[str, xr.Dataset]],
    channel_key: str,
    operators: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Apply G2 source remapping and blending to a model channel.

    Total precipitation is blended in physical units and transformed with
    ``log1p`` afterwards; all other channels are linear under interpolation and
    blending.
    """

    source_names = [str(v) for v in operators["source_names"].tolist()]
    values = {
        name: _raw_channel_from_source(datasets[name], channel_key, source_name=name, operators=operators)
        for name in source_names
    }
    mapped = apply_g2_blend_numpy(values, operators).astype(np.float32, copy=False)
    if channel_key == "tp_log":
        mapped = np.log1p(np.maximum(mapped, 0.0)).astype(np.float32, copy=False)
    if not np.isfinite(mapped).all():
        raise ValueError(f"{channel_key}: remapped G2 field contains non-finite values")
    return mapped


def compute_g2_train_stats(
    *,
    operators: Mapping[str, np.ndarray],
    source_roots: Mapping[str, str | Path],
    variables: Mapping[str, Any],
    start_year: int,
    end_year: int,
    months: Sequence[int],
    std_floor: float,
    skip_missing_months: bool = True,
    fail_fast: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Compute streaming channel statistics after G2 remapping over train data only."""

    channel_order = build_channel_order(variables)
    stats = {channel: Welford1D() for channel in channel_order}
    processed, skipped = [], []
    source_names = [str(v) for v in operators["source_names"].tolist()]
    if list(source_roots) != source_names:
        raise ValueError(f"Source root order must match G2 operators: {source_names}")

    for year in range(int(start_year), int(end_year) + 1):
        for month in months:
            tag = f"{year}-{int(month):02d}"
            datasets: dict[str, dict[str, xr.Dataset]] = {}
            try:
                datasets, common_times = open_g2_month(source_roots, year, int(month))
                for channel in channel_order:
                    stats[channel].update(remap_channel_to_g1(datasets, channel, operators))
                processed.append({"month": tag, "timestamps": int(common_times.size)})
                if verbose:
                    print(f"[OK] {tag}: {int(common_times.size)} common timestamps")
            except Exception as exc:
                skipped.append({"month": tag, "reason": str(exc)})
                if fail_fast or not skip_missing_months:
                    raise
                warnings.warn(f"[SKIP] {tag}: {exc}")
            finally:
                close_g2_month(datasets)

    mean, std, count = [], [], []
    for channel in channel_order:
        mu, sigma, n = stats[channel].finalize(std_floor)
        mean.append(mu)
        std.append(sigma)
        count.append(n)
    channel_names, levels, vars_by_level = build_channel_names(channel_order)
    return {
        "order": channel_order,
        "channel_names": channel_names,
        "levels": levels,
        "vars_by_level": vars_by_level,
        "mean": mean,
        "std": std,
        "count": count,
        "processed_months": processed,
        "skipped_months": skipped,
    }


def save_g2_stats(stats: Mapping[str, Any], npz_path: str | Path, json_path: str | Path, *, metadata: Mapping[str, Any]) -> None:
    """Save one stats bundle in NPZ and transparent JSON representations."""

    npz_path = Path(npz_path)
    json_path = Path(json_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        order=np.asarray(stats["order"], dtype=object),
        channel_names=np.asarray(stats["channel_names"], dtype=object),
        levels=np.asarray(stats["levels"], dtype=object),
        vars_by_level=np.asarray(json.dumps(stats["vars_by_level"], sort_keys=True), dtype=object),
        mean=np.asarray(stats["mean"], dtype=np.float64),
        std=np.asarray(stats["std"], dtype=np.float64),
        count=np.asarray(stats["count"], dtype=np.int64),
    )
    payload = {**dict(metadata), **dict(stats)}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
