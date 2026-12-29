from __future__ import annotations

import calendar

import datetime as dt

import hashlib

import json

import math

from dataclasses import dataclass

from pathlib import Path

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import torch

import xarray as xr

import yaml

SURFACE_VAR_MAP = {
    "t2m": "t2m",
    "d2m": "d2m",
    "msl": "msl",
    "u10": "u10",
    "v10": "v10",
    "skt": "skt",
    "tp_log": "tp",
}

def find_time_name(ds: xr.Dataset) -> str:
    # Prefer a true dimension. New CDS NetCDF files may expose ``valid_time``
    # as a coordinate indexed by the ``time`` dimension.
    for n in ("valid_time", "time"):
        if n in ds.dims:
            return n
    for n in ("valid_time", "time"):
        if n in ds.coords:
            return n
    raise KeyError("time coordinate not found")

def _normalise_time_dimension(ds: xr.Dataset) -> xr.Dataset:
    """Return a dataset whose temporal dimension is consistently ``valid_time``.

    Older ERA5 files store ``valid_time`` as their dimension. Newer CDS files
    can instead use a ``time`` dimension with a one-dimensional
    ``valid_time(time)`` coordinate. ``swap_dims`` handles the latter without
    replacing the actual timestamps by the auxiliary ``time`` coordinate.
    """

    if "valid_time" in ds.dims:
        return ds

    if "valid_time" in ds.coords:
        valid_time = ds["valid_time"]
        if valid_time.ndim == 1 and valid_time.dims[0] in ds.dims:
            return ds.swap_dims({valid_time.dims[0]: "valid_time"})
        raise ValueError(
            "valid_time must be a one-dimensional coordinate when it is not "
            f"already a dimension; got dims={valid_time.dims}."
        )

    if "time" in ds.dims:
        return ds.rename({"time": "valid_time"})

    raise KeyError(
        "time coordinate not found; expected a valid_time or time dimension "
        f"(dims={list(ds.dims)}, coords={list(ds.coords)})."
    )

def _ensure_monotonic_lonlat(ds: xr.Dataset, lon_name: str = "lon", lat_name: str = "lat") -> xr.Dataset:
    if float(ds[lon_name].max()) > 180.0:
        ds = ds.assign_coords({lon_name: ((ds[lon_name] + 180) % 360) - 180})
    if not np.all(np.diff(ds[lon_name].values) > 0):
        ds = ds.sortby(lon_name)
    if not np.all(np.diff(ds[lat_name].values) > 0):
        ds = ds.sortby(lat_name)
    return ds

def norm_names_surface(ds: xr.Dataset) -> xr.Dataset:
    ds = _normalise_time_dimension(ds)
    ren = {}
    if "longitude" in ds.dims or "longitude" in ds.coords:
        ren["longitude"] = "lon"
    if "latitude" in ds.dims or "latitude" in ds.coords:
        ren["latitude"] = "lat"
    tname = find_time_name(ds)
    if tname != "valid_time":
        ren[tname] = "valid_time"
    if ren:
        ds = ds.rename(ren)
    return _ensure_monotonic_lonlat(ds, "lon", "lat")

def norm_names_pressure(ds: xr.Dataset) -> xr.Dataset:
    ds = _normalise_time_dimension(ds)
    lon_name = "longitude" if ("longitude" in ds.coords or "longitude" in ds.dims) else "lon"
    lat_name = "latitude" if ("latitude" in ds.coords or "latitude" in ds.dims) else "lat"
    time_name = (
        "valid_time"
        if ("valid_time" in ds.coords or "valid_time" in ds.dims)
        else ("time" if ("time" in ds.coords or "time" in ds.dims) else None)
    )
    if time_name is None:
        raise KeyError("time coordinate not found in pressure-level dataset")

    lev_candidates = [
        n
        for n in ("pressure_level", "isobaricInhPa", "level", "lev")
        if (n in ds.coords or n in ds.dims)
    ]
    if not lev_candidates:
        raise KeyError("pressure level coordinate not found")
    lev_name = lev_candidates[0]

    ren = {}
    if lon_name != "lon":
        ren[lon_name] = "lon"
    if lat_name != "lat":
        ren[lat_name] = "lat"
    if time_name != "valid_time":
        ren[time_name] = "valid_time"
    if lev_name != "pressure_level":
        ren[lev_name] = "pressure_level"
    if ren:
        ds = ds.rename(ren)

    if ("pressure_level" in ds.coords) and ("pressure_level" not in ds.dims):
        target_len = ds["pressure_level"].sizes.get("pressure_level", ds["pressure_level"].size)
        cand_dims = [d for d in ds.dims if ds.sizes[d] == target_len]
        if cand_dims:
            ds = ds.swap_dims({cand_dims[0]: "pressure_level"})
        else:
            ds = ds.set_index({"pressure_level": "pressure_level"})

    return _ensure_monotonic_lonlat(ds, "lon", "lat")

def open_surface_month(root: Path, year: int, month: int) -> Optional[xr.Dataset]:
    f_surface = root / "surface" / f"surface_{year}_{month:02d}.nc"
    f_precip = root / "surface" / f"surface_p_{year}_{month:02d}.nc"

    if (not f_surface.exists()) and (not f_precip.exists()):
        return None

    # CDS can encode the general surface file with ``time`` and the separate
    # precipitation file with ``valid_time``. Normalise before merging so
    # xarray does not retain two independent temporal dimensions.
    ds = norm_names_surface(xr.open_dataset(f_surface)) if f_surface.exists() else None
    if f_precip.exists():
        ds_p = norm_names_surface(xr.open_dataset(f_precip))
        ds = ds_p if ds is None else xr.merge([ds, ds_p], compat="override", join="outer")

    assert ds is not None
    return ds

def open_pressure_month(root: Path, year: int, month: int) -> Optional[xr.Dataset]:
    f_pressure = root / "pressure_levels" / f"pressure_{year}_{month:02d}.nc"
    if not f_pressure.exists():
        return None
    return norm_names_pressure(xr.open_dataset(f_pressure))

class StatsLookup:
    """Mean/std lookup for the variable order stored in stats_*.npz."""

    def __init__(self, npz_path: Path):
        self.path = Path(npz_path)
        z = np.load(self.path, allow_pickle=True)
        order = list(z["order"])
        if order and isinstance(order[0], (bytes, np.bytes_)):
            order = [o.decode("utf-8") for o in order]
        self.order = [str(o) for o in order]
        self.idx = {n: i for i, n in enumerate(self.order)}
        self.mu = np.asarray(z["mean"], dtype=np.float64)
        self.sd = np.asarray(z["std"], dtype=np.float64)
        self.sd[self.sd < 1e-6] = 1e-6

    def ns_by_name(self, name: str, arr: np.ndarray) -> np.ndarray:
        if name not in self.idx:
            raise KeyError(f"Variable '{name}' not found in stats file {self.path}.")
        i = self.idx[name]
        return ((arr - self.mu[i]) / self.sd[i]).astype(np.float32, copy=False)

def parse_channel_names(obj: Mapping[str, Any]) -> List[str]:
    ch = obj["channel_names"]
    if isinstance(ch, (bytes, bytearray)):
        ch = ch.decode("utf-8")
    if isinstance(ch, str):
        return list(json.loads(ch))
    return [str(x) for x in ch]

def load_shard_basic(shard_path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
    path = Path(shard_path)
    obj = torch.load(path, map_location=map_location)
    values = obj["values"]
    channels = parse_channel_names(obj)
    T, C, N = values.shape
    return {
        "path": path,
        "raw": obj,
        "values": values,
        "channels": channels,
        "T": int(T),
        "C": int(C),
        "N_mesh": int(N),
        "split": str(obj.get("split", "")),
        "month_id": str(obj.get("month_id", path.stem.replace("graph_", ""))),
        "dt_seconds": int(obj["dt_seconds"]),
        "core_start_index": int(obj.get("core_start_index", 0)),
        "core_end_index": int(obj.get("core_end_index", T)),
        "tin_max": int(obj.get("tin_max", 0)),
        "tout_max": int(obj.get("tout_max", 0)),
        "dtype": str(obj.get("dtype", values.dtype)),
    }

def channel_stats_dataframe(shard: Mapping[str, Any]):
    import pandas as pd

    values = shard["values"].detach().cpu().numpy().astype(np.float32, copy=False)
    channels = list(shard["channels"])
    rows: List[Dict[str, Any]] = []
    for ci, channel in enumerate(channels):
        arr = values[:, ci, :]
        finite = np.isfinite(arr)
        valid = arr[finite]
        if valid.size:
            mn = float(np.nanmin(valid))
            mx = float(np.nanmax(valid))
            mean = float(np.nanmean(valid))
            std = float(np.nanstd(valid))
        else:
            mn = mx = mean = std = float("nan")
        if "@" in channel:
            var, level = channel.split("@", 1)
        else:
            var, level = channel, "sfc"
        rows.append(
            {
                "c_idx": ci,
                "channel": channel,
                "var": var,
                "level": level,
                "min": mn,
                "max": mx,
                "mean": mean,
                "std": std,
                "n_total": int(arr.size),
                "n_nan": int(np.isnan(arr).sum()),
                "n_inf": int(np.isinf(arr).sum()),
                "valid_frac": float(np.mean(finite)),
            }
        )
    return pd.DataFrame(rows)
