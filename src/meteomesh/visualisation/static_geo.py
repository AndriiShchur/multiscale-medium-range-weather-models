"""Visualisation helpers for static geo-factor grids."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import shapely.geometry
from matplotlib.ticker import FixedLocator, FuncFormatter

from meteomesh.preprocessing.static_geo import area_to_extent, find_shp_in


def _as_path(path: str | Path) -> Path:
    return path if isinstance(path, Path) else Path(path)


def load_ne_layers(
    ocean_dir: str | Path,
    lakes_dir: str | Path,
    rivers_dir: str | Path,
    extent: Sequence[float] = (-180.0, 180.0, -89.999, 89.999),
):
    """Load Natural Earth layers clipped to a plotting extent.

    Extent convention: [lon_min, lon_max, lat_min, lat_max].
    """
    xmin, xmax, ymin, ymax = (float(v) for v in extent)
    bbox = shapely.geometry.box(xmin, ymin, xmax, ymax)

    oceans = lakes = rivers = None

    try:
        oceans = gpd.read_file(find_shp_in(ocean_dir)).to_crs("EPSG:4326")
        oceans = oceans[oceans.intersects(bbox)]
    except Exception as exc:
        print(f"[NE] oceans skipped: {exc}")

    try:
        lakes = gpd.read_file(find_shp_in(lakes_dir)).to_crs("EPSG:4326")
        lakes = lakes[lakes.intersects(bbox)]
    except Exception as exc:
        print(f"[NE] lakes skipped: {exc}")

    try:
        rivers = gpd.read_file(find_shp_in(rivers_dir)).to_crs("EPSG:4326")
        rivers = rivers[rivers.intersects(bbox)]
    except Exception as exc:
        print(f"[NE] rivers skipped: {exc}")

    return oceans, lakes, rivers


def union_extent_from_npz(paths: Mapping[str, str | Path]) -> Tuple[float, float, float, float]:
    """Return union plotting extent [W, E, S, N] for multiple NPZ grids."""
    extents = []
    for path in paths.values():
        z = np.load(path, allow_pickle=True)
        if "extent" in z.files:
            extents.append(z["extent"].astype(float))
        else:
            area = z["area"].astype(float)
            extents.append(np.array(area_to_extent(area), dtype=np.float64))
    arr = np.vstack(extents)
    return float(arr[:, 0].min()), float(arr[:, 1].max()), float(arr[:, 2].min()), float(arr[:, 3].max())


def _deg_fmt(x, pos=None, kind: str = "lon") -> str:
    if kind == "lon":
        hemi = "E" if x >= 0 else "W"
    else:
        hemi = "N" if x >= 0 else "S"
    return f"{abs(x):.0f}°{hemi}"


def decorate_geo_axes(ax, extent: Sequence[float]):
    """Decorate a lon/lat axis with degree labels."""
    xmin, xmax, ymin, ymax = (float(v) for v in extent)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")

    xticks = np.linspace(xmin, xmax, 8)
    yticks = np.linspace(ymin, ymax, 6)
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: _deg_fmt(x, pos, "lon")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: _deg_fmt(y, pos, "lat")))
    ax.grid(True, ls=":", lw=0.6, alpha=0.6)


def add_ne_overlays(ax, oceans=None, lakes=None, rivers=None):
    """Add Natural Earth coastline/lake/river overlays to an axis."""
    if oceans is not None and not oceans.empty:
        oceans.boundary.plot(ax=ax, color="k", linewidth=0.6, alpha=0.8)
    if lakes is not None and not lakes.empty:
        lakes.boundary.plot(ax=ax, color="k", linewidth=0.5, alpha=0.8)
    if rivers is not None and not rivers.empty:
        try:
            rivers.plot(ax=ax, color="k", linewidth=0.4, alpha=0.6)
        except Exception:
            rivers.boundary.plot(ax=ax, color="k", linewidth=0.4, alpha=0.6)


def _channels(z) -> list[str]:
    chans = list(z["channels"])
    out = []
    for c in chans:
        if isinstance(c, (bytes, np.bytes_)):
            out.append(c.decode("utf-8"))
        else:
            out.append(str(c))
    return out


def _level_label(z, fallback: str) -> str:
    if "level_label" not in z.files:
        return fallback
    value = z["level_label"]
    if hasattr(value, "item"):
        return str(value.item())
    return str(value)


def plot_scalar_on_grid(
    lon2d: np.ndarray,
    lat2d: np.ndarray,
    field2d: np.ndarray,
    title: str,
    unit: str,
    extent: Sequence[float],
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    oceans=None,
    lakes=None,
    rivers=None,
    out_png: Optional[str | Path] = None,
    show: bool = True,
):
    """Plot a scalar field on a lon/lat grid."""
    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=120)
    im = ax.pcolormesh(lon2d, lat2d, field2d, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    decorate_geo_axes(ax, extent)
    add_ne_overlays(ax, oceans, lakes, rivers)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label(unit)
    ax.set_title(title)
    plt.tight_layout()

    if out_png is not None:
        out_png = _as_path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax


def plot_geo_npz(
    npz_path: str | Path,
    var_name: str,
    extent: Optional[Sequence[float]] = None,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    oceans=None,
    lakes=None,
    rivers=None,
    out_png: Optional[str | Path] = None,
    show: bool = True,
):
    """Load one generated NPZ file and plot one static geo-factor channel."""
    npz_path = _as_path(npz_path)
    z = np.load(npz_path, allow_pickle=True)
    geo = z["geo"]
    lat2d = z["lat2d"]
    lon2d = z["lon2d"]
    chans = _channels(z)
    idx = chans.index(var_name)
    field = geo[idx]
    level_label = _level_label(z, npz_path.parent.name)

    if extent is None:
        if "extent" in z.files:
            extent = z["extent"].astype(float).tolist()
        else:
            extent = area_to_extent(z["area"].astype(float))

    if var_name == "water_bin":
        total = int(field.size)
        ones = int((field >= 0.5).sum())
        print(f"[{npz_path}] water=1: {ones:,} / {total:,} ({100.0 * ones / max(total, 1):.2f}%)")

        fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=120)
        decorate_geo_axes(ax, extent)
        add_ne_overlays(ax, oceans, lakes, rivers)
        water_mask = np.ma.masked_where(field < 0.5, field)
        ax.pcolormesh(lon2d, lat2d, water_mask, shading="auto", cmap="Blues", vmin=0.0, vmax=1.0, alpha=0.45)
        ax.set_title(f"{level_label} — water_bin")
        plt.tight_layout()

        if out_png is not None:
            out_png = _as_path(out_png)
            out_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_png, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig, ax

    default_cmap = {"elev_z": "terrain", "slope_z": "viridis", "relief_z": "magma"}.get(var_name, "viridis")
    return plot_scalar_on_grid(
        lon2d,
        lat2d,
        field,
        title=f"{level_label} — {var_name}",
        unit="z-score",
        extent=extent,
        cmap=cmap or default_cmap,
        vmin=vmin,
        vmax=vmax,
        oceans=oceans,
        lakes=lakes,
        rivers=rivers,
        out_png=out_png,
        show=show,
    )


def compare_levels(
    paths: Mapping[str, str | Path],
    var_name: str,
    extent: Optional[Sequence[float]] = None,
    oceans=None,
    lakes=None,
    rivers=None,
    cmaps: Optional[Mapping[str, str]] = None,
    out_png: Optional[str | Path] = None,
    show: bool = True,
):
    """Compare one variable across all available static-grid levels."""
    keys = list(paths.keys())
    loaded = {key: np.load(path, allow_pickle=True) for key, path in paths.items()}
    labels = {key: _level_label(loaded[key], key) for key in keys}

    if extent is None:
        extent = union_extent_from_npz(paths)

    chans = _channels(next(iter(loaded.values())))
    idx = chans.index(var_name)

    n = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 5.5), dpi=120, sharex=True, sharey=True)
    if n == 1:
        axes = np.array([axes])

    if var_name == "water_bin":
        for ax, key in zip(axes, keys):
            z = loaded[key]
            fld = z["geo"][idx]
            lat2d = z["lat2d"]
            lon2d = z["lon2d"]
            ones = int((fld >= 0.5).sum())
            total = int(fld.size)
            pct = 100.0 * ones / max(total, 1)

            decorate_geo_axes(ax, extent)
            add_ne_overlays(ax, oceans, lakes, rivers)
            water_mask = np.ma.masked_where(fld < 0.5, fld)
            ax.pcolormesh(lon2d, lat2d, water_mask, shading="auto", cmap="Blues", vmin=0.0, vmax=1.0, alpha=0.45)
            ax.set_title(f"{labels[key]} — water: {pct:.1f}%")
    else:
        fields = [loaded[key]["geo"][idx] for key in keys]
        vmin = min(float(np.nanmin(f)) for f in fields)
        vmax = max(float(np.nanmax(f)) for f in fields)
        cmap_default = {"elev_z": "terrain", "slope_z": "viridis", "relief_z": "magma"}.get(var_name, "viridis")
        use_cmap = (cmaps or {}).get(var_name, cmap_default)
        im = None
        for ax, key, fld in zip(axes, keys, fields):
            z = loaded[key]
            im = ax.pcolormesh(z["lon2d"], z["lat2d"], fld, shading="auto", cmap=use_cmap, vmin=vmin, vmax=vmax)
            decorate_geo_axes(ax, extent)
            add_ne_overlays(ax, oceans, lakes, rivers)
            ax.set_title(labels[key])

        if im is not None:
            cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02)
            cbar.set_label("z-score")

    fig.suptitle(var_name, y=0.98)
    plt.tight_layout()
    if out_png is not None:
        out_png = _as_path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, axes
