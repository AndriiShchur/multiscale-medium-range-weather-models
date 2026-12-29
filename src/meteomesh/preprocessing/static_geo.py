"""Build static geo-factor grids for multiscale weather graphs.

This module is intentionally independent of JIGSAW. It can be run on Windows
against already downloaded DEM and Natural Earth files.

Outputs are compressed NPZ files with:
    geo      [4, H, W] = elev_z, slope_z, relief_z, water_bin
    lat2d    [H, W]
    lon2d    [H, W]
    lat1d    [H]
    lon1d    [W]
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import scipy.ndimage as ndi
import shapely.geometry
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise ImportError("PyYAML is required. Install it with: pip install pyyaml") from exc


DEFAULT_CHANNELS = ("elev_z", "slope_z", "relief_z", "water_bin")


@dataclass(frozen=True)
class GeoLevelSpec:
    """Configuration for one static geo-factor grid."""

    key: str
    name: str
    label: str
    step_deg: float
    area: Tuple[float, float, float, float]
    output_subdir: str


@dataclass(frozen=True)
class StaticGeoPaths:
    """Input and output paths for static geo-factor generation."""

    dem_path: Path
    ocean_dir: Path
    lakes_dir: Path
    rivers_dir: Path
    output_dir: Path
    visualisation_dir: Path


@dataclass(frozen=True)
class StaticGeoBuildConfig:
    """Build parameters shared by all grid levels."""

    overwrite: bool = False
    dem_pad_deg: float = 1.5
    river_buffer_m: float = 2000.0
    earth_radius_m: float = 6_371_000.0
    output_filename: str = "geo_static.npz"
    channels: Tuple[str, ...] = DEFAULT_CHANNELS


@dataclass(frozen=True)
class StaticGeoConfig:
    """Full static geo-factor generation config."""

    paths: StaticGeoPaths
    build: StaticGeoBuildConfig
    levels: Tuple[GeoLevelSpec, ...]


def load_static_geo_config(config_path: str | Path, project_root: str | Path = ".") -> StaticGeoConfig:
    """Load a YAML config and resolve all paths relative to ``project_root``."""
    config_path = Path(config_path)
    project_root = Path(project_root).resolve()

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    paths_raw = raw["paths"]
    ne_raw = paths_raw["natural_earth"]
    paths = StaticGeoPaths(
        dem_path=(project_root / paths_raw["dem_path"]).resolve(),
        ocean_dir=(project_root / ne_raw["ocean_dir"]).resolve(),
        lakes_dir=(project_root / ne_raw["lakes_dir"]).resolve(),
        rivers_dir=(project_root / ne_raw["rivers_dir"]).resolve(),
        output_dir=(project_root / paths_raw["output_dir"]).resolve(),
        visualisation_dir=(project_root / paths_raw.get("visualisation_dir", "outputs/geo_viz")).resolve(),
    )

    build_raw = raw.get("build", {})
    build = StaticGeoBuildConfig(
        overwrite=bool(build_raw.get("overwrite", False)),
        dem_pad_deg=float(build_raw.get("dem_pad_deg", 1.5)),
        river_buffer_m=float(build_raw.get("river_buffer_m", 2000.0)),
        earth_radius_m=float(build_raw.get("earth_radius_m", 6_371_000.0)),
        output_filename=str(build_raw.get("output_filename", "geo_static.npz")),
        channels=tuple(build_raw.get("channels", DEFAULT_CHANNELS)),
    )

    levels = tuple(
        GeoLevelSpec(
            key=str(item["key"]),
            name=str(item["name"]),
            label=str(item.get("label", item["name"])),
            step_deg=float(item["step_deg"]),
            area=tuple(float(v) for v in item["area"]),  # type: ignore[arg-type]
            output_subdir=str(item["output_subdir"]),
        )
        for item in raw["levels"]
    )

    return StaticGeoConfig(paths=paths, build=build, levels=levels)


def config_to_output_paths(config: StaticGeoConfig) -> Dict[str, Path]:
    """Return output NPZ paths by level key."""
    return {
        level.key: config.paths.output_dir / level.output_subdir / config.build.output_filename
        for level in config.levels
    }


def compute_mu_sigma(x: np.ndarray) -> Tuple[float, float]:
    """Compute finite-value mean and standard deviation."""
    mask = np.isfinite(x)
    if not bool(mask.any()):
        return 0.0, 1.0
    mu = float(np.mean(x[mask]))
    sd = float(np.std(x[mask]) + 1e-6)
    return mu, sd


def area_to_extent(area: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert CDS-style area [N, W, S, E] to plotting extent [W, E, S, N]."""
    lat_max, lon_min, lat_min, lon_max = area
    return float(lon_min), float(lon_max), float(lat_min), float(lat_max)


def union_area(areas: Iterable[Sequence[float]]) -> Tuple[float, float, float, float]:
    """Return the smallest CDS-style area covering all input areas."""
    arr = np.array(list(areas), dtype=np.float64)
    lat_max = float(np.max(arr[:, 0]))
    lon_min = float(np.min(arr[:, 1]))
    lat_min = float(np.min(arr[:, 2]))
    lon_max = float(np.max(arr[:, 3]))
    return lat_max, lon_min, lat_min, lon_max


def make_grid(area: Sequence[float], step_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create regular lat/lon grid for cell centres.

    Area convention is [lat_max, lon_min, lat_min, lon_max]. Returned latitudes
    and longitudes are ascending.
    """
    lat_max, lon_min, lat_min, lon_max = (float(v) for v in area)
    lats = np.arange(lat_min, lat_max + 1e-9, step_deg, dtype=np.float64)
    lons = np.arange(lon_min, lon_max + 1e-9, step_deg, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lons, lats)
    return lats, lons, lat2d.astype(np.float32), lon2d.astype(np.float32)


def load_etopo1_subset(path_nc: str | Path, area: Sequence[float], pad_deg: float = 1.0) -> xr.Dataset:
    """Load an ETOPO1 subset for the requested area.

    The original ETOPO1 file usually uses dimensions x/y/z. They are renamed to
    lon/lat/elev. Longitudes are normalised to [-180, 180].
    """
    path_nc = Path(path_nc)
    ds = xr.open_dataset(path_nc, engine="netcdf4").rename({"x": "lon", "y": "lat", "z": "elev"})

    if float(ds.lon.max()) > 180.0:
        ds = ds.assign_coords(lon=((ds.lon + 180) % 360) - 180)

    ds = ds.sortby(["lat", "lon"])
    lat_max, lon_min, lat_min, lon_max = (float(v) for v in area)

    ds_sub = ds.sel(
        lon=slice(max(-180.0, lon_min - pad_deg), min(180.0, lon_max + pad_deg)),
        lat=slice(max(-90.0, lat_min - pad_deg), min(90.0, lat_max + pad_deg)),
    )
    ds_sub["elev"] = ds_sub["elev"].astype(np.float32)
    return ds_sub


def interp_dem_to_grid(dem_sub: xr.Dataset, lat2d: np.ndarray, lon2d: np.ndarray) -> np.ndarray:
    """Interpolate DEM elevation to a regular target grid.

    Target grids for ERA5-compatible global fields include the exact poles.
    Some DEM products stop infinitesimally short of those rows, so points are
    clipped to the available DEM extent before interpolation. This is a
    nearest-edge extension only at the domain boundary, not extrapolation in
    the interior.
    """
    latg = dem_sub.lat.values.astype(np.float64)
    long = dem_sub.lon.values.astype(np.float64)
    grid = dem_sub["elev"].values.astype(np.float32)

    rgi = RegularGridInterpolator(
        (latg, long), grid, method="linear", bounds_error=False, fill_value=np.nan
    )
    pts = np.c_[lat2d.ravel().astype(np.float64), lon2d.ravel().astype(np.float64)]
    pts[:, 0] = np.clip(pts[:, 0], latg[0], latg[-1])
    pts[:, 1] = np.clip(pts[:, 1], long[0], long[-1])
    return rgi(pts).reshape(lat2d.shape).astype(np.float32)


def slope_and_relief(
    elev: np.ndarray,
    lat2d: np.ndarray,
    step_deg: float,
    earth_radius_m: float = 6_371_000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute slope angle and local relief range.

    Slope is computed from central finite differences. Relief is the 3x3
    max-min elevation range.
    """
    dlat_rad = math.radians(step_deg)
    dy = earth_radius_m * dlat_rad

    dz_dy = np.zeros_like(elev, dtype=np.float32)
    dz_dy[1:-1, :] = (elev[2:, :] - elev[:-2, :]) / (2.0 * dy)
    dz_dy[0, :] = (elev[1, :] - elev[0, :]) / dy
    dz_dy[-1, :] = (elev[-1, :] - elev[-2, :]) / dy

    dz_dx = np.zeros_like(elev, dtype=np.float32)
    coslat = np.cos(np.radians(lat2d)).astype(np.float64)
    dlon_rad = math.radians(step_deg)
    dx = (earth_radius_m * dlon_rad) * np.maximum(coslat, 1e-6)

    dz_dx[:, 1:-1] = (elev[:, 2:] - elev[:, :-2]) / (2.0 * dx[:, 1:-1])
    dz_dx[:, 0] = (elev[:, 1] - elev[:, 0]) / dx[:, 0]
    dz_dx[:, -1] = (elev[:, -1] - elev[:, -2]) / dx[:, -1]

    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad).astype(np.float32)

    max3 = ndi.maximum_filter(elev, size=3, mode="nearest")
    min3 = ndi.minimum_filter(elev, size=3, mode="nearest")
    relief = (max3 - min3).astype(np.float32)
    return slope_deg, relief


def find_shp_in(dirpath: str | Path) -> Path:
    """Find the first shapefile under a directory."""
    dirpath = Path(dirpath)
    shps = list(dirpath.glob("**/*.shp"))
    if not shps:
        raise FileNotFoundError(f"No .shp found under {dirpath}")
    return shps[0]


def build_water_mask(
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    ocean_dir: str | Path,
    lakes_dir: str | Path,
    rivers_dir: str | Path,
    river_buffer_m: float = 2000.0,
) -> np.ndarray:
    """Return uint8 mask [H, W], where 1 means ocean/lake/river water."""
    h, w = lat2d.shape
    bbox = shapely.geometry.box(float(lon2d.min()), float(lat2d.min()), float(lon2d.max()), float(lat2d.max()))

    pts_gdf = gpd.GeoDataFrame(
        {"idx": np.arange(h * w, dtype=np.int64)},
        geometry=gpd.points_from_xy(lon2d.ravel(), lat2d.ravel()),
        crs="EPSG:4326",
    )
    water = np.zeros(h * w, dtype=np.uint8)

    try:
        oceans = gpd.read_file(find_shp_in(ocean_dir)).to_crs("EPSG:4326")
        oceans = oceans[oceans.intersects(bbox)]
        if not oceans.empty:
            joined = gpd.sjoin(pts_gdf, oceans[["geometry"]], predicate="within", how="inner")
            water[joined["idx"].to_numpy(dtype=np.int64)] = 1
    except Exception as exc:
        warnings.warn(f"Ocean layer skipped: {exc}")

    try:
        lakes = gpd.read_file(find_shp_in(lakes_dir)).to_crs("EPSG:4326")
        lakes = lakes[lakes.intersects(bbox)]
        if not lakes.empty:
            joined = gpd.sjoin(pts_gdf, lakes[["geometry"]], predicate="within", how="inner")
            water[joined["idx"].to_numpy(dtype=np.int64)] = 1
    except Exception as exc:
        warnings.warn(f"Lakes layer skipped: {exc}")

    try:
        rivers = gpd.read_file(find_shp_in(rivers_dir))
        rivers_metric = rivers.to_crs("EPSG:3035")
        rivers_buf = gpd.GeoDataFrame(geometry=rivers_metric.buffer(river_buffer_m), crs="EPSG:3035")
        pts_metric = pts_gdf.to_crs("EPSG:3035")
        joined = gpd.sjoin(pts_metric, rivers_buf, predicate="within", how="inner")
        water[joined["idx"].to_numpy(dtype=np.int64)] = 1
    except Exception as exc:
        warnings.warn(f"Rivers layer skipped: {exc}")

    return water.reshape(h, w).astype(np.uint8)


def _static_geo_output_matches_level(out_path: Path, level: GeoLevelSpec, build: StaticGeoBuildConfig) -> bool:
    """Check whether a cached static field was produced for the requested grid."""

    try:
        with np.load(out_path, allow_pickle=True) as data:
            if not {"geo", "area", "step"}.issubset(data.files):
                return False
            area_matches = np.allclose(np.asarray(data["area"], dtype=np.float64), np.asarray(level.area, dtype=np.float64))
            step_matches = np.isclose(float(data["step"]), float(level.step_deg))
            channels_match = tuple(str(v) for v in data.get("channels", [])) == tuple(build.channels)
            values_finite = bool(np.isfinite(np.asarray(data["geo"], dtype=np.float32)).all())
            return bool(area_matches and step_matches and channels_match and values_finite)
    except Exception:
        return False


def build_geo_for_level(
    level: GeoLevelSpec,
    dem_sub: xr.Dataset,
    paths: StaticGeoPaths,
    build: StaticGeoBuildConfig,
) -> Path:
    """Build and save one geo-factor grid."""
    out_path = paths.output_dir / level.output_subdir / build.output_filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not build.overwrite:
        if _static_geo_output_matches_level(out_path, level, build):
            print(f"[SKIP] {level.name}: {out_path} already matches the configured grid.")
            return out_path
        print(f"[REBUILD] {level.name}: cached output does not match the configured area, step, or channels.")

    print(f"\n=== {level.name} | step={level.step_deg}° | area={list(level.area)} ===")
    lat1d, lon1d, lat2d, lon2d = make_grid(level.area, level.step_deg)
    height, width = lat2d.shape
    print(f"grid: H={height:,}, W={width:,}, cells={height * width:,}")

    elev = interp_dem_to_grid(dem_sub, lat2d, lon2d)
    slope_deg, relief = slope_and_relief(elev, lat2d, level.step_deg, build.earth_radius_m)

    mu_elev, sd_elev = compute_mu_sigma(elev)
    mu_slope, sd_slope = compute_mu_sigma(slope_deg)
    mu_relief, sd_relief = compute_mu_sigma(relief)

    elev_z = ((elev - mu_elev) / sd_elev).astype(np.float32)
    slope_z = ((slope_deg - mu_slope) / sd_slope).astype(np.float32)
    relief_z = ((relief - mu_relief) / sd_relief).astype(np.float32)

    water = build_water_mask(
        lat2d,
        lon2d,
        ocean_dir=paths.ocean_dir,
        lakes_dir=paths.lakes_dir,
        rivers_dir=paths.rivers_dir,
        river_buffer_m=build.river_buffer_m,
    )

    geo = np.stack([elev_z, slope_z, relief_z, water.astype(np.float32)], axis=0).astype(np.float32)

    np.savez_compressed(
        out_path,
        geo=geo,
        lat2d=lat2d.astype(np.float32),
        lon2d=lon2d.astype(np.float32),
        lat1d=lat1d.astype(np.float32),
        lon1d=lon1d.astype(np.float32),
        mu_elev=np.float64(mu_elev),
        sd_elev=np.float64(sd_elev),
        mu_slope=np.float64(mu_slope),
        sd_slope=np.float64(sd_slope),
        mu_relief=np.float64(mu_relief),
        sd_relief=np.float64(sd_relief),
        source_dem=str(paths.dem_path),
        area=np.array(level.area, dtype=np.float64),
        extent=np.array(area_to_extent(level.area), dtype=np.float64),
        step=np.float32(level.step_deg),
        level_key=np.array(level.key, dtype=object),
        level_name=np.array(level.name, dtype=object),
        level_label=np.array(level.label, dtype=object),
        channels=np.array(build.channels, dtype=object),
    )

    print(f"[OK] saved {out_path}")
    print(f"water=1 count: {int(water.sum()):,} / {height * width:,}")
    return out_path


def build_static_geo_from_config(config: StaticGeoConfig) -> Dict[str, Path]:
    """Build all static geo-factor grids described by a config."""
    config.paths.output_dir.mkdir(parents=True, exist_ok=True)
    config.paths.visualisation_dir.mkdir(parents=True, exist_ok=True)

    full_area = union_area(level.area for level in config.levels)
    dem_sub = load_etopo1_subset(config.paths.dem_path, full_area, pad_deg=config.build.dem_pad_deg)

    print(
        "DEM subset:",
        f"lon {float(dem_sub.lon.min()):.3f}..{float(dem_sub.lon.max()):.3f} (n={dem_sub.sizes['lon']:,})",
        f"lat {float(dem_sub.lat.min()):.3f}..{float(dem_sub.lat.max()):.3f} (n={dem_sub.sizes['lat']:,})",
    )

    out: Dict[str, Path] = {}
    for level in config.levels:
        out[level.key] = build_geo_for_level(level, dem_sub, config.paths, config.build)
    return out


def summarise_geo_npz(npz_path: str | Path) -> Dict[str, Any]:
    """Return a compact summary of a generated static geo-factor NPZ file."""
    npz_path = Path(npz_path)
    z = np.load(npz_path, allow_pickle=True)
    geo = z["geo"]
    channels = [str(c) for c in z["channels"].tolist()]
    area = z["area"].astype(float).tolist()
    step = float(z["step"])

    return {
        "path": str(npz_path),
        "shape": tuple(int(v) for v in geo.shape),
        "channels": channels,
        "step_deg": step,
        "area": area,
        "water_pct": float(100.0 * np.mean(geo[channels.index("water_bin")] >= 0.5)) if "water_bin" in channels else None,
    }


def summarise_outputs(paths: Mapping[str, str | Path]) -> List[Dict[str, Any]]:
    """Summarise multiple generated NPZ files."""
    return [summarise_geo_npz(path) for path in paths.values()]
