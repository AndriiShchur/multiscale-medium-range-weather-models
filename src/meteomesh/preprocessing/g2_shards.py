"""Shard creation for the continuous G1 mesh with seam-free G2 remapping."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import xarray as xr
import yaml

from .g2_remapping import load_g2_remapping_operators
from .g2_stats import (
    build_channel_names,
    close_g2_month,
    remap_channel_to_g1,
)
from .shards import StatsLookup, open_pressure_month, open_surface_month


@dataclass(frozen=True)
class G2Split:
    name: str
    start_year: int
    end_year: int


@dataclass(frozen=True)
class G2Window:
    name: str
    tin: int
    tout: int
    stride: int


@dataclass
class G2ShardConfig:
    path: Path
    raw: dict[str, Any]
    static_graph_npz: Path
    operators_npz: Path
    stats_npz: Path
    output_root: Path
    visualisation_dir: Path
    source_roots: dict[str, Path]
    splits: dict[str, G2Split]
    months: list[int]
    tin_max: int
    tout_max: int
    stride: int
    right_context_steps: int
    expected_dt_seconds: int
    manifest_windows: list[G2Window]
    manifests_enabled: bool
    manifests_overwrite: bool
    write_dtype: str
    overwrite_shards: bool
    save_meta_json: bool
    skip_missing_months: bool
    fail_fast: bool
    verbose: bool


def _resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _decode_values(values: np.ndarray) -> list[str]:
    return [item.decode("utf-8") if isinstance(item, (bytes, np.bytes_)) else str(item) for item in values.tolist()]


def _month_start(year: int, month: int) -> dt.datetime:
    return dt.datetime(int(year), int(month), 1)


def _next_month_start(year: int, month: int) -> dt.datetime:
    return _month_start(year + (month == 12), 1 if month == 12 else month + 1)


def _months_overlapping(start: dt.datetime, end_exclusive: dt.datetime) -> list[tuple[int, int]]:
    last = end_exclusive - dt.timedelta(seconds=1)
    out: list[tuple[int, int]] = []
    year, month = start.year, start.month
    while (year, month) <= (last.year, last.month):
        out.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def _unix_seconds(times: np.ndarray) -> np.ndarray:
    return np.asarray(times).astype("datetime64[s]").astype(np.int64)


def _sha256_array(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(values).view(np.uint8))
    return digest.hexdigest()


def _json_dump(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_g2_shard_config(path: str | Path, *, project_root: str | Path | None = None) -> G2ShardConfig:
    path = Path(path).resolve()
    root = Path(project_root).resolve() if project_root is not None else path.parents[2]
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a mapping in {path}")

    paths = raw["paths"]
    storage = raw["window_storage"]
    write = raw["write"]
    runtime = raw.get("runtime", {})
    manifests = raw.get("manifests", {})
    expected_dt_seconds = int(storage.get("expected_dt_seconds", 21600))
    right_context = storage.get("right_context_steps", "auto")
    if right_context == "auto":
        right_context = int(storage["tout_max"])
    right_context = int(right_context)
    if right_context < int(storage["tout_max"]):
        raise ValueError("right_context_steps must be at least tout_max.")

    source_roots = {
        str(name): _resolve_path(root, item["raw_root"])
        for name, item in raw["sources"].items()
    }
    splits = {
        str(name): G2Split(str(name), int(item["start_year"]), int(item["end_year"]))
        for name, item in raw["splits"].items()
    }
    windows = [
        G2Window(str(item["name"]), int(item["tin"]), int(item["tout"]), int(item.get("stride", 1)))
        for item in manifests.get("windows", [])
    ]
    dtype = str(write.get("dtype", "float16"))
    if dtype not in {"float16", "float32"}:
        raise ValueError("write.dtype must be float16 or float32.")

    return G2ShardConfig(
        path=path,
        raw=raw,
        static_graph_npz=_resolve_path(root, paths["static_graph_npz"]),
        operators_npz=_resolve_path(root, paths["operators_npz"]),
        stats_npz=_resolve_path(root, paths["stats_npz"]),
        output_root=_resolve_path(root, paths["output_root"]),
        visualisation_dir=_resolve_path(root, paths["visualisation_dir"]),
        source_roots=source_roots,
        splits=splits,
        months=[int(month) for month in raw["calendar"].get("months", range(1, 13))],
        tin_max=int(storage["tin_max"]),
        tout_max=int(storage["tout_max"]),
        stride=int(storage.get("stride", 1)),
        right_context_steps=right_context,
        expected_dt_seconds=expected_dt_seconds,
        manifest_windows=windows,
        manifests_enabled=bool(manifests.get("enabled", True)),
        manifests_overwrite=bool(manifests.get("overwrite", True)),
        write_dtype=dtype,
        overwrite_shards=bool(write.get("overwrite_shards", False)),
        save_meta_json=bool(write.get("save_meta_json", True)),
        skip_missing_months=bool(runtime.get("skip_missing_months", True)),
        fail_fast=bool(runtime.get("fail_fast", False)),
        verbose=bool(runtime.get("verbose", True)),
    )


def _load_static_graph(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as graph:
        n_mesh, n_levels = int(graph["N_mesh"]), int(graph["L"])
        zone_mesh = np.asarray(graph["zone_mesh"] if "zone_mesh" in graph.files else graph["zone_id"], dtype=np.int16)
        if zone_mesh.shape != (n_mesh,):
            raise ValueError(f"{path}: zone_mesh must have shape [N_mesh], got {zone_mesh.shape}")
        return {
            "N_mesh": n_mesh,
            "L": n_levels,
            "coord_lon": np.asarray(graph["coord_lon"], dtype=np.float32),
            "coord_lat": np.asarray(graph["coord_lat"], dtype=np.float32),
            "zone_mesh": zone_mesh,
            "levels": _decode_values(graph["levels"]),
            "channel_names": _decode_values(graph["channel_names"]),
            "level_offsets": np.asarray(graph["level_offsets"], dtype=np.int32),
            "mesh_hash": graph["mesh_hash"].item().decode("utf-8") if isinstance(graph["mesh_hash"].item(), (bytes, np.bytes_)) else str(graph["mesh_hash"].item()),
        }


def _validate_artifacts(config: G2ShardConfig, graph: Mapping[str, Any], operators: Mapping[str, np.ndarray], stats: StatsLookup) -> tuple[list[str], list[str], dict[str, list[str]]]:
    source_names = _decode_values(operators["source_names"])
    if list(config.source_roots) != source_names:
        raise ValueError(f"G2 source order must match operators: {source_names}")
    if int(operators["N_mesh"]) != int(graph["N_mesh"]):
        raise ValueError("G2 operators and static graph have different N_mesh values.")
    if not (np.allclose(operators["coord_lon"], graph["coord_lon"]) and np.allclose(operators["coord_lat"], graph["coord_lat"])):
        raise ValueError("G2 operators and static graph refer to different mesh coordinates.")
    channel_names, levels, vars_by_level = build_channel_names(stats.order)
    if channel_names != graph["channel_names"] or levels != graph["levels"]:
        raise ValueError("G2 statistics order does not match the static graph channel contract.")
    return channel_names, levels, vars_by_level


def dry_run_g2_shard_config(config: G2ShardConfig) -> dict[str, Any]:
    """Validate static artifacts and report raw source availability without writing shards."""

    graph = _load_static_graph(config.static_graph_npz)
    operators = load_g2_remapping_operators(config.operators_npz)
    stats = StatsLookup(config.stats_npz)
    channel_names, levels, _ = _validate_artifacts(config, graph, operators, stats)
    report = {
        "static_graph_exists": config.static_graph_npz.exists(),
        "operators_exists": config.operators_npz.exists(),
        "stats_exists": config.stats_npz.exists(),
        "source_roots": {name: {"path": str(path), "exists": path.exists()} for name, path in config.source_roots.items()},
        "output_root": str(config.output_root),
        "N_mesh": graph["N_mesh"],
        "L": graph["L"],
        "channels": channel_names,
        "levels": levels,
        "splits": {name: [split.start_year, split.end_year] for name, split in config.splits.items()},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def _concat_months(parts: list[xr.Dataset]) -> xr.Dataset:
    combined = xr.concat(parts, dim="valid_time").sortby("valid_time")
    time_values = np.asarray(combined["valid_time"].values)
    _, unique_index = np.unique(time_values, return_index=True)
    return combined.isel(valid_time=np.sort(unique_index))


def open_g2_sequence(
    source_roots: Mapping[str, Path],
    months: Sequence[tuple[int, int]],
    start: dt.datetime,
    end_exclusive: dt.datetime,
) -> tuple[dict[str, dict[str, xr.Dataset]], np.ndarray, list[xr.Dataset]]:
    """Open a core month plus right context and retain only common timestamps."""

    opened: list[xr.Dataset] = []
    datasets: dict[str, dict[str, xr.Dataset]] = {}
    start64 = np.datetime64(start, "s")
    end64 = np.datetime64(end_exclusive, "s")
    try:
        for name, root in source_roots.items():
            surface_parts, pressure_parts = [], []
            for year, month in months:
                surface = open_surface_month(root, year, month)
                pressure = open_pressure_month(root, year, month)
                if surface is None or pressure is None:
                    raise FileNotFoundError(f"{name}: missing surface or pressure data for {year}-{month:02d}")
                surface_parts.append(surface)
                pressure_parts.append(pressure)
                opened.extend((surface, pressure))
            surface = _concat_months(surface_parts).sel(valid_time=slice(start64, end64 - np.timedelta64(1, "s")))
            pressure = _concat_months(pressure_parts).sel(valid_time=slice(start64, end64 - np.timedelta64(1, "s")))
            source_times = np.intersect1d(
                np.asarray(surface["valid_time"].values).astype("datetime64[s]"),
                np.asarray(pressure["valid_time"].values).astype("datetime64[s]"),
            )
            if source_times.size == 0:
                raise RuntimeError(f"{name}: no common surface/pressure timestamps")
            datasets[name] = {
                "surface": surface.sel(valid_time=source_times),
                "pressure": pressure.sel(valid_time=source_times),
            }

        common: np.ndarray | None = None
        for parts in datasets.values():
            times = np.asarray(parts["surface"]["valid_time"].values).astype("datetime64[s]")
            common = times if common is None else np.intersect1d(common, times)
        if common is None or common.size == 0:
            raise RuntimeError("No common timestamps across all G2 sources.")
        common = common[(common >= start64) & (common < end64)]
        if common.size == 0:
            raise RuntimeError("No G2 timestamps remain inside the requested shard interval.")
        for parts in datasets.values():
            parts["surface"] = parts["surface"].sel(valid_time=common)
            parts["pressure"] = parts["pressure"].sel(valid_time=common)
        return datasets, common, opened
    except Exception:
        for dataset in opened:
            try:
                dataset.close()
            except Exception:
                pass
        raise


def close_g2_sequence(datasets: Mapping[str, Mapping[str, xr.Dataset]], opened: Sequence[xr.Dataset]) -> None:
    close_g2_month(datasets)
    for dataset in opened:
        try:
            dataset.close()
        except Exception:
            pass


def _validate_dt(times: np.ndarray, expected_dt_seconds: int) -> int:
    seconds = _unix_seconds(times)
    diffs = np.unique(np.diff(seconds))
    if diffs.size == 0:
        raise RuntimeError("Not enough timestamps to infer cadence.")
    if diffs.size != 1:
        raise RuntimeError(f"Non-uniform G2 timestamp cadence: {diffs.tolist()}")
    observed = int(diffs[0])
    if observed != expected_dt_seconds:
        raise RuntimeError(f"Expected {expected_dt_seconds}s cadence, observed {observed}s.")
    return observed


def _core_indices(times: np.ndarray, core_start: dt.datetime, core_end: dt.datetime) -> tuple[int, int]:
    start64, end64 = np.datetime64(core_start, "s"), np.datetime64(core_end, "s")
    index = np.flatnonzero((times >= start64) & (times < end64))
    if index.size == 0:
        raise RuntimeError("Shard interval contains no core-month timestamps.")
    return int(index[0]), int(index[-1] + 1)


def _make_metadata(
    config: G2ShardConfig,
    split: G2Split,
    month_id: str,
    out_path: Path,
    times: np.ndarray,
    core_start: dt.datetime,
    core_end: dt.datetime,
    context_end: dt.datetime,
    graph: Mapping[str, Any],
    channel_names: Sequence[str],
    levels: Sequence[str],
    vars_by_level: Mapping[str, Sequence[str]],
    data_sha256: str,
) -> dict[str, Any]:
    core_start_index, core_end_index = _core_indices(times, core_start, core_end)
    zone_values, zone_counts = np.unique(np.asarray(graph["zone_mesh"]), return_counts=True)
    return {
        "schema_version": config.raw.get("schema_version", "g1_g2_shards_v1"),
        "pipeline": "G1 continuous mesh + G2 bilinear remapping and smooth source blending",
        "normalization": "single train-only G2 statistics space after remapping/blending; tp uses log1p after physical-space blending",
        "split": split.name,
        "month_id": month_id,
        "path": str(out_path),
        "core_start_utc": core_start.isoformat() + "Z",
        "core_end_utc": core_end.isoformat() + "Z",
        "context_end_utc": context_end.isoformat() + "Z",
        "core_start_index": core_start_index,
        "core_end_index": core_end_index,
        "T": int(times.size),
        "C": int(len(channel_names)),
        "N_mesh": int(graph["N_mesh"]),
        "L": int(graph["L"]),
        "dt_seconds": config.expected_dt_seconds,
        "times_unix_first": int(_unix_seconds(times)[0]),
        "times_unix_last": int(_unix_seconds(times)[-1]),
        "tin_max": config.tin_max,
        "tout_max": config.tout_max,
        "right_context_steps": config.right_context_steps,
        "storage_stride": config.stride,
        "dtype": config.write_dtype,
        "levels": list(levels),
        "vars_by_level": {str(key): list(value) for key, value in vars_by_level.items()},
        "channel_names": list(channel_names),
        "mesh_hash": str(graph["mesh_hash"]),
        "static_graph_npz": str(config.static_graph_npz),
        "operators_npz": str(config.operators_npz),
        "stats_npz": str(config.stats_npz),
        "source_roots": {name: str(path) for name, path in config.source_roots.items()},
        "evaluation_region_counts": {str(int(zone)): int(count) for zone, count in zip(zone_values, zone_counts)},
        "data_sha256": data_sha256,
        "created_utc": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }


def build_g2_graph_month_shard(config: G2ShardConfig, split_name: str, year: int, month: int) -> Path | None:
    if split_name not in config.splits:
        raise KeyError(f"Unknown split '{split_name}'. Available: {list(config.splits)}")
    if month not in config.months:
        return None
    split = config.splits[split_name]
    core_start, core_end = _month_start(year, month), _next_month_start(year, month)
    split_start, split_end = _month_start(split.start_year, 1), _month_start(split.end_year + 1, 1)
    if core_start < split_start or core_start >= split_end:
        return None
    context_end = min(core_end + dt.timedelta(seconds=config.right_context_steps * config.expected_dt_seconds), split_end)
    months_needed = _months_overlapping(core_start, context_end)
    month_id = f"{year:04d}-{month:02d}"
    out_dir = config.output_root / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"graph_{month_id}.pt"
    meta_path = out_dir / f"graph_{month_id}.meta.json"
    if out_path.exists() and not config.overwrite_shards:
        if config.verbose:
            print(f"skip {split_name}/{month_id}: shard exists")
        return out_path

    graph = _load_static_graph(config.static_graph_npz)
    operators = load_g2_remapping_operators(config.operators_npz)
    stats = StatsLookup(config.stats_npz)
    channel_names, levels, vars_by_level = _validate_artifacts(config, graph, operators, stats)
    datasets: dict[str, dict[str, xr.Dataset]] = {}
    opened: list[xr.Dataset] = []
    try:
        datasets, common_times, opened = open_g2_sequence(config.source_roots, months_needed, core_start, context_end)
        dt_seconds = _validate_dt(common_times, config.expected_dt_seconds)
        dtype = np.float16 if config.write_dtype == "float16" else np.float32
        values = np.empty((len(common_times), len(channel_names), graph["N_mesh"]), dtype=dtype)
        for channel_index, channel_key in enumerate(stats.order):
            remapped = remap_channel_to_g1(datasets, channel_key, operators)
            values[:, channel_index, :] = stats.ns_by_name(channel_key, remapped).astype(dtype, copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"{split_name}/{month_id}: normalised G2 shard contains non-finite values")
    finally:
        close_g2_sequence(datasets, opened)

    data_sha256 = _sha256_array(values)
    metadata = _make_metadata(
        config, split, month_id, out_path, common_times, core_start, core_end, context_end,
        graph, channel_names, levels, vars_by_level, data_sha256,
    )
    levels_json = json.dumps(levels, ensure_ascii=False)
    vars_json = json.dumps(vars_by_level, ensure_ascii=False, sort_keys=True)
    zone_values, zone_counts = np.unique(np.asarray(graph["zone_mesh"]), return_counts=True)
    shard = {
        "values": torch.from_numpy(values),
        "times_unix": torch.from_numpy(_unix_seconds(common_times)),
        "t0_unix": torch.tensor(int(_unix_seconds(common_times)[0]), dtype=torch.int64),
        "dt_seconds": torch.tensor(dt_seconds, dtype=torch.int32),
        "T": torch.tensor(len(common_times), dtype=torch.int32),
        "core_start_index": torch.tensor(metadata["core_start_index"], dtype=torch.int32),
        "core_end_index": torch.tensor(metadata["core_end_index"], dtype=torch.int32),
        "tin_max": torch.tensor(config.tin_max, dtype=torch.int16),
        "tout_max": torch.tensor(config.tout_max, dtype=torch.int16),
        "right_context_steps": torch.tensor(config.right_context_steps, dtype=torch.int16),
        "storage_stride": torch.tensor(config.stride, dtype=torch.int16),
        "month_id": month_id,
        "split": split.name,
        "N_mesh": torch.tensor(graph["N_mesh"], dtype=torch.int32),
        "L": torch.tensor(graph["L"], dtype=torch.int16),
        "level_offsets": torch.from_numpy(np.asarray(graph["level_offsets"], dtype=np.int32)),
        "levels": levels,
        "vars_by_level": vars_json,
        "channel_names": json.dumps(channel_names, ensure_ascii=False),
        "mesh_hash": graph["mesh_hash"],
        "levels_hash": hashlib.sha256(levels_json.encode("utf-8")).hexdigest(),
        "vars_hash": hashlib.sha256(vars_json.encode("utf-8")).hexdigest(),
        "zone_id_values": torch.from_numpy(zone_values.astype(np.int16)),
        "zone_id_counts": torch.from_numpy(zone_counts.astype(np.int32)),
        "data_sha256": data_sha256,
        "created_utc": metadata["created_utc"],
        "dtype": config.write_dtype,
        "meta": json.dumps(metadata, ensure_ascii=False),
    }
    torch.save(shard, out_path)
    if config.save_meta_json:
        _json_dump(metadata, meta_path)
    if config.verbose:
        print(f"built {split_name}/{month_id}: T={len(common_times)}, C={len(channel_names)}, N={graph['N_mesh']}")
    return out_path


def build_all_g2_shards_from_config(config: G2ShardConfig, splits: Sequence[str] | None = None) -> dict[str, Any]:
    selected = list(splits) if splits is not None else list(config.splits)
    summary: dict[str, Any] = {"done": [], "skipped": [], "failed": [], "output_root": str(config.output_root)}
    for split_name in selected:
        if split_name not in config.splits:
            raise KeyError(f"Unknown split '{split_name}'. Available: {list(config.splits)}")
        split = config.splits[split_name]
        for year in range(split.start_year, split.end_year + 1):
            for month in config.months:
                tag = f"{split_name}/{year:04d}-{month:02d}"
                out_path = config.output_root / split_name / f"graph_{year:04d}-{month:02d}.pt"
                if out_path.exists() and not config.overwrite_shards:
                    summary["skipped"].append(tag)
                    if config.verbose:
                        print(f"skip {tag}: shard exists")
                    continue
                try:
                    result = build_g2_graph_month_shard(config, split_name, year, month)
                    (summary["done"] if result is not None else summary["skipped"]).append(tag)
                except Exception as exc:
                    message = f"{tag}: {type(exc).__name__}: {exc}"
                    summary["failed"].append(message)
                    print(f"failed {message}")
                    if config.fail_fast or not config.skip_missing_months:
                        raise
    print(json.dumps({key: len(value) if isinstance(value, list) else value for key, value in summary.items()}, ensure_ascii=False, indent=2))
    return summary


def _manifest_records(metadata: Mapping[str, Any], window: G2Window, output_root: Path) -> list[dict[str, Any]]:
    max_start_exclusive = int(metadata["T"]) - (window.tin + window.tout) + 1
    stop = min(int(metadata["core_end_index"]), max_start_exclusive)
    start = int(metadata["core_start_index"])
    if stop <= start:
        return []
    shard_path = Path(str(metadata["path"]))
    try:
        shard_path = shard_path.resolve().relative_to(output_root.resolve())
    except ValueError:
        pass
    return [
        {"split": str(metadata["split"]), "month_id": str(metadata["month_id"]), "shard": shard_path.as_posix(), "start": index, "tin": window.tin, "tout": window.tout, "stride": window.stride}
        for index in range(start, stop, window.stride)
    ]


def build_g2_manifests_from_config(config: G2ShardConfig, splits: Sequence[str] | None = None) -> dict[str, Any]:
    if not config.manifests_enabled:
        return {}
    selected = list(splits) if splits is not None else list(config.splits)
    index_dir = config.output_root / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"manifests": {}}
    for split_name in selected:
        metadata_paths = sorted((config.output_root / split_name).glob("graph_*.meta.json"))
        for window in config.manifest_windows:
            out_path = index_dir / f"{split_name}_{window.name}.jsonl"
            summary_path = index_dir / f"{split_name}_{window.name}.summary.json"
            if out_path.exists() and not config.manifests_overwrite:
                continue
            records = []
            per_month: dict[str, int] = {}
            for path in metadata_paths:
                metadata = json.loads(path.read_text(encoding="utf-8"))
                month_records = _manifest_records(metadata, window, config.output_root)
                records.extend(month_records)
                per_month[str(metadata["month_id"])] = len(month_records)
            with out_path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            item = {"split": split_name, "window": window.name, "tin": window.tin, "tout": window.tout, "stride": window.stride, "records": len(records), "months": len(per_month), "per_month": per_month}
            _json_dump(item, summary_path)
            summary["manifests"][f"{split_name}_{window.name}"] = item
            print(f"manifest {out_path.name}: {len(records):,} samples")
    return summary
