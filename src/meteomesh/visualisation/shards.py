
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch


def _ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_static_graph_for_plot(static_graph_npz: str | Path) -> Dict[str, np.ndarray]:
    z = np.load(static_graph_npz, allow_pickle=True)
    N = int(z["N_mesh"])
    lon = np.asarray(z["coord_lon"], dtype=np.float32)[:N]
    lat = np.asarray(z["coord_lat"], dtype=np.float32)[:N]
    if "zone_mesh" in z.files:
        zone = np.asarray(z["zone_mesh"], dtype=np.int16)
    else:
        zone = np.asarray(z["zone_id"], dtype=np.int16)[:N]
    return {"lon": lon, "lat": lat, "zone": zone}


def _parse_channels(obj: Mapping[str, Any]) -> list[str]:
    ch = obj["channel_names"]
    if isinstance(ch, (bytes, bytearray)):
        ch = ch.decode("utf-8")
    if isinstance(ch, str):
        return list(json.loads(ch))
    return [str(x) for x in ch]


def _subsample(idx: np.ndarray, max_n: int, seed: int = 0) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int32)
    if idx.size <= max_n:
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=max_n, replace=False))


def save_manifest_summary_plots(
    index_dir: str | Path,
    output_dir: str | Path,
) -> Dict[str, Path]:
    import matplotlib.pyplot as plt

    index_dir = Path(index_dir)
    output_dir = _ensure_dir(output_dir)
    out: Dict[str, Path] = {}

    summaries = sorted(index_dir.glob("*.summary.json"))
    if not summaries:
        print(f"No manifest summaries found in {index_dir}")
        return out

    labels = []
    counts = []
    for p in summaries:
        data = json.loads(p.read_text(encoding="utf-8"))
        labels.append(p.stem.replace(".summary", ""))
        counts.append(int(data.get("records", 0)))

    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(labels)), 5))
    ax.bar(labels, counts)
    ax.set_ylabel("Number of samples")
    ax.set_title("Offline sample manifest sizes")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = output_dir / "manifest_sample_counts.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    out["manifest_sample_counts"] = path

    return out


def save_shard_field_map(
    shard_path: str | Path,
    static_graph_npz: str | Path,
    output_dir: str | Path,
    channel: str = "t2m@sfc",
    time_index: Optional[int] = None,
    max_nodes: int = 25000,
    point_size: float = 3.0,
    alpha: float = 0.9,
    seed: int = 0,
) -> Path:
    import matplotlib.pyplot as plt

    output_dir = _ensure_dir(output_dir)
    shard_path = Path(shard_path)
    obj = torch.load(shard_path, map_location="cpu")
    values = obj["values"].detach().cpu().numpy()
    channels = _parse_channels(obj)
    if channel not in channels:
        raise ValueError(f"Channel '{channel}' not found. Available examples: {channels[:10]}")
    ci = channels.index(channel)

    T, C, N = values.shape
    t = T // 2 if time_index is None else int(time_index)
    if not (0 <= t < T):
        raise IndexError(f"time_index out of range: {t}; expected 0..{T-1}")

    static = load_static_graph_for_plot(static_graph_npz)
    lon = static["lon"]
    lat = static["lat"]
    if lon.shape[0] != N:
        raise ValueError(f"N_mesh mismatch: shard={N}, static={lon.shape[0]}")

    idx = _subsample(np.arange(N, dtype=np.int32), max_nodes, seed=seed)
    field = values[t, ci, :].astype(np.float32)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    sc = ax.scatter(lon[idx], lat[idx], c=field[idx], s=point_size, alpha=alpha)
    fig.colorbar(sc, ax=ax, label=f"{channel} (normalised)")
    ax.set_title(f"{channel} | {shard_path.name} | t={t} | nodes={idx.size}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(linewidth=0.3, alpha=0.3)
    fig.tight_layout()

    safe_channel = channel.replace("@", "_")
    path = output_dir / f"field_map_{shard_path.stem}_{safe_channel}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_shard_zone_maps(
    shard_path: str | Path,
    static_graph_npz: str | Path,
    output_dir: str | Path,
    channel: str = "t2m@sfc",
    time_index: Optional[int] = None,
    zone_labels: Optional[Mapping[int, str]] = None,
    max_nodes_per_zone: int = 12000,
    point_size: float = 3.0,
    seed: int = 0,
) -> Dict[str, Path]:
    import matplotlib.pyplot as plt

    output_dir = _ensure_dir(output_dir)
    shard_path = Path(shard_path)
    obj = torch.load(shard_path, map_location="cpu")
    values = obj["values"].detach().cpu().numpy()
    channels = _parse_channels(obj)
    if channel not in channels:
        raise ValueError(f"Channel '{channel}' not found.")
    ci = channels.index(channel)

    T, C, N = values.shape
    t = T // 2 if time_index is None else int(time_index)
    field = values[t, ci, :].astype(np.float32)

    static = load_static_graph_for_plot(static_graph_npz)
    lon, lat, zone = static["lon"], static["lat"], static["zone"]
    if zone_labels is None:
        zone_labels = {
            0: "ROI 0.25°",
            1: "Ring 0.5°",
            2: "Outer 1.0°",
            3: "Sub-ROI 0.1°",
        }

    out: Dict[str, Path] = {}
    for zid in sorted(np.unique(zone).tolist()):
        idx = np.where(zone == zid)[0].astype(np.int32)
        if idx.size == 0:
            continue
        idx_plot = _subsample(idx, max_nodes_per_zone, seed=seed + int(zid))
        label = zone_labels.get(int(zid), f"zone {zid}")

        fig, ax = plt.subplots(figsize=(10, 6))
        sc = ax.scatter(lon[idx_plot], lat[idx_plot], c=field[idx_plot], s=point_size, alpha=0.9)
        fig.colorbar(sc, ax=ax, label=f"{channel} (normalised)")
        ax.set_title(f"{channel} | {label} | {shard_path.name} | t={t} | n={idx_plot.size}")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(linewidth=0.3, alpha=0.3)
        fig.tight_layout()

        safe_label = str(label).replace(" ", "_").replace("°", "deg").replace(".", "p")
        path = output_dir / f"field_map_{shard_path.stem}_{channel.replace('@','_')}_zone{zid}_{safe_label}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        out[f"zone_{zid}"] = path

    return out


def save_channel_stats_plots(
    shard_path: str | Path,
    output_dir: str | Path,
) -> Dict[str, Path]:
    import matplotlib.pyplot as plt
    import pandas as pd

    from meteomesh.preprocessing.shards import channel_stats_dataframe, load_shard_basic

    output_dir = _ensure_dir(output_dir)
    shard = load_shard_basic(shard_path)
    df = channel_stats_dataframe(shard)
    out: Dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(max(10, 0.5 * len(df)), 5))
    ax.bar(df["channel"], df["mean"])
    ax.set_title(f"Channel means | {Path(shard_path).name}")
    ax.set_ylabel("Mean")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = output_dir / f"channel_means_{Path(shard_path).stem}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    out["channel_means"] = path

    fig, ax = plt.subplots(figsize=(max(10, 0.5 * len(df)), 5))
    ax.bar(df["channel"], df["std"])
    ax.set_title(f"Channel stds | {Path(shard_path).name}")
    ax.set_ylabel("Std")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = output_dir / f"channel_stds_{Path(shard_path).stem}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    out["channel_stds"] = path

    csv_path = output_dir / f"channel_stats_{Path(shard_path).stem}.csv"
    df.to_csv(csv_path, index=False)
    out["channel_stats_csv"] = csv_path

    return out


def save_shard_visualisations(
    shard_path: str | Path,
    static_graph_npz: str | Path,
    output_dir: str | Path,
    channel: str = "t2m@sfc",
    time_index: Optional[int] = None,
    max_nodes: int = 25000,
    zone_labels: Optional[Mapping[int, str]] = None,
) -> Dict[str, Any]:
    output_dir = _ensure_dir(output_dir)
    out: Dict[str, Any] = {}
    out["field_map"] = save_shard_field_map(
        shard_path=shard_path,
        static_graph_npz=static_graph_npz,
        output_dir=output_dir,
        channel=channel,
        time_index=time_index,
        max_nodes=max_nodes,
    )
    out["zone_maps"] = save_shard_zone_maps(
        shard_path=shard_path,
        static_graph_npz=static_graph_npz,
        output_dir=output_dir,
        channel=channel,
        time_index=time_index,
        zone_labels=zone_labels,
        max_nodes_per_zone=max(5000, max_nodes // 4),
    )
    out["channel_stats"] = save_channel_stats_plots(shard_path, output_dir)
    return out
