from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def _as_list_of_str(x: Any) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        try:
            obj = json.loads(x)
            if isinstance(obj, list):
                return [str(v) for v in obj]
        except Exception:
            return [x]
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            if isinstance(v, (bytes, np.bytes_)):
                out.append(v.decode("utf-8"))
            else:
                out.append(str(v))
        return out
    return [str(x)]


def _sincos_pos2d_nodes(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Build node-wise [4, N] positional encoding from lat/lon."""
    lat = np.deg2rad(lat_deg.astype(np.float32, copy=False))
    lon = np.deg2rad(lon_deg.astype(np.float32, copy=False))
    lat0 = float(lat.mean())
    lon_adj = lon * np.cos(lat0)
    pos = np.stack([np.sin(lat), np.cos(lat), np.sin(lon_adj), np.cos(lon_adj)], axis=0)
    return pos.astype(np.float32, copy=False)


def _to_2xe(edge_index: np.ndarray, name: str = "edge_index") -> np.ndarray:
    e = np.asarray(edge_index)
    if e.ndim != 2:
        raise ValueError(f"{name} must be rank-2, got shape={e.shape}")
    if e.shape[0] == 2:
        return e.astype(np.int64, copy=False)
    if e.shape[1] == 2:
        return e.T.astype(np.int64, copy=False)
    raise ValueError(f"{name} must have shape [2, E] or [E, 2], got {e.shape}")


def _maybe_tensor(d: np.lib.npyio.NpzFile, key: str, dtype: Optional[np.dtype] = None) -> Optional[torch.Tensor]:
    if key not in d.files:
        return None
    arr = np.asarray(d[key])
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return torch.from_numpy(arr.copy() if not arr.flags.c_contiguous else arr)


def _decode_scalar(value: Any) -> str:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def load_graph_static(npz_path: str | Path) -> Dict[str, Any]:
    """
    Load the static multi-scale graph used by the weather dataloader.

    Expected modern keys include:
      coord_lon, coord_lat, static_geo_mesh, static_pos2d_mesh,
      edge_index_horiz, horiz_edge_ptr, edge_index_vert, level_offsets.

    The function also supports older keys such as edge_index_horiz_base,
    edges_h_src/edges_h_dst, and edges_horiz.
    """
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Static graph not found: {path}")

    d = np.load(path, allow_pickle=True)

    if "N_mesh" in d.files:
        N_mesh = int(np.asarray(d["N_mesh"]).item())
    elif "coord_lon" in d.files:
        N_mesh = int(np.asarray(d["coord_lon"]).shape[0])
    else:
        raise KeyError("Static graph must contain either 'N_mesh' or 'coord_lon'.")

    lon = np.asarray(d["coord_lon"], dtype=np.float32)[:N_mesh]
    lat = np.asarray(d["coord_lat"], dtype=np.float32)[:N_mesh]

    if "static_geo_mesh" not in d.files:
        raise KeyError(f"{path} must contain 'static_geo_mesh'.")
    static_geo = np.asarray(d["static_geo_mesh"], dtype=np.float32)
    if static_geo.shape[0] == N_mesh:
        geo = static_geo.T  # [4, N]
    elif static_geo.shape[-1] == N_mesh:
        geo = static_geo
    else:
        raise ValueError(f"static_geo_mesh shape {static_geo.shape} is incompatible with N_mesh={N_mesh}.")

    if "static_pos2d_mesh" in d.files:
        p = np.asarray(d["static_pos2d_mesh"], dtype=np.float32)
        pos2d = p.T if p.shape[0] == N_mesh else p
    else:
        pos2d = _sincos_pos2d_nodes(lat, lon)
    if pos2d.shape != (4, N_mesh):
        raise ValueError(f"pos2d must have shape [4, N_mesh], got {pos2d.shape}.")

    levels = _as_list_of_str(d["levels"] if "levels" in d.files else ["sfc", "850", "500", "300"])
    L = int(np.asarray(d["L"]).item()) if "L" in d.files else len(levels)
    level_offsets = (
        np.asarray(d["level_offsets"], dtype=np.int64)
        if "level_offsets" in d.files
        else np.arange(L + 1, dtype=np.int64) * N_mesh
    )

    mesh_hash = _decode_scalar(d["mesh_hash"]) if "mesh_hash" in d.files else None

    # Full horizontal graph if available.
    edge_index_horiz = None
    if "edge_index_horiz" in d.files:
        edge_index_horiz = torch.from_numpy(_to_2xe(d["edge_index_horiz"], "edge_index_horiz").copy())

    # Base mesh edge index for legacy model constructors.
    edge_index_base = None
    if "edge_index_horiz_base" in d.files:
        edge_index_base = torch.from_numpy(_to_2xe(d["edge_index_horiz_base"], "edge_index_horiz_base").copy())
    elif "edge_index_base" in d.files:
        edge_index_base = torch.from_numpy(_to_2xe(d["edge_index_base"], "edge_index_base").copy())
    elif edge_index_horiz is not None and "horiz_edge_ptr" in d.files:
        ptr = np.asarray(d["horiz_edge_ptr"], dtype=np.int64)
        if ptr.size >= 2:
            e0 = edge_index_horiz[:, int(ptr[0]) : int(ptr[1])].clone()
            if level_offsets.size > 0 and int(level_offsets[0]) != 0:
                e0 -= int(level_offsets[0])
            if e0.numel() and (int(e0.min()) < 0 or int(e0.max()) >= N_mesh):
                # Some graph files already store base-level edges in full indexing.
                # Keep the full slice available but do not expose an invalid base edge index.
                edge_index_base = None
            else:
                edge_index_base = e0.contiguous()
    elif "edges_h_src" in d.files and "edges_h_dst" in d.files:
        src = torch.from_numpy(np.asarray(d["edges_h_src"], dtype=np.int64))
        dst = torch.from_numpy(np.asarray(d["edges_h_dst"], dtype=np.int64))
        edge_index_base = torch.stack([src, dst], dim=0)
    elif "edges_horiz" in d.files:
        edge_index_base = torch.from_numpy(_to_2xe(d["edges_horiz"], "edges_horiz").copy())

    graph_tensors: Dict[str, torch.Tensor] = {}
    optional_int_keys = [
        "horiz_edge_ptr",
        "edge_level",
        "edge_index_vert",
        "node2mesh",
        "node2level",
        "level_offsets",
        "zone_id",
        "zone_mesh",
    ]
    optional_float_keys = ["edge_attr_horiz"]

    if edge_index_horiz is not None:
        graph_tensors["edge_index_horiz"] = edge_index_horiz
    if edge_index_base is not None:
        graph_tensors["edge_index_base"] = edge_index_base

    for key in optional_int_keys:
        t = _maybe_tensor(d, key, np.int64)
        if t is not None:
            graph_tensors[key] = t
    for key in optional_float_keys:
        t = _maybe_tensor(d, key, np.float32)
        if t is not None:
            graph_tensors[key] = t

    meta = {
        "path": str(path),
        "N_mesh": N_mesh,
        "L": L,
        "levels": levels,
        "level_offsets": level_offsets.astype(np.int64, copy=False),
        "mesh_hash": mesh_hash,
    }

    return {
        "lon": lon,
        "lat": lat,
        "geo": geo.astype(np.float32, copy=False),
        "pos2d": pos2d.astype(np.float32, copy=False),
        "edge_index_base": edge_index_base,
        "edge_index_horiz": edge_index_horiz,
        "graph_tensors": graph_tensors,
        "meta": meta,
    }
