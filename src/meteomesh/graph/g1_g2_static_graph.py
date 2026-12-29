"""Static graph construction for the continuous G1 mesh and G2 data stream."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


EARTH_RADIUS_KM = 6371.0


def _metadata_path(path: Path) -> str:
    """Keep portable data paths in exported graphs, including builds outside the checkout."""
    for parent in path.parents:
        if parent.name == "data":
            return path.relative_to(parent.parent).as_posix()
    return path.name


def _json_scalar(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    return json.loads(str(value))


def _sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def triangles_to_directed_edges(tris: np.ndarray) -> np.ndarray:
    """Return sorted bidirectional unique edges with shape ``[2, E]``."""

    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    undirected = np.concatenate(
        [tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]], axis=0
    )
    undirected.sort(axis=1)
    undirected = np.unique(undirected, axis=0)
    directed = np.concatenate([undirected, undirected[:, ::-1]], axis=0)
    return directed.T.astype(np.int32, copy=False)


def _haversine_km(lon_a: np.ndarray, lat_a: np.ndarray, lon_b: np.ndarray, lat_b: np.ndarray, radius_km: float) -> np.ndarray:
    lon_a, lat_a, lon_b, lat_b = map(np.radians, (lon_a, lat_a, lon_b, lat_b))
    dlon = (lon_b - lon_a + np.pi) % (2.0 * np.pi) - np.pi
    dlat = lat_b - lat_a
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(dlon / 2.0) ** 2
    return (2.0 * radius_km * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(1e-15, 1.0 - a)))).astype(np.float32)


def _bearing_rad(lon_a: np.ndarray, lat_a: np.ndarray, lon_b: np.ndarray, lat_b: np.ndarray) -> np.ndarray:
    lon_a, lat_a, lon_b, lat_b = map(np.radians, (lon_a, lat_a, lon_b, lat_b))
    dlon = (lon_b - lon_a + np.pi) % (2.0 * np.pi) - np.pi
    y = np.sin(dlon) * np.cos(lat_b)
    x = np.cos(lat_a) * np.sin(lat_b) - np.sin(lat_a) * np.cos(lat_b) * np.cos(dlon)
    return np.arctan2(y, x)


def _pressure_values(levels: list[str]) -> np.ndarray:
    values = []
    for level in levels:
        digits = "".join(ch for ch in str(level) if ch.isdigit())
        values.append(int(digits) if digits else 1000)
    return np.asarray(values, dtype=np.int32)


def _build_vertical_edges(n_mesh: int, levels: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build bidirectional links between the same mesh node at adjacent levels."""

    n_levels = len(levels)
    feature_dim = 1 + max(n_levels - 1, 1) + 1
    if n_levels <= 1:
        return (
            np.zeros((2, 0), dtype=np.int32),
            np.zeros((0, feature_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.int8),
            np.zeros((1,), dtype=np.int32),
        )

    node = np.arange(n_mesh, dtype=np.int32)
    pressure = _pressure_values(levels)
    edge_parts, attr_parts, pair_parts = [], [], []
    ptr = np.zeros(n_levels, dtype=np.int32)
    cursor = 0
    for pair in range(n_levels - 1):
        lower = node + pair * n_mesh
        upper = node + (pair + 1) * n_mesh
        src = np.concatenate([lower, upper])
        dst = np.concatenate([upper, lower])
        edge_parts.append(np.vstack([src, dst]).astype(np.int32))

        onehot = np.zeros(max(n_levels - 1, 1), dtype=np.float32)
        onehot[pair] = 1.0
        delta_p = float(abs(int(pressure[pair]) - int(pressure[pair + 1])))
        forward = np.concatenate([np.ones(n_mesh), -np.ones(n_mesh)]).astype(np.float32)
        attr = np.column_stack(
            [
                np.full(2 * n_mesh, delta_p, dtype=np.float32),
                np.tile(onehot, (2 * n_mesh, 1)),
                forward,
            ]
        )
        attr_parts.append(attr.astype(np.float32))
        pair_parts.append(np.full(2 * n_mesh, pair, dtype=np.int8))
        cursor += 2 * n_mesh
        ptr[pair + 1] = cursor
    return (
        np.concatenate(edge_parts, axis=1),
        np.concatenate(attr_parts, axis=0),
        np.concatenate(pair_parts, axis=0),
        ptr,
    )


def _component_count(n_nodes: int, edge_index: np.ndarray) -> int:
    parent = np.arange(n_nodes, dtype=np.int32)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    for src, dst in edge_index.T:
        a, b = find(int(src)), find(int(dst))
        if a != b:
            parent[b] = a
    return int(np.unique([find(i) for i in range(n_nodes)]).size)


def build_g1_g2_static_graph(
    *,
    mesh_npz: str | Path,
    static_node_features_npz: str | Path,
    stats_json: str | Path,
    output_npz: str | Path,
    earth_radius_km: float = EARTH_RADIUS_KM,
    require_connected: bool = True,
) -> dict[str, Any]:
    """Create a model-compatible static graph without source-zone assignment."""

    mesh_npz = Path(mesh_npz)
    static_node_features_npz = Path(static_node_features_npz)
    stats_json = Path(stats_json)
    output_npz = Path(output_npz)
    with np.load(mesh_npz, allow_pickle=True) as mesh:
        verts_ll = np.asarray(mesh["verts_ll"], dtype=np.float64)
        tris = np.asarray(mesh["tris"], dtype=np.int64)
        h_target_km = np.asarray(mesh["node_h_target_km"], dtype=np.float32)
        eval_region_id = np.asarray(mesh["eval_region_id"], dtype=np.int8)
        mesh_meta = _json_scalar(mesh["metadata_json"])

    node_lon, node_lat = verts_ll[:, 0], verts_ll[:, 1]
    n_mesh = len(node_lon)
    coordinate_sha256 = _sha256(verts_ll)
    with np.load(static_node_features_npz, allow_pickle=True) as static:
        if int(static["N_mesh"]) != n_mesh:
            raise ValueError("Static node feature N_mesh does not match G1 mesh.")
        if not (np.allclose(static["coord_lon"], node_lon) and np.allclose(static["coord_lat"], node_lat)):
            raise ValueError("Static node coordinates do not match G1 mesh.")
        static_meta = _json_scalar(static["metadata_json"])
        if static_meta.get("mesh_sha256") != coordinate_sha256:
            raise ValueError("Static node feature artifact belongs to a different G1 mesh.")
        required_static_keys = {
            "static_geo_mesh",
            "static_pos2d_mesh",
            "node_sphere_xyz",
            "node_h_target_km",
            "source_weights",
            "water_blend_fraction",
            "zone_id",
            "boundary_band_id",
        }
        missing_static_keys = sorted(required_static_keys.difference(static.files))
        if missing_static_keys:
            raise ValueError(
                "Static node feature artifact is outdated. Re-run notebook 04; missing "
                + ", ".join(missing_static_keys)
            )
        static_geo = np.asarray(static["static_geo_mesh"], dtype=np.float32)
        static_pos2d = np.asarray(static["static_pos2d_mesh"], dtype=np.float32)
        node_sphere_xyz = np.asarray(static["node_sphere_xyz"], dtype=np.float32)
        static_h_target_km = np.asarray(static["node_h_target_km"], dtype=np.float32)
        source_blend_weight = np.asarray(static["source_weights"], dtype=np.float32)
        water_blend_fraction = np.asarray(static["water_blend_fraction"], dtype=np.float32)
        zone_id = np.asarray(static["zone_id"], dtype=np.int8)
        boundary_band_id = np.asarray(static["boundary_band_id"], dtype=np.int8)

    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    levels = [str(item) for item in stats["levels"]]
    vars_by_level = {str(key): [str(item) for item in value] for key, value in stats["vars_by_level"].items()}
    channel_names = [str(item) for item in stats["channel_names"]]
    if static_geo.shape != (n_mesh, 4) or static_pos2d.shape != (n_mesh, 4):
        raise ValueError("Expected node static features with shape [N_mesh, 4].")
    if node_sphere_xyz.shape != (n_mesh, 3):
        raise ValueError("Expected node_sphere_xyz with shape [N_mesh, 3].")
    if source_blend_weight.shape[0] != n_mesh or source_blend_weight.ndim != 2:
        raise ValueError("Expected source_weights with shape [N_mesh, n_sources].")
    if zone_id.shape != (n_mesh,) or boundary_band_id.shape != (n_mesh,):
        raise ValueError("Expected zone_id and boundary_band_id with shape [N_mesh].")
    if static_h_target_km.shape != (n_mesh,) or not np.allclose(static_h_target_km, h_target_km):
        raise ValueError("Static node h_target_km does not match the G1 mesh.")
    if not (np.isfinite(static_geo).all() and np.isfinite(static_pos2d).all() and np.isfinite(node_sphere_xyz).all()):
        raise ValueError("Static node features contain non-finite values.")

    edge_index_base = triangles_to_directed_edges(tris)
    components = _component_count(n_mesh, edge_index_base)
    if require_connected and components != 1:
        raise RuntimeError(f"G1 mesh graph has {components} connected components.")
    src, dst = edge_index_base
    distance_km = _haversine_km(node_lon[src], node_lat[src], node_lon[dst], node_lat[dst], earth_radius_km)
    bearing = _bearing_rad(node_lon[src], node_lat[src], node_lon[dst], node_lat[dst])
    h_ratio = h_target_km[dst] / np.maximum(h_target_km[src], 1e-6)
    log_distance = np.log1p(distance_km)
    cross_scale_flag = (boundary_band_id[src] != boundary_band_id[dst]).astype(np.float32)
    base_edge_attr = np.column_stack(
        [distance_km, np.sin(bearing), np.cos(bearing), h_ratio, log_distance, cross_scale_flag]
    ).astype(np.float32)

    n_levels = len(levels)
    level_offsets = np.arange(n_levels, dtype=np.int32) * n_mesh
    node2mesh = np.tile(np.arange(n_mesh, dtype=np.int32), n_levels)
    node2level = np.repeat(np.arange(n_levels, dtype=np.int8), n_mesh)
    edge_index_horiz = np.concatenate([edge_index_base + offset for offset in level_offsets], axis=1).astype(np.int32)
    edge_attr_horiz = np.concatenate([base_edge_attr] * n_levels, axis=0).astype(np.float32)
    edge_level = np.repeat(np.arange(n_levels, dtype=np.int16), edge_index_base.shape[1])
    horiz_edge_ptr = np.arange(n_levels + 1, dtype=np.int32) * edge_index_base.shape[1]
    edge_index_vert, edge_attr_vert, edge_pair_code, vert_edge_ptr = _build_vertical_edges(n_mesh, levels)

    graph_hash = _sha256(edge_index_base, edge_index_horiz, edge_index_vert, node2mesh, node2level)
    metadata = {
        "schema_version": "g1_g2_static_graph_v2",
        "description": "Static graph for continuous G1 geometry and seam-free G2 data mapping; no hard data-source zone assignment.",
        "mesh_npz": _metadata_path(mesh_npz),
        "static_node_features_npz": _metadata_path(static_node_features_npz),
        "stats_json": _metadata_path(stats_json),
        "mesh_coordinate_sha256": coordinate_sha256,
        "graph_sha256": graph_hash,
        "mesh_name": mesh_meta.get("name"),
        "levels": levels,
        "vars_by_level": vars_by_level,
        "channel_names": channel_names,
        "node_static_tensors": [
            "static_geo_mesh",
            "static_pos2d_mesh",
            "node_sphere_xyz",
            "node_h_target_km",
            "eval_region_id",
            "zone_id",
            "boundary_band_id",
            "source_weights",
            "water_blend_fraction",
        ],
        "edge_attr_horiz_names": [
            "distance_km",
            "bearing_sin",
            "bearing_cos",
            "h_ratio",
            "log_distance",
            "cross_scale_flag",
        ],
        "edge_attr_vert_names": ["delta_pressure_hpa", "adjacent_level_pair_onehot", "vertical_direction"],
        "eval_region_id": mesh_meta.get("eval_region_id"),
        "zone_id_semantics": static_meta.get("zone_id_semantics"),
        "boundary_band_id": static_meta.get("boundary_band_id"),
        "cross_scale_flag_semantics": "1 when the directed base edge crosses G1 sizing/boundary bands; it does not denote a meteorological source transition.",
        "source_blending": static_meta.get("source_hierarchy"),
    }
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        schema_version=np.bytes_("g1_g2_static_graph_v2"),
        N_mesh=np.int32(n_mesh),
        L=np.int32(n_levels),
        levels=np.asarray(levels, dtype=object),
        vars_by_level=np.asarray(json.dumps(vars_by_level, sort_keys=True), dtype=object),
        channel_names=np.asarray(channel_names, dtype=object),
        level_offsets=level_offsets,
        node2mesh=node2mesh,
        node2level=node2level,
        coord_lon=node_lon.astype(np.float32),
        coord_lat=node_lat.astype(np.float32),
        eval_region_id=eval_region_id,
        zone_id=zone_id,
        zone_mesh=zone_id,
        boundary_band_id=boundary_band_id,
        node_h_target_km=h_target_km,
        source_blend_weight=source_blend_weight,
        source_weights=source_blend_weight,
        water_blend_fraction=water_blend_fraction,
        node_sphere_xyz=node_sphere_xyz,
        edge_index_base=edge_index_base,
        edge_attr_base=base_edge_attr,
        edge_index_horiz=edge_index_horiz,
        edge_attr_horiz=edge_attr_horiz,
        edge_level=edge_level,
        horiz_edge_ptr=horiz_edge_ptr,
        edge_index_vert=edge_index_vert,
        edge_attr_vert=edge_attr_vert,
        edge_pair_code=edge_pair_code,
        vert_edge_ptr=vert_edge_ptr,
        static_geo_mesh=static_geo,
        static_pos2d_mesh=static_pos2d,
        mesh_hash=np.bytes_(graph_hash),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False), dtype=object),
        meta=np.asarray(json.dumps(metadata, ensure_ascii=False), dtype=object),
    )
    return validate_g1_g2_static_graph(output_npz, require_connected=require_connected)


def validate_g1_g2_static_graph(path: str | Path, *, require_connected: bool = True) -> dict[str, Any]:
    """Validate structural and numerical invariants of a G1/G2 static graph."""

    with np.load(Path(path), allow_pickle=True) as graph:
        n_mesh, n_levels = int(graph["N_mesh"]), int(graph["L"])
        edge_base = np.asarray(graph["edge_index_base"], dtype=np.int64)
        edge_horiz = np.asarray(graph["edge_index_horiz"], dtype=np.int64)
        edge_vert = np.asarray(graph["edge_index_vert"], dtype=np.int64)
        static_geo = np.asarray(graph["static_geo_mesh"], dtype=np.float32)
        static_pos = np.asarray(graph["static_pos2d_mesh"], dtype=np.float32)
        sphere_xyz = np.asarray(graph["node_sphere_xyz"], dtype=np.float32)
        boundary_band_id = np.asarray(graph["boundary_band_id"], dtype=np.int8)
        edge_attr_base = np.asarray(graph["edge_attr_base"], dtype=np.float32)
        components = _component_count(n_mesh, edge_base)
        summary = {
            "path": str(path),
            "N_mesh": n_mesh,
            "L": n_levels,
            "E_base_directed": int(edge_base.shape[1]),
            "E_horiz": int(edge_horiz.shape[1]),
            "E_vert": int(edge_vert.shape[1]),
            "components": components,
            "base_indices_in_range": bool(edge_base.size and edge_base.min() >= 0 and edge_base.max() < n_mesh),
            "horizontal_indices_in_range": bool(edge_horiz.size and edge_horiz.min() >= 0 and edge_horiz.max() < n_mesh * n_levels),
            "vertical_indices_in_range": bool(edge_vert.size == 0 or (edge_vert.min() >= 0 and edge_vert.max() < n_mesh * n_levels)),
            "static_geo_shape": tuple(static_geo.shape),
            "static_pos2d_shape": tuple(static_pos.shape),
            "sphere_xyz_shape": tuple(sphere_xyz.shape),
            "edge_attr_base_shape": tuple(edge_attr_base.shape),
            "static_features_finite": bool(np.isfinite(static_geo).all() and np.isfinite(static_pos).all() and np.isfinite(sphere_xyz).all()),
            "sphere_xyz_unit_norm": bool(np.allclose(np.linalg.norm(sphere_xyz, axis=1), 1.0, atol=1e-5)),
            "boundary_band_shape": bool(boundary_band_id.shape == (n_mesh,)),
            "edge_attr_shape": bool(edge_attr_base.shape == (edge_base.shape[1], 6)),
        }
    if require_connected and summary["components"] != 1:
        raise RuntimeError(f"Static graph has {summary['components']} connected components.")
    if not all(summary[key] for key in (
        "base_indices_in_range",
        "horizontal_indices_in_range",
        "vertical_indices_in_range",
        "static_features_finite",
        "sphere_xyz_unit_norm",
        "boundary_band_shape",
        "edge_attr_shape",
    )):
        raise RuntimeError(f"Static graph validation failed: {summary}")
    return summary
