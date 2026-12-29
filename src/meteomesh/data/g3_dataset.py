"""G3 datasets exposing static metric tensors without evaluation-region leakage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from .dataset import GraphShardDataset


def load_g3_metric_static(
    static_graph_npz: str | Path,
    *,
    include_source_weights: bool = False,
) -> dict[str, Any]:
    """Load and validate G3-only static node and base-edge metric tensors.

    `eval_region_id` and `zone_id` are intentionally excluded. They identify
    evaluation spaces and must not become location labels available to G3.
    """

    path = Path(static_graph_npz)
    with np.load(path, allow_pickle=True) as graph:
        n_mesh = int(graph["N_mesh"])
        required = {
            "node_sphere_xyz",
            "node_h_target_km",
            "boundary_band_id",
            "edge_index_base",
            "edge_attr_base",
        }
        missing = sorted(required.difference(graph.files))
        if missing:
            raise ValueError(
                f"{path} is not a G1/G2 v2 static graph. Re-run notebooks 04 and 06; missing {missing}."
            )
        sphere_xyz = np.asarray(graph["node_sphere_xyz"], dtype=np.float32)
        h_target_km = np.asarray(graph["node_h_target_km"], dtype=np.float32).reshape(-1)
        boundary_band_id = np.asarray(graph["boundary_band_id"], dtype=np.int64).reshape(-1)
        edge_index = np.asarray(graph["edge_index_base"], dtype=np.int64)
        edge_attr = np.asarray(graph["edge_attr_base"], dtype=np.float32)
        source_weights = (
            np.asarray(graph["source_weights"], dtype=np.float32)
            if include_source_weights and "source_weights" in graph.files
            else None
        )

    if sphere_xyz.shape != (n_mesh, 3):
        raise ValueError(f"node_sphere_xyz must have shape [{n_mesh}, 3], got {sphere_xyz.shape}.")
    if h_target_km.shape != (n_mesh,) or np.any(h_target_km <= 0.0):
        raise ValueError("node_h_target_km must be positive and have shape [N_mesh].")
    if boundary_band_id.shape != (n_mesh,) or boundary_band_id.min() < 0 or boundary_band_id.max() > 4:
        raise ValueError("boundary_band_id must contain only the five G1 sizing-band IDs 0..4.")
    if edge_index.shape != (2, edge_attr.shape[0]) or edge_attr.shape[1] != 6:
        raise ValueError("G3 requires edge_index_base [2, E] and edge_attr_base [E, 6].")
    if not (np.isfinite(sphere_xyz).all() and np.isfinite(edge_attr).all()):
        raise ValueError("G3 static metric tensors contain non-finite values.")
    if not np.allclose(np.linalg.norm(sphere_xyz, axis=1), 1.0, atol=1e-5):
        raise ValueError("node_sphere_xyz is not unit-normalised.")

    log_h = np.log(h_target_km)
    log_h = ((log_h - log_h.mean()) / max(float(log_h.std()), 1e-6)).astype(np.float32)
    band_onehot = np.eye(5, dtype=np.float32)[boundary_band_id]
    node_parts = [sphere_xyz, log_h[:, None], band_onehot]
    names = ["sphere_x", "sphere_y", "sphere_z", "log_h_target", *[f"boundary_band_{i}" for i in range(5)]]

    if include_source_weights:
        if source_weights is None or source_weights.shape != (n_mesh, 3):
            raise ValueError("include_source_weights=true requires source_weights with shape [N_mesh, 3].")
        if not np.allclose(source_weights.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("source_weights must sum to one for every G1 node.")
        # The global weight is redundant because all three values sum to one.
        node_parts.append(source_weights[:, 1:])
        names.extend(["source_weight_025deg", "source_weight_01deg"])

    node_metric = np.concatenate(node_parts, axis=1).T.astype(np.float32, copy=False)
    return {
        "node_metric": torch.from_numpy(node_metric.copy()),
        "node_feature_names": names,
        "edge_index_base": torch.from_numpy(edge_index.copy()),
        "edge_attr_base": torch.from_numpy(edge_attr.copy()),
        "include_source_weights": bool(include_source_weights),
    }


class G3GraphShardDataset(GraphShardDataset):
    """Graph shard dataset that adds a fixed G3 metric-static tensor to each batch."""

    def __init__(self, *args: Any, include_source_weights: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        g3 = load_g3_metric_static(
            self.static_graph_npz,
            include_source_weights=bool(include_source_weights),
        )
        if self.edge_index_base is None:
            raise ValueError("The base static graph has no edge_index_base required by G3.")
        if not torch.equal(g3["edge_index_base"].long(), self.edge_index_base.long()):
            raise ValueError("G3 edge_index_base differs from the graph used by the shard dataset.")
        self.metric_static = g3["node_metric"]
        self.metric_node_feature_names = list(g3["node_feature_names"])
        self.edge_attr_base = g3["edge_attr_base"]
        self.include_source_weights = bool(include_source_weights)

    def __getitem__(self, index: int):
        item = super().__getitem__(index)
        if self.return_times or self.return_meta:
            raise ValueError("G3GraphShardDataset does not support return_times or return_meta during training.")
        (x_all, geo, pos2d), y_all = item
        metric_static = self.metric_static.to(dtype=self.dtype_out)
        return (x_all, geo, pos2d, metric_static), y_all


__all__ = ["G3GraphShardDataset", "load_g3_metric_static"]
