"""Validate G3 loss-region configuration against the saved G1/G2 graph."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


_REGION_NAMES = {"outer", "roi", "subroi"}


def _region_name_from_metadata_label(label: Any) -> str:
    """Map a graph-specific evaluation label to the stable loss-region name.

    G1/G2 graphs preserve geographic names in their metadata, for example
    ``roi_025deg`` for the UK graph and ``ukraine_roi_025deg`` for the
    Ukraine graph. Loss configuration is intentionally geographic-name
    independent and always uses the three stable keys ``outer``, ``roi`` and
    ``subroi``.
    """

    normalized = str(label).strip().lower().replace("-", "_")
    if normalized == "outer":
        return "outer"
    if "subroi" in normalized:
        return "subroi"
    if "roi" in normalized:
        return "roi"
    raise ValueError(f"Unsupported eval_region_id metadata label: {label!r}")


def validate_g3_region_mapping(
    static_graph_path: str | Path, n_mesh: int, region_cfg: Mapping[str, Any]
) -> None:
    """Fail before training if loss weights target the wrong evaluation regions."""
    if region_cfg.get("enabled") is not True:
        raise ValueError("G3 LACR requires regions.enabled: true for region-weighted training.")
    if region_cfg.get("zone_id_key") != "eval_region_id":
        raise ValueError("G3 LACR requires regions.zone_id_key: eval_region_id.")

    configured_zones = region_cfg.get("zones", {}) or {}
    configured_weights = region_cfg.get("loss_weight", {}) or {}
    expected_names = _REGION_NAMES
    if set(configured_zones) != expected_names or set(configured_weights) != expected_names:
        raise ValueError(
            "G3 LACR regions.zones and regions.loss_weight must each contain exactly "
            "outer, roi and subroi (no legacy ring)."
        )
    if any(not math.isfinite(float(value)) or float(value) <= 0 for value in configured_weights.values()):
        raise ValueError("G3 LACR region loss weights must be finite and positive.")

    with np.load(static_graph_path, allow_pickle=True) as graph:
        required = {"eval_region_id", "zone_id", "metadata_json"}
        missing = required.difference(graph.files)
        if missing:
            raise ValueError(f"G3 static graph lacks required region metadata: {sorted(missing)}")
        region_id = np.asarray(graph["eval_region_id"]).reshape(-1)
        zone_id = np.asarray(graph["zone_id"]).reshape(-1)
        metadata = json.loads(str(graph["metadata_json"].item()))

    if region_id.shape != (int(n_mesh),) or not np.array_equal(region_id, zone_id):
        raise ValueError("G3 graph eval_region_id and zone_id must match and have N_mesh entries.")
    labels_by_id = metadata.get("eval_region_id")
    if not isinstance(labels_by_id, dict):
        raise ValueError("G3 graph metadata must contain an eval_region_id label mapping.")
    try:
        graph_zones = {
            _region_name_from_metadata_label(label): int(region_id_key)
            for region_id_key, label in labels_by_id.items()
        }
    except (TypeError, ValueError) as exc:
        raise ValueError("G3 graph metadata has unsupported eval_region_id labels.") from exc
    if len(graph_zones) != len(labels_by_id) or set(graph_zones) != expected_names:
        raise ValueError("G3 graph metadata must define exactly outer, roi and subroi evaluation regions.")
    config_zones = {name: int(value) for name, value in configured_zones.items()}
    if config_zones != graph_zones:
        raise ValueError(
            f"G3 region IDs disagree with graph metadata: config={config_zones}, graph={graph_zones}."
        )
    actual_ids = set(np.unique(region_id).tolist())
    if actual_ids != set(graph_zones.values()):
        raise ValueError(
            f"G3 graph region IDs {sorted(actual_ids)} do not contain exactly the configured regions."
        )
