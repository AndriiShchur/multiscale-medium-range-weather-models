"""Synthetic regression check for G3 loss-region configuration."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from meteomesh.graph.g3_region_mapping import validate_g3_region_mapping


def main() -> None:
    config = {
        "enabled": True,
        "zone_id_key": "eval_region_id",
        "zones": {"outer": 0, "roi": 1, "subroi": 2},
        "loss_weight": {"outer": 1.0, "roi": 2.0, "subroi": 2.5},
    }
    metadata = {
        "eval_region_id": {
            "0": "outer", "1": "roi_025deg", "2": "subroi_01deg_eval_core"
        }
    }
    region_id = np.array([0, 0, 1, 2], dtype=np.int8)

    with TemporaryDirectory() as directory:
        graph_path = Path(directory) / "graph.npz"
        np.savez(
            graph_path,
            eval_region_id=region_id,
            zone_id=region_id,
            metadata_json=json.dumps(metadata),
        )
        validate_g3_region_mapping(graph_path, 4, config)

        wrong_zones = {**config, "zones": {"outer": 2, "roi": 0, "subroi": 3}}
        try:
            validate_g3_region_mapping(graph_path, 4, wrong_zones)
        except ValueError as error:
            assert "disagree with graph metadata" in str(error)
        else:
            raise AssertionError("Legacy region IDs were accepted.")

        wrong_weights = {**config, "loss_weight": {"outer": 1.0, "ring": 1.0, "roi": 2.0}}
        try:
            validate_g3_region_mapping(graph_path, 4, wrong_weights)
        except ValueError as error:
            assert "no legacy ring" in str(error)
        else:
            raise AssertionError("Legacy ring weight was accepted.")

        np.savez(
            graph_path,
            eval_region_id=region_id,
            zone_id=np.array([0, 0, 2, 1], dtype=np.int8),
            metadata_json=json.dumps(metadata),
        )
        try:
            validate_g3_region_mapping(graph_path, 4, config)
        except ValueError as error:
            assert "must match" in str(error)
        else:
            raise AssertionError("Mismatched graph region arrays were accepted.")

    print("G3 region mapping checks passed.")


if __name__ == "__main__":
    main()
