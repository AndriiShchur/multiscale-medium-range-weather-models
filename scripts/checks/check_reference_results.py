"""Check saved comparison coverage, calibration split, and graph identities."""
from __future__ import annotations
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check(region):
    ukr = region == "ukr"
    folder = ROOT / "outputs/reference" / region / "evaluation_long_term_g3"
    graph = ROOT / ("data/graph/ukr/g1_g2_static_graph_ukr.npz" if ukr else "data/graph/uk/g1_g2_static_graph.npz")
    stats = ROOT / ("data/stats/ukr/stats_g1_g2_ukr_1980_2013.npz" if ukr else "data/stats/uk/stats_g1_g2_1980_2013.npz")
    if not (folder / "g3_long_term_evaluation_manifest.json").is_file():
        folder = ROOT / "outputs/reproduced" / region / "evaluation_long_term_g3"
    if not (folder / "g3_long_term_evaluation_manifest.json").is_file():
        raise SystemExit(f"Missing local outputs for {region}. Run scripts/eval/evaluate_g3.py --region {region} first.")
    manifest = json.loads((folder / "g3_long_term_evaluation_manifest.json").read_text(encoding="utf-8"))
    with np.load(graph, allow_pickle=True) as z, np.load(stats, allow_pickle=True) as normalization:
        mesh_hash = z["mesh_hash"].item()
        mesh_hash = mesh_hash.decode("utf-8") if isinstance(mesh_hash, bytes) else str(mesh_hash)
        nodes = int(z["N_mesh"].item())
        assert mesh_hash == manifest["mesh_hash"]
        assert len(z["channel_names"]) == len(normalization["channel_names"]) == 22
        assert np.array_equal(z["channel_names"], normalization["channel_names"])
        assert np.isfinite(normalization["mean"]).all() and (normalization["std"] > 0).all()
        assert z["edge_attr_base"].shape == (z["edge_index_base"].shape[1], 6)
        assert z["eval_region_id"].shape == z["boundary_band_id"].shape == (nodes,)
        assert set(np.unique(z["eval_region_id"])) == {0, 1, 2}
    assert manifest["calibration_scope"] == "full_validation" and manifest["test_scope"] == "full_test"
    assert manifest["val_batches"] == 14448 and manifest["test_batches"] == 1412
    rows = read_csv(folder / "g3_long_term_all_models_metrics.csv")
    expected_models = {
        "deterministic_g3_metric_attention_rollout40", "lacr_g3_a1_anchor_only",
        "lacr_g3_a2_global_alpha_rollout40", "lacr_g3_a2_channel_anchor_step_region_alpha_rollout40",
        "lacr_g3_a3_static_gate_rollout40", "lacr_g3_a4_dynamic_band_gate_rollout40",
    }
    expected_spaces = {"graph:roi_025deg", "graph:roi_plus_subroi", "graph:subroi_01deg", "grid:subroi_01deg"}
    assert {r["model"] for r in rows} == expected_models
    assert {r["space"] for r in rows} == expected_spaces
    variables = {r["variable"] for r in rows}
    assert len(variables) == 23 and {"tp_raw", "tp_log@sfc", "u10@sfc", "v10@sfc"} <= variables
    expected_anchor_steps = {7, 8, 15, 16, 23, 24, 31, 32, 39, 40}
    keyed = {}
    sample_counts = defaultdict(set)
    coverage = defaultdict(set)
    for row in rows:
        key = (row["model"], row["space"], row["variable"], int(row["step"]))
        assert key not in keyed, f"Duplicate {key}"
        keyed[key] = row
        coverage[key[:3]].add(key[3])
        sample_counts[key[1:]].add(int(row["N"]))
        assert all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in ["MAE", "RMSE"])
        assert int(row["N"]) > 0 and int(row["lead_hours"]) == int(row["step"]) * 6
        assert row["mesh_hash"] == mesh_hash and row["split"] == "test"
        assert row["test_scope"] == "full_test" and row["calibration_scope"] == "full_validation"
    assert len(rows) == 19320
    for model in expected_models:
        steps = expected_anchor_steps if model == "lacr_g3_a1_anchor_only" else set(range(1, 41))
        for space in expected_spaces:
            for variable in variables:
                assert coverage[(model, space, variable)] == steps
    assert all(len(v) == 1 for v in sample_counts.values()), "Model sample counts differ"
    individual_rows = []
    for p in folder.glob("*metrics.csv"):
        if p.name != "g3_long_term_all_models_metrics.csv":
            individual_rows.extend(read_csv(p))
    assert len(individual_rows) == len(rows)
    assert sorted(json.dumps(r, sort_keys=True) for r in individual_rows) == sorted(json.dumps(r, sort_keys=True) for r in rows)
    for filename, expected_count in [
        ("lacr_g3_a2_global_alpha_validation.csv", 1),
        ("lacr_g3_a2_channel_anchor_step_region_alpha_validation.csv", 660),
    ]:
        alpha_rows = read_csv(folder / filename)
        assert len(alpha_rows) == expected_count
        for row in alpha_rows:
            assert row["selection_split"] == "validation" and row["calibration_scope"] == "full_validation"
            assert row["mesh_hash"] == mesh_hash and int(row["validation_batches"]) == 14448
            assert 0 <= float(row["alpha"]) <= 1
    return dict(region=region, nodes=nodes, mesh_hash=mesh_hash, metric_rows=len(rows), models=6, variables=23, spaces=4)


if __name__ == "__main__":
    print(json.dumps(dict(status="PASS", regions=[check("uk"), check("ukr")]), indent=2))
