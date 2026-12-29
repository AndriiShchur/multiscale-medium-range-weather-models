"""Training entry point for G3 LACR A1/A3/A4 experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import torch

from meteomesh.graph.g3_region_mapping import validate_g3_region_mapping

from .g3_support import (_normalise_channel_name, _resolve_channel_idx, _stage_name, build_anchor_callbacks_and_logger as build_callbacks_and_logger)
from .runtime import (
    configure_torch_runtime,
    deep_update,
    load_yaml,
    maybe_compile_model,
    read_checkpoint_hparams,
    resolve_project_root,
    rpath,
    set_global_seed,
)
from .deterministic_g3 import build_g3_datamodule
from .g3_support import build_region_gates, build_trainer, get_channel_names


def _load_boundary_band_id(static_graph_path: Path, n_mesh: int) -> torch.Tensor:
    with np.load(static_graph_path, allow_pickle=True) as graph:
        if "boundary_band_id" not in graph.files:
            raise ValueError("G3 LACR requires boundary_band_id. Re-run notebooks 04 and 06.")
        band_id = np.asarray(graph["boundary_band_id"], dtype=np.int64).reshape(-1)
    if band_id.shape != (int(n_mesh),) or band_id.min() < 0:
        raise ValueError("boundary_band_id must have shape [N_mesh] and non-negative values.")
    return torch.from_numpy(band_id.copy())


def _channel_gate_limits(cfg: Mapping[str, Any], dm, static_graph_path: Path) -> torch.Tensor:
    limits_cfg = cfg.get("correction", {}).get("gate_limits", {}) or {}
    values = torch.full((int(dm.C),), float(limits_cfg.get("default", 1.0)), dtype=torch.float32)
    by_channel = limits_cfg.get("by_channel", {}) or {}
    if not by_channel:
        return values
    names = get_channel_names(dm, static_graph_path)
    if not names:
        raise ValueError("Could not determine channel names for correction.gate_limits.by_channel.")
    for requested, limit in by_channel.items():
        index = _resolve_channel_idx(names, str(requested))
        if index is None:
            raise ValueError(f"Gate limit channel {requested!r} does not exist in G3 shards.")
        values[index] = float(limit)
    return values


def _validate_backbone_checkpoint(checkpoint_path: Path, metric_node_dim: int) -> None:
    hparams = read_checkpoint_hparams(checkpoint_path)
    checkpoint_dim = hparams.get("metric_node_dim")
    if checkpoint_dim is None:
        raise ValueError("backbone.deterministic_ckpt is not a G3 deterministic checkpoint (metric_node_dim is missing).")
    if int(checkpoint_dim) != int(metric_node_dim):
        raise ValueError(
            f"G3 checkpoint metric_node_dim={checkpoint_dim}, but the current adapter has {metric_node_dim}. "
            "Keep data.include_source_weights identical across deterministic G3 and G3 LACR."
        )


def _validate_resume_region_weights(checkpoint_path: Path, expected_weight: torch.Tensor) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    stored_weight = next(
        (
            value for key, value in state.items()
            if str(key).removeprefix("_orig_mod.").removeprefix("module.") == "loss_node_weight"
        ),
        None,
    )
    if not isinstance(stored_weight, torch.Tensor) or not torch.equal(
        stored_weight.detach().float().cpu(), expected_weight.detach().float().cpu()
    ):
        raise ValueError(
            f"Resume checkpoint {checkpoint_path} has different G3 region loss weights. "
            "Start a new run or resume a checkpoint trained with this region configuration."
        )


def build_g3_lacr_model(cfg: Mapping[str, Any], dm, static_graph_path: Path, loss_node_weight: torch.Tensor):
    from meteomesh.lightning import (
        G3AnchorOnlyGraphWeatherLightning,
        G3DynamicBandGateAnchorCorrectedGraphWeatherLightning,
        G3StaticGateAnchorCorrectedGraphWeatherLightning,
    )

    if dm.edge_index_base is None or dm.edge_attr_base is None or dm.metric_node_dim is None:
        raise RuntimeError("The G3 data module did not expose metric graph tensors.")
    model_cfg, backbone_cfg, anchor_cfg = cfg.get("model", {}), cfg.get("backbone", {}), cfg.get("anchor", {})
    optim_cfg, correction_cfg, loss_cfg = cfg.get("optim", {}), cfg.get("correction", {}) or {}, cfg.get("loss", {}) or {}
    common = {
        "C": int(dm.C), "Tin": int(dm.Tin), "target_horizon": int(dm.Tout),
        "edge_index_base": dm.edge_index_base, "edge_attr_base": dm.edge_attr_base, "N_mesh": int(dm.N_mesh),
        "metric_node_dim": int(dm.metric_node_dim), "metric_edge_dim": int(model_cfg.get("metric_edge_dim", 6)),
        "metric_edge_hidden_dim": int(model_cfg.get("metric_edge_hidden_dim", 32)), "loss_node_weight": loss_node_weight,
        "backbone_tout": int(backbone_cfg.get("tout", 8)), "embed_dim": int(model_cfg.get("embed_dim", 128)),
        "blocks": int(model_cfg.get("blocks", 4)), "heads_v": int(model_cfg.get("heads_v", 4)),
        "heads_xy": int(model_cfg.get("heads_xy", 4)), "attn_drop_xy": float(model_cfg.get("attn_drop_xy", 0.0)),
        "static_geo_ch": int(model_cfg.get("static_geo_ch", 4)), "static_pos2d_ch": int(model_cfg.get("static_pos2d_ch", 4)),
        "horizons": anchor_cfg.get("horizons", [8, 16, 24, 32, 40]), "step_hours": int(anchor_cfg.get("step_hours", 6)),
        "predict_window": int(anchor_cfg.get("predict_window", 2)), "lead_embedding_dim": int(anchor_cfg.get("lead_embedding_dim", 32)),
        "anchor_hidden_dim": int(anchor_cfg.get("hidden_dim", 192)), "anchor_graph_blocks": int(anchor_cfg.get("graph_blocks", 1)),
        "prediction_mode": str(anchor_cfg.get("prediction_mode", "residual_from_last_input")),
        "freeze_backbone": bool(backbone_cfg.get("freeze_backbone", True)),
    }
    stage = _stage_name(cfg)
    if stage in {"g3_a1", "g3_a1_anchor_only", "a1"}:
        return G3AnchorOnlyGraphWeatherLightning(
            **common, anchor_weight=float(anchor_cfg.get("anchor_weight", 1.0)),
            tendency_weight=float(anchor_cfg.get("tendency_weight", 0.05)),
            lr_anchor=float(optim_cfg.get("lr_anchor", 1e-4)), weight_decay=float(optim_cfg.get("weight_decay", 1e-4)),
        )

    band_id = _load_boundary_band_id(static_graph_path, int(dm.N_mesh))
    band_values = [int(value) for value in correction_cfg.get("band_values", sorted(torch.unique(band_id).tolist()))]
    correction_common = {
        **common, "boundary_band_id": band_id, "band_values": band_values,
        "channel_max_gate": _channel_gate_limits(cfg, dm, static_graph_path),
        "apply_at_horizons": correction_cfg.get("apply_at_horizons", [16, 24, 32, 40]),
        "initial_gate_logit": float(correction_cfg.get("initial_gate_logit", -3.0)),
        "max_gate_by_horizon": correction_cfg.get("max_gate_by_horizon"),
        "detach_between_blocks": bool(correction_cfg.get("detach_between_blocks", True)),
        "freeze_anchor": bool(anchor_cfg.get("freeze_anchor", False)),
        "rollout_weight": float(loss_cfg.get("rollout_weight", 1.0)), "anchor_weight": float(loss_cfg.get("anchor_weight", 0.3)),
        "boundary_weight": float(loss_cfg.get("boundary_weight", 0.2)), "tendency_weight": float(loss_cfg.get("tendency_weight", 0.05)),
        "correction_weight": float(loss_cfg.get("correction_weight", 0.01)), "gate_weight": float(loss_cfg.get("gate_weight", 0.001)),
        "block_weights": loss_cfg.get("block_weights"), "lr_backbone": float(optim_cfg.get("lr_backbone", 1e-5)),
        "lr_anchor": float(optim_cfg.get("lr_anchor", 1e-4)), "lr_gate": float(optim_cfg.get("lr_gate", 3e-4)),
        "weight_decay": float(optim_cfg.get("weight_decay", 1e-4)),
    }
    if stage in {"g3_a3", "g3_a3_static_gate", "a3"}:
        return G3StaticGateAnchorCorrectedGraphWeatherLightning(**correction_common)
    if stage in {"g3_a4", "g3_a4_dynamic_band_gate", "a4"}:
        return G3DynamicBandGateAnchorCorrectedGraphWeatherLightning(
            **correction_common, dynamic_hidden_dim=int(correction_cfg.get("dynamic_hidden_dim", 8)),
            max_dynamic_logit=float(correction_cfg.get("max_dynamic_logit", 2.0)),
        )
    raise ValueError(f"Unknown G3 LACR experiment.stage={stage!r}.")


def _write_report(report_dir: Path, run_name: str, name: str, report: Mapping[str, Any]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{run_name}_{name}_load_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


def train_g3_lacr_from_config(config_path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> None:
    config_path = Path(config_path).resolve()
    cfg = load_yaml(config_path)
    if overrides:
        cfg = deep_update(cfg, overrides)
    project_root = resolve_project_root(cfg, config_path)
    set_global_seed(int(cfg.get("runtime", {}).get("seed", 42)))
    configure_torch_runtime(cfg)
    dm = build_g3_datamodule(cfg, project_root)
    dm.setup("fit")
    static_graph_path = rpath(project_root, cfg["data"]["static_graph_npz"])
    validate_g3_region_mapping(static_graph_path, int(dm.N_mesh), cfg.get("regions", {}))
    _, loss_node_weight = build_region_gates(static_graph_path, int(dm.N_mesh), cfg.get("regions", {}))
    print("G3 LACR DataModule ready")
    print(f"  train_samples: {dm.train_samples}; val_samples: {dm.val_samples}")
    print(f"  N_mesh={dm.N_mesh}, C={dm.C}, Tin={dm.Tin}, Tout={dm.Tout}, metric_node_dim={dm.metric_node_dim}")
    model = build_g3_lacr_model(cfg, dm, static_graph_path, loss_node_weight)
    print(f"G3 LACR stage: {_stage_name(cfg)}; model: {model.__class__.__name__}")
    if hasattr(model, "correction_gate"):
        print(f"Correction gate: {model.correction_gate.__class__.__name__} (physical boundary bands only)")

    backbone_path = rpath(project_root, cfg.get("backbone", {}).get("deterministic_ckpt"))
    if not backbone_path or not backbone_path.exists():
        raise FileNotFoundError(f"G3 deterministic backbone checkpoint not found: {backbone_path}")
    _validate_backbone_checkpoint(backbone_path, int(dm.metric_node_dim))
    run_name = str(cfg.get("logging", {}).get("run_name", "g3_lacr"))
    report_dir = rpath(project_root, cfg.get("logging", {}).get("report_dir", "outputs/training_logs"))
    _write_report(report_dir, run_name, "backbone", model.load_backbone_checkpoint(str(backbone_path)))

    anchor_path = cfg.get("anchor", {}).get("pretrained_ckpt")
    if _stage_name(cfg) not in {"g3_a1", "g3_a1_anchor_only", "a1"} and not anchor_path:
        raise ValueError("G3 A3/A4 require a newly trained A1 checkpoint via anchor.pretrained_ckpt or --anchor.")
    if anchor_path:
        anchor_path = rpath(project_root, anchor_path)
        if not anchor_path.exists():
            raise FileNotFoundError(f"G3 anchor checkpoint not found: {anchor_path}")
        _write_report(report_dir, run_name, "anchor", model.load_anchor_checkpoint(str(anchor_path)))
    gate_path = cfg.get("correction", {}).get("pretrained_gate_ckpt")
    if gate_path and hasattr(model, "load_gate_checkpoint"):
        gate_path = rpath(project_root, gate_path)
        if not gate_path.exists():
            raise FileNotFoundError(f"G3 gate checkpoint not found: {gate_path}")
        _write_report(report_dir, run_name, "gate", model.load_gate_checkpoint(str(gate_path)))

    model = maybe_compile_model(model, cfg)
    logger, callbacks = build_callbacks_and_logger(cfg, project_root)
    trainer = build_trainer(cfg, logger, callbacks)
    resume = cfg.get("resume", {}).get("ckpt_path")
    resume_path = rpath(project_root, resume) if resume else None
    if resume_path is not None:
        _validate_resume_region_weights(resume_path, loss_node_weight)
    trainer.fit(model, datamodule=dm, ckpt_path=str(resume_path) if resume_path else None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train G3 LACR anchor/static/dynamic correction experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--backbone")
    parser.add_argument("--anchor")
    parser.add_argument("--gate")
    parser.add_argument("--run-name")
    parser.add_argument("--max-epochs", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: Dict[str, Any] = {}
    if args.resume:
        overrides.setdefault("resume", {})["ckpt_path"] = args.resume
    if args.backbone:
        overrides.setdefault("backbone", {})["deterministic_ckpt"] = args.backbone
    if args.anchor:
        overrides.setdefault("anchor", {})["pretrained_ckpt"] = args.anchor
    if args.gate:
        overrides.setdefault("correction", {})["pretrained_gate_ckpt"] = args.gate
    if args.run_name:
        overrides.setdefault("logging", {})["run_name"] = args.run_name
    if args.max_epochs is not None:
        overrides.setdefault("trainer", {})["max_epochs"] = args.max_epochs
    train_g3_lacr_from_config(args.config, overrides)


if __name__ == "__main__":
    main()
