"""Training entry point for the isolated deterministic G3 experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .runtime import (
    build_callbacks_and_logger,
    build_trainer,
    configure_torch_runtime,
    deep_update,
    load_pretrained_compatible,
    load_yaml,
    maybe_compile_model,
    read_checkpoint_hparams,
    resolve_project_root,
    rpath,
    set_global_seed,
)


def build_g3_datamodule(cfg: Dict[str, Any], project_root: Path):
    from meteomesh.data import G3GraphWeatherDataModule

    data = cfg.get("data", {})
    loader = cfg.get("loader", {})
    runtime = cfg.get("runtime", {})
    device = runtime.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return G3GraphWeatherDataModule(
        shards_root=str(rpath(project_root, data.get("shards_root", "data/shards_g1_g2"))),
        static_graph_npz=str(rpath(project_root, data["static_graph_npz"])),
        train_window=data.get("train_window", "tin2_tout4"),
        val_window=data.get("val_window", "tin2_tout4"),
        test_window=data.get("test_window", "tin2_tout40"),
        allowed_months=data.get("allowed_months"),
        include_source_weights=bool(data.get("include_source_weights", False)),
        cuda_prefetch=bool(loader.get("cuda_prefetch", True)),
        dtype_out=loader.get("dtype_out", "float16"),
        shuffle_train=bool(loader.get("shuffle_train", True)),
        shuffle_val=bool(loader.get("shuffle_val", False)),
        batch_size_train=int(loader.get("batch_size_train", 1)),
        batch_size_val=int(loader.get("batch_size_val", 1)),
        batch_size_test=int(loader.get("batch_size_test", 1)),
        num_workers=loader.get("num_workers"),
        pin_memory=bool(loader.get("pin_memory", True)),
        persistent_workers=bool(loader.get("persistent_workers", True)),
        device=str(device),
    )


def _inherit_g3_hparams(cfg: Dict[str, Any], metric_node_dim: int) -> Dict[str, Any]:
    fine = cfg.get("fine_tune", {})
    if not fine.get("enabled", False) or not fine.get("inherit_model_hparams_from_ckpt", True):
        return cfg
    checkpoint = fine.get("pretrained_ckpt")
    if not checkpoint:
        return cfg
    project_root = resolve_project_root(cfg, Path("."))
    hparams = read_checkpoint_hparams(rpath(project_root, checkpoint))
    old_dim = hparams.get("metric_node_dim")
    if old_dim is not None and int(old_dim) != int(metric_node_dim):
        raise ValueError(
            f"G3 checkpoint metric_node_dim={old_dim} differs from this data adapter ({metric_node_dim}). "
            "Keep include_source_weights and all G3 metric-feature choices identical across Tout=4 and Tout=8."
        )
    model_cfg = cfg.setdefault("model", {})
    mapping = (
        "embed_dim", "blocks", "heads_v", "heads_xy", "attn_drop_xy",
        "static_geo_ch", "static_pos2d_ch", "metric_edge_dim", "metric_edge_hidden_dim",
    )
    inherited = {}
    for key in mapping:
        if key in hparams:
            model_cfg[key] = hparams[key]
            inherited[key] = hparams[key]
    if inherited:
        print("Inherited G3 model hyperparameters:")
        print(json.dumps(inherited, indent=2))
    return cfg


def build_g3_model(cfg: Dict[str, Any], dm):
    from meteomesh.lightning import G3MetricAttentionWeatherLightning

    if dm.edge_index_base is None or dm.edge_attr_base is None or dm.metric_node_dim is None:
        raise RuntimeError("G3 data adapter did not expose base edges, edge attributes and metric node features.")
    model_cfg = cfg.get("model", {})
    if bool(model_cfg.get("use_triton", False)):
        raise ValueError("G3 metric attention requires use_triton=false until an edge-bias Triton kernel exists.")
    optim_cfg = cfg.get("optim", {})
    return G3MetricAttentionWeatherLightning(
        C=int(dm.C),
        Tin=int(dm.Tin),
        Tout=int(dm.Tout),
        edge_index_base=dm.edge_index_base,
        edge_attr_base=dm.edge_attr_base,
        N_mesh=int(dm.N_mesh),
        metric_node_dim=int(dm.metric_node_dim),
        metric_edge_dim=int(model_cfg.get("metric_edge_dim", 6)),
        metric_edge_hidden_dim=int(model_cfg.get("metric_edge_hidden_dim", 32)),
        embed_dim=int(model_cfg.get("embed_dim", 128)),
        blocks=int(model_cfg.get("blocks", 4)),
        heads_v=int(model_cfg.get("heads_v", 4)),
        heads_xy=int(model_cfg.get("heads_xy", 4)),
        attn_drop_xy=float(model_cfg.get("attn_drop_xy", 0.0)),
        static_geo_ch=int(model_cfg.get("static_geo_ch", 4)),
        static_pos2d_ch=int(model_cfg.get("static_pos2d_ch", 4)),
        lr=float(optim_cfg.get("lr", 3e-4)),
        weight_decay=float(optim_cfg.get("weight_decay", 1e-4)),
        loss=str(optim_cfg.get("loss", "mse")),
        include_source_weights=bool(cfg.get("data", {}).get("include_source_weights", False)),
    )


def train_g3_from_config(config_path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> None:
    config_path = Path(config_path).resolve()
    cfg = load_yaml(config_path)
    if overrides:
        cfg = deep_update(cfg, overrides)
    project_root = resolve_project_root(cfg, config_path)
    set_global_seed(int(cfg.get("runtime", {}).get("seed", 42)))
    configure_torch_runtime(cfg)

    dm = build_g3_datamodule(cfg, project_root)
    dm.setup("fit")
    cfg = _inherit_g3_hparams(cfg, int(dm.metric_node_dim))
    print("G3 DataModule ready")
    print(f"  train_samples: {dm.train_samples}")
    print(f"  val_samples:   {dm.val_samples}")
    print(f"  train_steps:   {dm.train_steps_per_epoch}")
    print(f"  val_steps:     {dm.val_steps}")
    print(f"  N_mesh={dm.N_mesh}, C={dm.C}, Tin={dm.Tin}, Tout={dm.Tout}")
    print(f"  metric_node_dim={dm.metric_node_dim}, edge_attr_shape={tuple(dm.edge_attr_base.shape)}")
    print(f"  metric node features: {dm.metric_node_feature_names}")

    model = build_g3_model(cfg, dm)
    fine = cfg.get("fine_tune", {})
    if fine.get("enabled", False):
        checkpoint = fine.get("pretrained_ckpt")
        if not checkpoint:
            raise ValueError("fine_tune.enabled=true, but fine_tune.pretrained_ckpt is empty.")
        report = load_pretrained_compatible(
            model,
            rpath(project_root, checkpoint),
            drop_mismatched_shapes=bool(fine.get("drop_mismatched_shapes", True)),
            drop_decoder_last=bool(fine.get("drop_decoder_last", True)),
            verbose=True,
        )
        report_dir = rpath(project_root, cfg.get("logging", {}).get("report_dir", "outputs/training_logs"))
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"{cfg.get('logging', {}).get('run_name', 'g3')}_pretrained_load_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Pretrained load report saved to: {report_path}")

    model = maybe_compile_model(model, cfg)
    logger, callbacks = build_callbacks_and_logger(cfg, project_root)
    trainer = build_trainer(cfg, project_root, logger, callbacks)
    resume = cfg.get("resume", {}).get("ckpt_path")
    trainer.fit(model, datamodule=dm, ckpt_path=str(rpath(project_root, resume)) if resume else None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train deterministic G3 metric-attention MeteoMesh.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--train-window", default=None)
    parser.add_argument("--val-window", default=None)
    parser.add_argument("--batch-size-train", type=int, default=None)
    parser.add_argument("--batch-size-val", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: Dict[str, Any] = {}
    if args.resume:
        overrides.setdefault("resume", {})["ckpt_path"] = args.resume
    if args.pretrained:
        overrides.setdefault("fine_tune", {})["enabled"] = True
        overrides.setdefault("fine_tune", {})["pretrained_ckpt"] = args.pretrained
    if args.run_name:
        overrides.setdefault("logging", {})["run_name"] = args.run_name
    if args.max_epochs is not None:
        overrides.setdefault("trainer", {})["max_epochs"] = args.max_epochs
    if args.train_window:
        overrides.setdefault("data", {})["train_window"] = args.train_window
    if args.val_window:
        overrides.setdefault("data", {})["val_window"] = args.val_window
    if args.batch_size_train is not None:
        overrides.setdefault("loader", {})["batch_size_train"] = args.batch_size_train
    if args.batch_size_val is not None:
        overrides.setdefault("loader", {})["batch_size_val"] = args.batch_size_val
    train_g3_from_config(args.config, overrides=overrides)


if __name__ == "__main__":
    main()
