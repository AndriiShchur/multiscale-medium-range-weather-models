"""Shared channel, region-weight, and logging helpers used by G3."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence
import numpy as np
import torch
from .runtime import rpath

def _stage_name(cfg: Mapping[str, Any]) -> str:
    return str(cfg.get("experiment", {}).get("stage", "a1_anchor_only")).lower().strip()

def _normalise_channel_name(name: str) -> str:
    return str(name).lower().strip().replace("-", "_").replace("/", "_").replace(" ", "")

def _resolve_channel_idx(channel_names: Sequence[str], requested: str) -> Optional[int]:
    key = _normalise_channel_name(requested)
    norm_to_idx = {_normalise_channel_name(name): i for i, name in enumerate(channel_names)}
    if key in norm_to_idx:
        return int(norm_to_idx[key])

    for candidate, idx in norm_to_idx.items():
        base = candidate.split("@", 1)[0]
        level = candidate.split("@", 1)[1] if "@" in candidate else ""
        if key == base or key == level or candidate.endswith("@" + key):
            return int(idx)
    return None

def build_anchor_callbacks_and_logger(cfg: Mapping[str, Any], project_root: Path):
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_lightning.callbacks.progress import TQDMProgressBar
    from pytorch_lightning.loggers import CSVLogger

    logging_cfg = cfg.get("logging", {})
    callbacks_cfg = cfg.get("callbacks", {})

    logger = CSVLogger(
        save_dir=str(rpath(project_root, logging_cfg.get("save_dir", "lightning_logs"))),
        name=str(logging_cfg.get("run_name", "lacr_a1_anchor_only")),
    )

    callbacks = []
    ckpt_cfg = callbacks_cfg.get("checkpoint", {})
    if ckpt_cfg.get("enabled", True):
        ckpt_dir = ckpt_cfg.get("dirpath", None)
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(rpath(project_root, ckpt_dir)) if ckpt_dir else None,
                monitor=ckpt_cfg.get("monitor", "val_anchor_loss"),
                mode=ckpt_cfg.get("mode", "min"),
                save_top_k=int(ckpt_cfg.get("save_top_k", 5)),
                filename=ckpt_cfg.get("filename", "lacr-a1-anchor-{epoch:02d}-{val_anchor_loss:.5f}"),
                save_last=bool(ckpt_cfg.get("save_last", True)),
            )
        )

    es_cfg = callbacks_cfg.get("early_stopping", {})
    if es_cfg.get("enabled", True):
        callbacks.append(
            EarlyStopping(
                monitor=es_cfg.get("monitor", "val_anchor_loss"),
                patience=int(es_cfg.get("patience", 8)),
                mode=es_cfg.get("mode", "min"),
            )
        )

    pbar_cfg = callbacks_cfg.get("progress_bar", {})
    if pbar_cfg.get("enabled", True):
        callbacks.append(TQDMProgressBar(refresh_rate=int(pbar_cfg.get("refresh_rate", 10))))

    return logger, callbacks


def _normalise_name(x: str) -> str:
    return str(x).lower().strip().replace("-", "_").replace("/", "_").replace(" ", "")

def _flatten_var_names(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, (bytes, bytearray, np.bytes_)):
        x = x.decode("utf-8")
    if isinstance(x, str):
        if x.strip().startswith("["):
            try:
                parsed = json.loads(x)
                if isinstance(parsed, list):
                    return [str(v) for v in parsed]
            except Exception:
                pass
        return [x]
    if isinstance(x, dict):
        out: List[str] = []
        for v in x.values():
            out.extend(_flatten_var_names(v))
        return out
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            if isinstance(v, (bytes, bytearray, np.bytes_)):
                out.append(v.decode("utf-8"))
            else:
                out.append(str(v))
        return out
    return []

def get_channel_names(dm, static_graph_path: str | Path) -> List[str]:
    candidates = [
        "channel_names", "channel_order", "channels", "variables", "var_names",
        "all_var_names", "input_vars", "output_vars",
    ]
    for attr in candidates:
        if hasattr(dm, attr):
            names = _flatten_var_names(getattr(dm, attr))
            if len(names) == int(dm.C):
                return names

    path = Path(static_graph_path)
    if path.exists():
        try:
            npz = np.load(path, allow_pickle=True)
            for key in candidates + ["vars_by_level"]:
                if key in npz.files:
                    val = npz[key]
                    if isinstance(val, np.ndarray) and val.shape == ():
                        val = val.item()
                    names = _flatten_var_names(val)
                    if len(names) == int(dm.C):
                        return names
        except Exception as exc:
            print(f"Warning: could not inspect channel names in {path}: {exc}")

    return []

def _zone_to_mesh_level(zone_id: np.ndarray, n_mesh: int) -> Optional[np.ndarray]:
    z = np.asarray(zone_id).reshape(-1)
    if z.shape[0] == n_mesh:
        return z
    if z.shape[0] % n_mesh != 0:
        return None

    repeats = z.shape[0] // n_mesh
    z_a = z.reshape(repeats, n_mesh)
    if np.all(z_a == z_a[0:1, :]):
        return z_a[0]
    z_b = z.reshape(n_mesh, repeats)
    if np.all(z_b == z_b[:, 0:1]):
        return z_b[:, 0]

    # Fallback: majority vote across repeated vertical entries.
    out = np.zeros(n_mesh, dtype=z.dtype)
    for i in range(n_mesh):
        vals, counts = np.unique(z_b[i], return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out

def build_region_gates(static_graph_path: str | Path, n_mesh: int, region_cfg: Mapping[str, Any]):
    residual_gate = torch.ones(n_mesh, dtype=torch.float32)
    loss_node_weight = torch.ones(n_mesh, dtype=torch.float32)

    if not region_cfg.get("enabled", True):
        return residual_gate, loss_node_weight

    path = Path(static_graph_path)
    if not path.exists():
        print(f"Warning: static graph not found: {path}. Using uniform region gates.")
        return residual_gate, loss_node_weight

    try:
        npz = np.load(path, allow_pickle=True)
    except Exception as exc:
        print(f"Warning: could not load {path}: {exc}. Using uniform region gates.")
        return residual_gate, loss_node_weight

    zone_key_candidates = [region_cfg.get("zone_id_key", "zone_id"), "zone_id", "zone", "node_zone", "mesh_zone_id"]
    zone_id = None
    used_key = None
    for key in zone_key_candidates:
        if key in npz.files:
            zone_id = np.asarray(npz[key]).reshape(-1)
            used_key = key
            break
    if zone_id is None:
        print("Warning: no zone_id-like key found. Using uniform region gates.")
        return residual_gate, loss_node_weight

    zone_mesh = _zone_to_mesh_level(zone_id, n_mesh)
    if zone_mesh is None:
        print(f"Warning: zone_id length {len(zone_id)} incompatible with N_mesh={n_mesh}. Using uniform gates.")
        return residual_gate, loss_node_weight

    zones = region_cfg.get("zones", {}) or {}
    residual_values = region_cfg.get("residual_gate", {}) or {}
    loss_values = region_cfg.get("loss_weight", {}) or {}

    default_gate = float(region_cfg.get("default_residual_gate", 1.0))
    default_weight = float(region_cfg.get("default_loss_weight", 1.0))
    residual_gate[:] = default_gate
    loss_node_weight[:] = default_weight

    zone_t = torch.as_tensor(zone_mesh.astype(np.int64), dtype=torch.long)
    for name, value in zones.items():
        zval = int(value)
        if name in residual_values:
            residual_gate[zone_t == zval] = float(residual_values[name])
        if name in loss_values:
            loss_node_weight[zone_t == zval] = float(loss_values[name])

    known_values = {int(value) for value in zones.values()}
    known_mask = torch.zeros_like(zone_t, dtype=torch.bool)
    for value in known_values:
        known_mask |= zone_t == int(value)

    summary = {f"{name}_nodes": int((zone_t == int(value)).sum().item()) for name, value in zones.items()}
    summary.update(
        {
            "zone_key": used_key,
            "unique_zone_ids_in_graph": sorted(int(v) for v in torch.unique(zone_t).tolist()),
            "unknown_zone_nodes": int((~known_mask).sum().item()),
            "residual_gate_min": float(residual_gate.min().item()),
            "residual_gate_max": float(residual_gate.max().item()),
            "loss_weight_min": float(loss_node_weight.min().item()),
            "loss_weight_max": float(loss_node_weight.max().item()),
        }
    )
    print("Region gate summary:")
    print(json.dumps(summary, indent=2))

    return residual_gate, loss_node_weight

def build_trainer(cfg: Mapping[str, Any], logger, callbacks):
    import pytorch_lightning as pl

    trainer_cfg = cfg.get("trainer", {})
    accelerator = trainer_cfg.get("accelerator", "auto")
    if accelerator == "auto":
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    return pl.Trainer(
        max_epochs=int(trainer_cfg.get("max_epochs", 30)),
        accelerator=accelerator,
        devices=trainer_cfg.get("devices", 1),
        precision=trainer_cfg.get("precision", "bf16-mixed"),
        gradient_clip_val=float(trainer_cfg.get("gradient_clip_val", 1.0)),
        accumulate_grad_batches=int(trainer_cfg.get("accumulate_grad_batches", 1)),
        logger=logger,
        callbacks=callbacks,
        enable_model_summary=bool(trainer_cfg.get("enable_model_summary", False)),
        deterministic=trainer_cfg.get("deterministic", None),
        log_every_n_steps=int(trainer_cfg.get("log_every_n_steps", 50)),
        val_check_interval=trainer_cfg.get("val_check_interval", None),
        check_val_every_n_epoch=trainer_cfg.get("check_val_every_n_epoch", 1),
    )
