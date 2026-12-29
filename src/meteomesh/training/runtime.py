"""Shared runtime helpers retained for G3; no legacy model builders."""
from __future__ import annotations
import copy
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import yaml

def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg

def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

def resolve_project_root(cfg: Dict[str, Any], config_path: Path) -> Path:
    project_root = cfg.get("project", {}).get("root", ".")
    root = Path(project_root)
    if not root.is_absolute():
        # Resolve relative to current working directory, which is expected to be repo root.
        root = Path.cwd() / root
    return root.resolve()

def rpath(project_root: Path, value: str | Path | None) -> Optional[Path]:
    if value is None:
        return None
    p = Path(value)
    return p if p.is_absolute() else (project_root / p).resolve()

def set_global_seed(seed: int) -> None:
    import pytorch_lightning as pl

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Keep Lightning's worker seeding consistent with the same seed.
    pl.seed_everything(seed, workers=True)

def configure_torch_runtime(cfg: Dict[str, Any]) -> None:
    runtime = cfg.get("runtime", {})
    torch_cfg = runtime.get("torch", {})

    allow_tf32 = bool(torch_cfg.get("allow_tf32", True))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32

    matmul_precision = torch_cfg.get("float32_matmul_precision", "high")
    if matmul_precision is not None:
        torch.set_float32_matmul_precision(str(matmul_precision))

    sanity_print = torch_cfg.get("gat_sanity_print", None)
    if sanity_print is not None:
        os.environ["GAT_SANITY_PRINT"] = "1" if bool(sanity_print) else "0"

def _strip_known_prefixes(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key

def _normalise_lightning_key(key: str) -> str:
    """Normalise keys from compiled/non-compiled Lightning checkpoints.

    The deterministic Lightning module stores the backbone under ``net``.
    The helper keeps that namespace because we load into the Lightning module,
    not directly into the raw backbone.
    """

    key = _strip_known_prefixes(key)
    return key

def load_pretrained_compatible(
    lit_module: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    drop_mismatched_shapes: bool = True,
    drop_decoder_last: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Load a checkpoint into a deterministic Lightning module.

    This is intended for horizon fine-tuning, for example Tout=4 -> Tout=8.
    It keeps all compatible tensors and skips tensors with different shapes.
    The final decoder layer is skipped by default because its output channels
    depend on ``Tout``.
    """

    checkpoint_path = Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    raw_state = ckpt.get("state_dict", ckpt)

    target_state = lit_module.state_dict()
    compatible: Dict[str, torch.Tensor] = {}
    skipped_shape = []
    skipped_decoder = []
    skipped_not_in_target = []

    decoder_last_patterns = (
        "net.decoder.2.",
        "_orig_mod.net.decoder.2.",
        "module.net.decoder.2.",
        "_orig_mod.module.net.decoder.2.",
    )

    for old_key, tensor in raw_state.items():
        if not isinstance(tensor, torch.Tensor):
            continue

        if drop_decoder_last and old_key.startswith(decoder_last_patterns):
            skipped_decoder.append(old_key)
            continue

        new_key = _normalise_lightning_key(old_key)

        if new_key not in target_state:
            skipped_not_in_target.append(old_key)
            continue

        if tuple(tensor.shape) != tuple(target_state[new_key].shape):
            msg = f"{old_key} -> {new_key}: ckpt{tuple(tensor.shape)} != model{tuple(target_state[new_key].shape)}"
            if drop_mismatched_shapes:
                skipped_shape.append(msg)
                continue
            raise RuntimeError(f"Shape mismatch while loading checkpoint: {msg}")

        compatible[new_key] = tensor

    incompatible = lit_module.load_state_dict(compatible, strict=False)

    report = {
        "checkpoint_path": str(checkpoint_path),
        "loaded_tensors": len(compatible),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "skipped_decoder": skipped_decoder,
        "skipped_shape": skipped_shape,
        "skipped_not_in_target_preview": skipped_not_in_target[:50],
        "num_skipped_not_in_target": len(skipped_not_in_target),
    }

    if verbose:
        print("Loaded compatible pretrained checkpoint")
        print(f"  checkpoint: {checkpoint_path}")
        print(f"  tensors loaded: {report['loaded_tensors']}")
        print(f"  skipped decoder tensors: {len(skipped_decoder)}")
        print(f"  skipped shape mismatches: {len(skipped_shape)}")
        print(f"  missing after load: {len(report['missing_keys'])}")
        print(f"  unexpected after load: {len(report['unexpected_keys'])}")

    return report

def read_checkpoint_hparams(checkpoint_path: str | Path) -> Dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    return dict(ckpt.get("hyper_parameters", {}) or {})

def maybe_compile_model(lit: torch.nn.Module, cfg: Dict[str, Any]) -> torch.nn.Module:
    compile_cfg = cfg.get("runtime", {}).get("compile", {})
    if not compile_cfg.get("enabled", False):
        return lit

    mode = compile_cfg.get("mode", None)
    fullgraph = bool(compile_cfg.get("fullgraph", False))
    dynamic = compile_cfg.get("dynamic", None)

    try:
        kwargs = {"fullgraph": fullgraph}
        if mode is not None:
            kwargs["mode"] = mode
        if dynamic is not None:
            kwargs["dynamic"] = bool(dynamic)
        lit = torch.compile(lit, **kwargs)
        print("torch.compile enabled")
    except Exception as exc:
        if compile_cfg.get("fail_on_error", False):
            raise
        print(f"torch.compile skipped: {exc}")

    return lit

def build_callbacks_and_logger(cfg: Dict[str, Any], project_root: Path):
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_lightning.callbacks.progress import TQDMProgressBar
    from pytorch_lightning.loggers import CSVLogger

    logging = cfg.get("logging", {})
    callbacks_cfg = cfg.get("callbacks", {})

    save_dir = str(rpath(project_root, logging.get("save_dir", "lightning_logs")))
    run_name = logging.get("run_name", "deterministic_meteomesh")

    logger = CSVLogger(save_dir=save_dir, name=run_name)

    callbacks = []

    ckpt_cfg = callbacks_cfg.get("checkpoint", {})
    if ckpt_cfg.get("enabled", True):
        ckpt_dir = ckpt_cfg.get("dirpath", None)
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(rpath(project_root, ckpt_dir)) if ckpt_dir else None,
                monitor=ckpt_cfg.get("monitor", "val_loss"),
                mode=ckpt_cfg.get("mode", "min"),
                save_top_k=int(ckpt_cfg.get("save_top_k", 3)),
                filename=ckpt_cfg.get("filename", "graph-gat-{epoch:02d}-{val_loss:.4f}"),
                save_last=bool(ckpt_cfg.get("save_last", True)),
            )
        )

    es_cfg = callbacks_cfg.get("early_stopping", {})
    if es_cfg.get("enabled", True):
        callbacks.append(
            EarlyStopping(
                monitor=es_cfg.get("monitor", "val_loss"),
                patience=int(es_cfg.get("patience", 8)),
                mode=es_cfg.get("mode", "min"),
            )
        )

    pbar_cfg = callbacks_cfg.get("progress_bar", {})
    if pbar_cfg.get("enabled", True):
        callbacks.append(TQDMProgressBar(refresh_rate=int(pbar_cfg.get("refresh_rate", 10))))

    return logger, callbacks

def build_trainer(cfg: Dict[str, Any], project_root: Path, logger, callbacks):
    import pytorch_lightning as pl

    runtime = cfg.get("runtime", {})
    trainer_cfg = cfg.get("trainer", {})

    accelerator = trainer_cfg.get("accelerator", "auto")
    if accelerator == "auto":
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    return pl.Trainer(
        max_epochs=int(trainer_cfg.get("max_epochs", 50)),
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
