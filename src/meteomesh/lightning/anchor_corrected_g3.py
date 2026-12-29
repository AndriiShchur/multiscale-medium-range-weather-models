"""G3 variants of LACR A1, A3 and A4.

Unlike the legacy LACR modules, these classes use the metric-aware G3
backbone and condition correction gates on physical G1 sizing bands rather
than evaluation-region identifiers.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import pytorch_lightning as pl
import torch
import torch.nn as nn

from meteomesh.models.g3_anchor_head import MetricLeadTimeAnchorHead
from meteomesh.models.g3_correction_gate import DynamicBandAnchorCorrectionGate, StaticBandAnchorCorrectionGate
from meteomesh.models.g3_metric_attention import G3MetricAttentionGraphNet
from meteomesh.models.g3_utils import boundary_indices_for_horizons
from meteomesh.models.g3_utils import _weighted_mean_over_nodes


def _strip_key(key: str, prefixes: Sequence[str]) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def _load_component(
    module: nn.Module,
    checkpoint_path: str,
    *,
    component_prefixes: Sequence[str],
    map_location: str | torch.device,
    expected_loss_node_weight: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    raw_state = checkpoint.get("state_dict", checkpoint)
    if expected_loss_node_weight is not None:
        stored_weight = next(
            (
                value for key, value in raw_state.items()
                if _strip_key(str(key), ("_orig_mod.", "module.")) == "loss_node_weight"
            ),
            None,
        )
        if not isinstance(stored_weight, torch.Tensor) or not torch.equal(
            stored_weight.detach().float().cpu(), expected_loss_node_weight.detach().float().cpu()
        ):
            raise ValueError(
                f"Anchor checkpoint {checkpoint_path} has different region loss weights. "
                "Train A1 with the corrected G3 regions before starting A3/A4."
            )
    target = module.state_dict()
    compatible: Dict[str, torch.Tensor] = {}
    skipped_shape: list[str] = []
    skipped_not_in_target: list[str] = []
    for old_key, value in raw_state.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = _strip_key(str(old_key), ("_orig_mod.", "module."))
        for prefix in component_prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        if key not in target:
            skipped_not_in_target.append(str(old_key))
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            skipped_shape.append(f"{old_key} -> {key}: ckpt{tuple(value.shape)} != model{tuple(target[key].shape)}")
            continue
        compatible[key] = value
    if not compatible:
        raise ValueError(f"No compatible tensors for {module.__class__.__name__} were found in {checkpoint_path}.")
    incompatible = module.load_state_dict(compatible, strict=False)
    return {
        "checkpoint_path": checkpoint_path,
        "num_loaded_tensors": len(compatible),
        "num_missing_after_load": len(incompatible.missing_keys),
        "num_unexpected_after_load": len(incompatible.unexpected_keys),
        "missing_after_load": list(incompatible.missing_keys),
        "unexpected_after_load": list(incompatible.unexpected_keys),
        "skipped_shape": skipped_shape,
        "num_skipped_not_in_target": len(skipped_not_in_target),
        "skipped_not_in_target_preview": skipped_not_in_target[:20],
    }


def _roll_state(x_roll: torch.Tensor, y_seq: torch.Tensor, *, detach: bool) -> torch.Tensor:
    tin, steps = int(x_roll.size(1)), int(y_seq.size(1))
    next_state = y_seq[:, -tin:] if steps >= tin else torch.cat((x_roll[:, steps:], y_seq), dim=1)
    return next_state.detach() if detach else next_state


class _G3AnchorBase(pl.LightningModule):
    def __init__(
        self,
        *,
        C: int,
        Tin: int,
        target_horizon: int,
        edge_index_base: torch.Tensor,
        edge_attr_base: torch.Tensor,
        N_mesh: int,
        metric_node_dim: int,
        metric_edge_dim: int = 6,
        metric_edge_hidden_dim: int = 32,
        loss_node_weight: Optional[torch.Tensor] = None,
        backbone_tout: int = 8,
        embed_dim: int = 128,
        blocks: int = 4,
        heads_v: int = 4,
        heads_xy: int = 4,
        attn_drop_xy: float = 0.0,
        static_geo_ch: int = 4,
        static_pos2d_ch: int = 4,
        horizons: Sequence[int] = (8, 16, 24, 32, 40),
        step_hours: int = 6,
        predict_window: int = 2,
        lead_embedding_dim: int = 32,
        anchor_hidden_dim: int = 192,
        anchor_graph_blocks: int = 1,
        prediction_mode: str = "residual_from_last_input",
        freeze_backbone: bool = True,
        freeze_anchor: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["edge_index_base", "edge_attr_base", "loss_node_weight"])
        self.C, self.Tin, self.target_horizon = int(C), int(Tin), int(target_horizon)
        self.backbone_tout = int(backbone_tout)
        self.horizons = [int(value) for value in horizons]
        self.lead_hours = [int(value) * int(step_hours) for value in self.horizons]
        self.predict_window = int(predict_window)
        self.freeze_backbone, self.freeze_anchor = bool(freeze_backbone), bool(freeze_anchor)
        if self.target_horizon < max(self.horizons):
            raise ValueError("target_horizon must cover every configured anchor horizon.")
        self.boundary_indices = boundary_indices_for_horizons(self.horizons, self.predict_window)
        self.backbone = G3MetricAttentionGraphNet(
            C=self.C, Tin=self.Tin, Tout=self.backbone_tout,
            edge_index_base=edge_index_base, edge_attr_base=edge_attr_base, N_mesh=int(N_mesh),
            metric_node_dim=int(metric_node_dim), metric_edge_dim=int(metric_edge_dim),
            metric_edge_hidden_dim=int(metric_edge_hidden_dim), static_geo_ch=int(static_geo_ch),
            static_pos2d_ch=int(static_pos2d_ch), embed_dim=int(embed_dim), blocks=int(blocks),
            heads_v=int(heads_v), heads_xy=int(heads_xy), attn_drop_xy=float(attn_drop_xy),
        )
        self.anchor_head = MetricLeadTimeAnchorHead(
            embed_dim=int(embed_dim), num_channels=self.C, edge_index_base=edge_index_base,
            edge_attr_base=edge_attr_base, n_mesh=int(N_mesh), lead_dim=int(lead_embedding_dim),
            hidden_dim=int(anchor_hidden_dim), predict_window=self.predict_window,
            graph_blocks=int(anchor_graph_blocks), heads_v=int(heads_v), heads_xy=int(heads_xy),
            edge_hidden_dim=int(metric_edge_hidden_dim), attn_drop_xy=float(attn_drop_xy),
            prediction_mode=prediction_mode, max_lead_hours=max(self.lead_hours),
        )
        if loss_node_weight is None:
            self.loss_node_weight = None
        else:
            self.register_buffer("loss_node_weight", loss_node_weight.detach().float().clone())
        self._apply_freezing()

    def _apply_freezing(self) -> None:
        for module, frozen in ((self.backbone, self.freeze_backbone), (self.anchor_head, self.freeze_anchor)):
            if frozen:
                for parameter in module.parameters():
                    parameter.requires_grad = False
                module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._apply_freezing()
        return self

    def load_backbone_checkpoint(self, checkpoint_path: str, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
        report = _load_component(
            self.backbone, checkpoint_path, component_prefixes=("net.", "backbone."), map_location=map_location
        )
        self._apply_freezing()
        return report

    def load_anchor_checkpoint(self, checkpoint_path: str, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
        report = _load_component(
            self.anchor_head, checkpoint_path, component_prefixes=("anchor_head.",), map_location=map_location,
            expected_loss_node_weight=self.loss_node_weight,
        )
        self._apply_freezing()
        return report

    def _anchors_and_first_chunk(
        self, x_all: torch.Tensor, geo: torch.Tensor, pos2d: torch.Tensor, metric_static: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = (x_all, geo, pos2d, metric_static)
        if self.freeze_backbone:
            with torch.no_grad():
                first_chunk, latent = self.backbone(inputs, return_latent=True)
            first_chunk, latent = first_chunk.detach(), latent.detach()
        else:
            first_chunk, latent = self.backbone(inputs, return_latent=True)
        if self.freeze_anchor:
            with torch.no_grad():
                anchors = [self.anchor_head(latent, x_all[:, -1], lead) for lead in self.lead_hours]
            anchors = [value.detach() for value in anchors]
        else:
            anchors = [self.anchor_head(latent, x_all[:, -1], lead) for lead in self.lead_hours]
        return torch.stack(anchors, dim=1), first_chunk

    def _target_boundaries(self, y_true: torch.Tensor) -> torch.Tensor:
        return torch.stack([y_true[:, indices] for indices in self.boundary_indices], dim=1)


class G3AnchorOnlyGraphWeatherLightning(_G3AnchorBase):
    """G3 A1: direct long-horizon anchors from a frozen G3 Tout=8 backbone."""

    def __init__(self, *, anchor_weight: float = 1.0, tendency_weight: float = 0.05, lr_anchor: float = 1e-4,
                 weight_decay: float = 1e-4, **kwargs) -> None:
        self.anchor_weight, self.tendency_weight = float(anchor_weight), float(tendency_weight)
        self.lr_anchor, self.weight_decay = float(lr_anchor), float(weight_decay)
        super().__init__(freeze_anchor=False, **kwargs)

    def forward(self, x_tuple) -> Dict[str, torch.Tensor]:
        x_all, geo, pos2d, metric_static = x_tuple
        anchors, y_backbone = self._anchors_and_first_chunk(x_all, geo, pos2d, metric_static)
        return {"y_backbone": y_backbone, "anchors": anchors}

    def _losses(self, anchors: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        anchor_loss = _weighted_mean_over_nodes((anchors.float() - targets.float()).square(), self.loss_node_weight)
        if self.predict_window >= 2 and self.tendency_weight > 0:
            tendency_loss = _weighted_mean_over_nodes(
                ((anchors[:, :, -1].float() - anchors[:, :, -2].float()) -
                 (targets[:, :, -1].float() - targets[:, :, -2].float())).square(), self.loss_node_weight,
            )
        else:
            tendency_loss = anchors.new_tensor(0.0)
        return {"loss": self.anchor_weight * anchor_loss + self.tendency_weight * tendency_loss,
                "anchor_loss": anchor_loss, "tendency_loss": tendency_loss}

    def _step(self, batch, stage: str) -> torch.Tensor:
        (x_all, geo, pos2d, metric_static), y_true = batch
        out = self.forward((x_all, geo, pos2d, metric_static))
        losses = self._losses(out["anchors"], self._target_boundaries(y_true))
        batch_size = int(x_all.size(0))
        self.log(f"{stage}_loss", losses["loss"], prog_bar=True, on_step=stage == "train", on_epoch=True, batch_size=batch_size)
        self.log(f"{stage}_anchor_loss", losses["anchor_loss"], on_step=False, on_epoch=True, batch_size=batch_size)
        self.log(f"{stage}_tendency_loss", losses["tendency_loss"], on_step=False, on_epoch=True, batch_size=batch_size)
        return losses["loss"]

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.anchor_head.parameters(), lr=self.lr_anchor, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


class G3StaticGateAnchorCorrectedGraphWeatherLightning(_G3AnchorBase):
    """G3 A3: G3 rollout with a static physical sizing-band correction gate."""

    def __init__(
        self, *, boundary_band_id: torch.Tensor, band_values: Sequence[int], channel_max_gate: Optional[torch.Tensor] = None,
        apply_at_horizons: Sequence[int] = (16, 24, 32, 40), initial_gate_logit: float = -3.0,
        max_gate_by_horizon: Optional[Mapping[int, float]] = None, detach_between_blocks: bool = True,
        rollout_weight: float = 1.0, anchor_weight: float = 0.3, boundary_weight: float = 0.2,
        tendency_weight: float = 0.05, correction_weight: float = 0.01, gate_weight: float = 0.001,
        block_weights: Optional[Sequence[float]] = None, lr_backbone: float = 1e-5, lr_anchor: float = 1e-4,
        lr_gate: float = 3e-4, weight_decay: float = 1e-4, **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.apply_at_horizons = {int(value) for value in apply_at_horizons}
        self.detach_between_blocks = bool(detach_between_blocks)
        self.rollout_weight, self.anchor_weight, self.boundary_weight = map(float, (rollout_weight, anchor_weight, boundary_weight))
        self.tendency_weight, self.correction_weight, self.gate_weight = map(float, (tendency_weight, correction_weight, gate_weight))
        self.lr_backbone, self.lr_anchor, self.lr_gate, self.weight_decay = map(float, (lr_backbone, lr_anchor, lr_gate, weight_decay))
        self.correction_gate = StaticBandAnchorCorrectionGate(
            num_channels=self.C, boundary_band_id=boundary_band_id, horizons=self.horizons, band_values=band_values,
            initial_logit=initial_gate_logit, max_gate_by_horizon=max_gate_by_horizon, channel_max_gate=channel_max_gate,
        )
        weights = torch.ones(len(self.horizons), dtype=torch.float32) if block_weights is None else torch.tensor(block_weights, dtype=torch.float32)
        if weights.numel() != len(self.horizons):
            raise ValueError("block_weights must have one entry per anchor horizon.")
        step_weights = torch.ones(self.target_horizon, dtype=torch.float32)
        for index, value in enumerate(weights.tolist()):
            step_weights[index * self.backbone_tout:min((index + 1) * self.backbone_tout, self.target_horizon)] = value
        self.register_buffer("rollout_step_weight", step_weights)
        self._apply_freezing()

    def load_gate_checkpoint(self, checkpoint_path: str, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
        return _load_component(self.correction_gate, checkpoint_path, component_prefixes=("correction_gate.",), map_location=map_location)

    def _gate(self, block_index: int, raw: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return self.correction_gate(block_index)

    def forward(self, x_tuple) -> Dict[str, torch.Tensor]:
        x_all, geo, pos2d, metric_static = x_tuple
        anchors, first_chunk = self._anchors_and_first_chunk(x_all, geo, pos2d, metric_static)
        state, chunks, raw_boundaries, corrected_boundaries, gates = x_all, [], [], [], []
        completed, block_index = 0, 0
        while completed < self.target_horizon:
            take = min(self.backbone_tout, self.target_horizon - completed)
            chunk = first_chunk[:, :take] if block_index == 0 else self.backbone((state, geo, pos2d, metric_static))[:, :take]
            if take >= self.predict_window and block_index < len(self.horizons):
                raw = chunk[:, -self.predict_window:]
                anchor = anchors[:, block_index].to(device=chunk.device, dtype=chunk.dtype)
                gate = self._gate(block_index, raw, anchor).to(device=chunk.device, dtype=chunk.dtype)
                if gate.size(0) == 1 and raw.size(0) != 1:
                    gate = gate.expand(raw.size(0), -1, -1, -1)
                corrected = raw + gate * (anchor - raw) if self.horizons[block_index] in self.apply_at_horizons else raw
                if self.horizons[block_index] in self.apply_at_horizons:
                    chunk = chunk.clone()
                    chunk[:, -self.predict_window:] = corrected
                raw_boundaries.append(raw)
                corrected_boundaries.append(corrected)
                gates.append(gate if self.horizons[block_index] in self.apply_at_horizons else torch.zeros_like(gate))
            chunks.append(chunk)
            state = _roll_state(state, chunk, detach=self.detach_between_blocks)
            completed += int(chunk.size(1))
            block_index += 1
        return {"y_pred40": torch.cat(chunks, dim=1)[:, :self.target_horizon], "anchors": anchors,
                "raw_boundaries": torch.stack(raw_boundaries, dim=1), "corrected_boundaries": torch.stack(corrected_boundaries, dim=1),
                "gates": torch.stack(gates, dim=1)}

    def _losses(self, out: Dict[str, torch.Tensor], y_true: torch.Tensor) -> Dict[str, torch.Tensor]:
        targets = self._target_boundaries(y_true)
        prediction = out["y_pred40"]
        diff2 = (prediction.float() - y_true[:, :prediction.size(1)].float()).square()
        rollout_loss = _weighted_mean_over_nodes(diff2 * self.rollout_step_weight[:prediction.size(1)].view(1, -1, 1, 1), self.loss_node_weight)
        anchor_loss = _weighted_mean_over_nodes((out["anchors"].float() - targets.float()).square(), self.loss_node_weight)
        boundary_loss = _weighted_mean_over_nodes((out["corrected_boundaries"].float() - targets.float()).square(), self.loss_node_weight)
        if self.predict_window >= 2:
            tendency_loss = _weighted_mean_over_nodes(
                ((out["corrected_boundaries"][:, :, -1].float() - out["corrected_boundaries"][:, :, -2].float()) -
                 (targets[:, :, -1].float() - targets[:, :, -2].float())).square(), self.loss_node_weight,
            )
        else:
            tendency_loss = prediction.new_tensor(0.0)
        correction_loss = _weighted_mean_over_nodes((out["corrected_boundaries"].float() - out["raw_boundaries"].float()).square(), self.loss_node_weight)
        gate_loss = out["gates"].float().mean()
        total = (self.rollout_weight * rollout_loss + self.anchor_weight * anchor_loss + self.boundary_weight * boundary_loss +
                 self.tendency_weight * tendency_loss + self.correction_weight * correction_loss + self.gate_weight * gate_loss)
        return {"loss": total, "rollout_loss": rollout_loss, "anchor_loss": anchor_loss, "boundary_loss": boundary_loss,
                "tendency_loss": tendency_loss, "correction_loss": correction_loss, "gate_loss": gate_loss}

    def _step(self, batch, stage: str) -> torch.Tensor:
        (x_all, geo, pos2d, metric_static), y_true = batch
        out = self.forward((x_all, geo, pos2d, metric_static))
        losses = self._losses(out, y_true[:, :self.target_horizon])
        batch_size = int(x_all.size(0))
        for name, value in losses.items():
            self.log(f"{stage}_{name}", value, prog_bar=name in {"loss", "rollout_loss"}, on_step=stage == "train" and name == "loss", on_epoch=True, batch_size=batch_size)
        return losses["loss"]

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def configure_optimizers(self):
        groups = [{"params": self.correction_gate.parameters(), "lr": self.lr_gate}]
        if not self.freeze_anchor:
            groups.append({"params": self.anchor_head.parameters(), "lr": self.lr_anchor})
        if not self.freeze_backbone:
            groups.append({"params": self.backbone.parameters(), "lr": self.lr_backbone})
        optimizer = torch.optim.AdamW(groups, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


class G3DynamicBandGateAnchorCorrectedGraphWeatherLightning(G3StaticGateAnchorCorrectedGraphWeatherLightning):
    """G3 A4: physical-band prior with dynamic local correction gates."""

    def __init__(self, *, dynamic_hidden_dim: int = 8, max_dynamic_logit: float = 2.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.correction_gate = DynamicBandAnchorCorrectionGate(
            num_channels=self.C, boundary_band_id=kwargs["boundary_band_id"], horizons=self.horizons,
            band_values=kwargs["band_values"], initial_logit=float(kwargs.get("initial_gate_logit", -3.0)),
            max_gate_by_horizon=kwargs.get("max_gate_by_horizon"), channel_max_gate=kwargs.get("channel_max_gate"),
            hidden_dim=int(dynamic_hidden_dim), max_dynamic_logit=float(max_dynamic_logit),
        )

    def _gate(self, block_index: int, raw: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return self.correction_gate(block_index, raw, anchor)


__all__ = [
    "G3AnchorOnlyGraphWeatherLightning",
    "G3StaticGateAnchorCorrectedGraphWeatherLightning",
    "G3DynamicBandGateAnchorCorrectedGraphWeatherLightning",
]
