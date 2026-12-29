"""Lightning module for deterministic G3 metric-aware training."""

from __future__ import annotations

from typing import Literal

import pytorch_lightning as pl
import torch
import torch.nn as nn

from meteomesh.models.g3_metric_attention import G3MetricAttentionGraphNet


class G3MetricAttentionWeatherLightning(pl.LightningModule):
    def __init__(
        self,
        *,
        C: int,
        Tin: int,
        Tout: int,
        edge_index_base: torch.Tensor,
        edge_attr_base: torch.Tensor,
        N_mesh: int,
        metric_node_dim: int,
        metric_edge_dim: int = 6,
        metric_edge_hidden_dim: int = 32,
        embed_dim: int = 128,
        blocks: int = 4,
        heads_v: int = 4,
        heads_xy: int = 4,
        attn_drop_xy: float = 0.0,
        static_geo_ch: int = 4,
        static_pos2d_ch: int = 4,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        loss: Literal["mse", "huber"] = "mse",
        include_source_weights: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["edge_index_base", "edge_attr_base"])
        self.net = G3MetricAttentionGraphNet(
            C=C,
            Tin=Tin,
            Tout=Tout,
            edge_index_base=edge_index_base,
            edge_attr_base=edge_attr_base,
            N_mesh=N_mesh,
            metric_node_dim=metric_node_dim,
            metric_edge_dim=metric_edge_dim,
            metric_edge_hidden_dim=metric_edge_hidden_dim,
            static_geo_ch=static_geo_ch,
            static_pos2d_ch=static_pos2d_ch,
            embed_dim=embed_dim,
            blocks=blocks,
            heads_v=heads_v,
            heads_xy=heads_xy,
            attn_drop_xy=attn_drop_xy,
        )
        self.criterion = nn.MSELoss() if loss == "mse" else nn.HuberLoss()
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

    def forward(self, x_tuple):
        return self.net(x_tuple)

    def _step(self, batch, stage: str):
        (x_all, geo, pos2d, metric_static), y_true = batch
        prediction = self.forward((x_all, geo, pos2d, metric_static))
        loss = self.criterion(prediction, y_true)
        self.log(
            f"{stage}_loss",
            loss,
            prog_bar=True,
            on_step=(stage == "train"),
            on_epoch=True,
            batch_size=x_all.shape[0],
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


__all__ = ["G3MetricAttentionWeatherLightning"]
