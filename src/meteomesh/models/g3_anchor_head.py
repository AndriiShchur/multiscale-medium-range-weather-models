"""Metric-aware direct lead-time anchor head used by the G3 LACR variants."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .g3_metric_attention import MetricGraphAxialGATBlock


class MetricLeadTimeAnchorHead(nn.Module):
    """Predict direct boundary anchors from the initial G3 latent state."""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_channels: int,
        edge_index_base: torch.Tensor,
        edge_attr_base: torch.Tensor,
        n_mesh: int,
        lead_dim: int = 32,
        hidden_dim: int = 192,
        predict_window: int = 2,
        graph_blocks: int = 1,
        heads_v: int = 4,
        heads_xy: int = 4,
        edge_hidden_dim: int = 32,
        attn_drop_xy: float = 0.0,
        prediction_mode: str = "residual_from_last_input",
        max_lead_hours: float = 240.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_channels = int(num_channels)
        self.n_mesh = int(n_mesh)
        self.predict_window = int(predict_window)
        self.prediction_mode = str(prediction_mode)
        self.max_lead_hours = float(max_lead_hours)
        if self.predict_window < 1:
            raise ValueError("predict_window must be >= 1")
        if self.prediction_mode not in {"residual_from_last_input", "direct_state"}:
            raise ValueError("prediction_mode must be 'residual_from_last_input' or 'direct_state'.")
        if edge_attr_base.shape != (edge_index_base.shape[1], 6):
            raise ValueError("G3 anchor head requires edge_attr_base with shape [E, 6].")

        self._set_graph(edge_index_base, edge_attr_base)
        self.lead_mlp = nn.Sequential(nn.Linear(1, int(lead_dim)), nn.SiLU(), nn.Linear(int(lead_dim), int(lead_dim)))
        self.lead_conditioner = nn.Linear(int(lead_dim), 2 * self.embed_dim)
        self.norm = nn.GroupNorm(num_groups=math.gcd(8, self.embed_dim), num_channels=self.embed_dim)
        self.anchor_blocks = nn.ModuleList([
            MetricGraphAxialGATBlock(
                self.embed_dim,
                heads_v=int(heads_v),
                heads_xy=int(heads_xy),
                edge_dim=6,
                edge_hidden_dim=int(edge_hidden_dim),
                attn_drop_xy=float(attn_drop_xy),
            )
            for _ in range(int(graph_blocks))
        ])
        self.decoder = nn.Sequential(
            nn.Conv2d(self.embed_dim, int(hidden_dim), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(int(hidden_dim), self.predict_window, kernel_size=1),
        )

    @staticmethod
    def _normalise_edge_features(edge_attr: torch.Tensor) -> torch.Tensor:
        out = edge_attr.float().clone()
        out[:, 3] = torch.log(out[:, 3].clamp_min(1e-6))
        columns = torch.tensor([0, 3, 4], device=out.device)
        values = out.index_select(1, columns)
        out[:, columns] = (values - values.mean(dim=0, keepdim=True)) / values.std(
            dim=0, unbiased=False, keepdim=True
        ).clamp_min(1e-6)
        return out

    def _set_graph(self, edge_index_base: torch.Tensor, edge_attr_base: torch.Tensor) -> None:
        edge_index = edge_index_base.long().contiguous()
        src, dst = edge_index[0], edge_index[1]
        try:
            dst_sorted, order = torch.sort(dst, stable=True)
        except TypeError:  # pragma: no cover
            dst_sorted, order = torch.sort(dst)
        degree = torch.bincount(dst_sorted, minlength=self.n_mesh)
        rowptr = torch.zeros(self.n_mesh + 1, dtype=torch.long, device=degree.device)
        rowptr[1:] = torch.cumsum(degree, dim=0)
        edge_attr = self._normalise_edge_features(edge_attr_base)
        self.register_buffer("edge_src_sorted", src.index_select(0, order).contiguous())
        self.register_buffer("edge_rowptr", rowptr.contiguous())
        self.register_buffer("edge_degree", degree.contiguous())
        self.register_buffer("edge_attr_sorted", edge_attr.index_select(0, order).contiguous())

    def forward(
        self,
        initial_latent: torch.Tensor,
        initial_state: torch.Tensor,
        lead_hours: torch.Tensor | float | int,
    ) -> torch.Tensor:
        if initial_latent.ndim != 4 or initial_state.ndim != 3:
            raise ValueError("G3 anchor inputs must be latent [B,E,C,N] and state [B,C,N].")
        batch, embed, channels, nodes = initial_latent.shape
        if (embed, channels, nodes) != (self.embed_dim, self.num_channels, self.n_mesh):
            raise ValueError("G3 anchor latent shape is incompatible with its configuration.")
        if initial_state.shape != (batch, channels, nodes):
            raise ValueError("G3 anchor initial_state shape is incompatible with its latent state.")
        lead = torch.as_tensor(lead_hours, device=initial_latent.device, dtype=torch.float32)
        if lead.ndim == 0:
            lead = lead.expand(batch)
        if lead.shape != (batch,):
            raise ValueError("lead_hours must be scalar or [B].")
        emb = self.lead_mlp((lead / self.max_lead_hours).view(batch, 1))
        scale, shift = self.lead_conditioner(emb).chunk(2, dim=-1)
        z = self.norm(initial_latent)
        z = z * (1.0 + scale.view(batch, embed, 1, 1)) + shift.view(batch, embed, 1, 1)
        for block in self.anchor_blocks:
            z = block(
                z,
                src_sorted=self.edge_src_sorted,
                rowptr=self.edge_rowptr,
                degree=self.edge_degree,
                edge_attr_sorted=self.edge_attr_sorted,
            )
        anchor = self.decoder(z)
        if self.prediction_mode == "residual_from_last_input":
            anchor = anchor + initial_state.unsqueeze(1).to(dtype=anchor.dtype)
        return anchor


__all__ = ["MetricLeadTimeAnchorHead"]
