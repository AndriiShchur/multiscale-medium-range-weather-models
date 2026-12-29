"""G3 metric-aware deterministic graph weather model."""

from __future__ import annotations

import torch
import torch.nn as nn

from meteomesh.attention.metric_graph_gat import MetricGraphGATMixer

from .vertical_attention import EfficientScaledDotProductAttention


class MetricGraphAxialGATBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        *,
        heads_v: int,
        heads_xy: int,
        edge_dim: int,
        edge_hidden_dim: int,
        attn_drop_xy: float,
    ):
        super().__init__()
        self.attn_v = EfficientScaledDotProductAttention(embed_dim, heads_v)
        self.gat = MetricGraphGATMixer(
            embed_dim,
            num_heads=heads_xy,
            edge_dim=edge_dim,
            edge_hidden_dim=edge_hidden_dim,
            attn_drop=attn_drop_xy,
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(embed_dim, 2 * embed_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(2 * embed_dim, embed_dim, kernel_size=1),
        )
        self.norm = nn.GroupNorm(8, embed_dim)

    def forward(
        self,
        f_in: torch.Tensor,
        *,
        src_sorted: torch.Tensor,
        rowptr: torch.Tensor,
        degree: torch.Tensor,
        edge_attr_sorted: torch.Tensor,
    ) -> torch.Tensor:
        batch, embed, channels, nodes = f_in.shape
        vertical = f_in.permute(0, 3, 2, 1).reshape(batch * nodes, channels, embed)
        vertical = self.attn_v(vertical)
        vertical = vertical.reshape(batch, nodes, channels, embed).permute(0, 3, 2, 1)
        graph_in = vertical.permute(0, 2, 3, 1).contiguous()
        graph_out = self.gat(
            graph_in,
            src_sorted=src_sorted,
            rowptr=rowptr,
            degree=degree,
            edge_attr_sorted=edge_attr_sorted,
        )
        residual = vertical + graph_out
        return self.norm(self.ffn(residual) + residual)


class G3MetricAttentionGraphNet(nn.Module):
    """G1/G2 deterministic backbone conditioned on node and edge metric tensors."""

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
        static_geo_ch: int = 4,
        static_pos2d_ch: int = 4,
        embed_dim: int = 128,
        blocks: int = 4,
        heads_v: int = 4,
        heads_xy: int = 4,
        attn_drop_xy: float = 0.0,
    ):
        super().__init__()
        self.C, self.Tin, self.Tout, self.N = int(C), int(Tin), int(Tout), int(N_mesh)
        self.E = int(embed_dim)
        self.metric_node_dim = int(metric_node_dim)
        self.metric_edge_dim = int(metric_edge_dim)
        if edge_index_base.shape[0] != 2 or edge_attr_base.shape != (edge_index_base.shape[1], self.metric_edge_dim):
            raise ValueError("G3 edge_index_base and edge_attr_base shapes are incompatible.")

        self._set_graph(edge_index_base, edge_attr_base)
        self.diffusion_embed = nn.Sequential(
            nn.Linear(1, self.E), nn.ReLU(inplace=True), nn.Linear(self.E, self.E)
        )
        self.temporal_proj = nn.Conv2d(self.Tin, self.E, kernel_size=1)
        self.static_encoder = nn.Sequential(
            nn.Conv2d(int(static_geo_ch + static_pos2d_ch), 64, kernel_size=1),
            nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.Conv2d(64, self.E, kernel_size=1),
            nn.GroupNorm(8, self.E), nn.ReLU(inplace=True),
        )
        self.metric_static_encoder = nn.Sequential(
            nn.Conv2d(self.metric_node_dim, 64, kernel_size=1),
            nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, self.E, kernel_size=1),
            nn.GroupNorm(8, self.E), nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            MetricGraphAxialGATBlock(
                self.E,
                heads_v=heads_v,
                heads_xy=heads_xy,
                edge_dim=self.metric_edge_dim,
                edge_hidden_dim=int(metric_edge_hidden_dim),
                attn_drop_xy=attn_drop_xy,
            )
            for _ in range(int(blocks))
        ])
        self.decoder = nn.Sequential(
            nn.Conv2d(self.E, self.E, kernel_size=1), nn.GELU(), nn.Conv2d(self.E, self.Tout, kernel_size=1)
        )

    @staticmethod
    def _normalise_edge_features(edge_attr: torch.Tensor) -> torch.Tensor:
        """Normalise scale-bearing metrics while preserving directional/binary semantics."""

        edge_attr = edge_attr.float().clone()
        edge_attr[:, 3] = torch.log(edge_attr[:, 3].clamp_min(1e-6))
        continuous = torch.tensor([0, 3, 4], device=edge_attr.device)
        values = edge_attr.index_select(1, continuous)
        mean = values.mean(dim=0, keepdim=True)
        std = values.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        edge_attr[:, continuous] = (values - mean) / std
        return edge_attr

    def _set_graph(self, edge_index_base: torch.Tensor, edge_attr_base: torch.Tensor) -> None:
        edge_index = edge_index_base.long().contiguous()
        src, dst = edge_index[0], edge_index[1]
        try:
            dst_sorted, permutation = torch.sort(dst, stable=True)
        except TypeError:  # pragma: no cover
            dst_sorted, permutation = torch.sort(dst)
        degree = torch.bincount(dst_sorted, minlength=self.N)
        rowptr = torch.zeros(self.N + 1, dtype=torch.long, device=degree.device)
        rowptr[1:] = torch.cumsum(degree, dim=0)
        edge_attr = self._normalise_edge_features(edge_attr_base)
        self.register_buffer("edge_src_sorted", src.index_select(0, permutation).contiguous())
        self.register_buffer("edge_rowptr", rowptr.contiguous())
        self.register_buffer("edge_degree", degree.contiguous())
        self.register_buffer("edge_attr_sorted", edge_attr.index_select(0, permutation).contiguous())

    def forward(
        self,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        return_latent: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x_all, geo, pos2d, metric_static = inputs
        batch, tin, channels, nodes = x_all.shape
        if (tin, channels, nodes) != (self.Tin, self.C, self.N):
            raise ValueError(f"Expected [Tin,C,N]=[{self.Tin},{self.C},{self.N}], got [{tin},{channels},{nodes}].")
        if metric_static.shape != (batch, self.metric_node_dim, nodes):
            raise ValueError(
                f"Expected metric_static [{batch},{self.metric_node_dim},{nodes}], got {tuple(metric_static.shape)}."
            )

        features = self.temporal_proj(x_all)
        d0 = torch.zeros(batch, 1, device=x_all.device, dtype=x_all.dtype)
        features = features + self.diffusion_embed(d0).view(batch, self.E, 1, 1)
        baseline_static = torch.cat([geo, pos2d], dim=1)
        features = features + self.static_encoder(baseline_static.unsqueeze(2)).expand(-1, -1, channels, -1)
        features = features + self.metric_static_encoder(metric_static.unsqueeze(2)).expand(-1, -1, channels, -1)

        for block in self.blocks:
            features = block(
                features,
                src_sorted=self.edge_src_sorted,
                rowptr=self.edge_rowptr,
                degree=self.edge_degree,
                edge_attr_sorted=self.edge_attr_sorted,
            )
        prediction = self.decoder(features)
        return (prediction, features) if return_latent else prediction


__all__ = ["G3MetricAttentionGraphNet", "MetricGraphAxialGATBlock"]
