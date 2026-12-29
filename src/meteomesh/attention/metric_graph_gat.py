"""CSR graph attention with learned static metric edge biases for G3."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_scatter import segment_csr  # type: ignore
except Exception:  # pragma: no cover
    segment_csr = None  # type: ignore

_CLAMP_MIN = -10.0
_CLAMP_MAX = 10.0


class MetricGraphGATMixer(nn.Module):
    """GAT where static metric edge features produce additive per-head logits.

    This deliberately uses the CSR/torch-scatter path. The current fused Triton
    kernel accepts only source and destination scores and cannot incorporate a
    learned edge-dependent bias without changing its mathematical contract.
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int = 4,
        edge_dim: int = 6,
        edge_hidden_dim: int = 32,
        attn_drop: float = 0.0,
        neg_slope: float = 0.2,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.E = int(embed_dim)
        self.H = int(num_heads)
        self.Dh = self.E // self.H
        self.attn_drop = float(attn_drop)
        self.leaky = nn.LeakyReLU(float(neg_slope))

        self.lin = nn.Linear(self.E, self.E, bias=False)
        self.a_src = nn.Parameter(torch.empty(self.H, self.Dh))
        self.a_dst = nn.Parameter(torch.empty(self.H, self.Dh))
        self.edge_bias = nn.Sequential(
            nn.Linear(int(edge_dim), int(edge_hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(edge_hidden_dim), self.H),
        )
        self.out_proj = nn.Linear(self.E, self.E, bias=True)
        self.act = nn.GELU()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.a_src.unsqueeze(-1))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(-1))
        nn.init.xavier_uniform_(self.edge_bias[0].weight)
        nn.init.zeros_(self.edge_bias[0].bias)
        nn.init.zeros_(self.edge_bias[2].weight)
        nn.init.zeros_(self.edge_bias[2].bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        h_in: torch.Tensor,
        *,
        src_sorted: torch.Tensor,
        rowptr: torch.Tensor,
        degree: torch.Tensor,
        edge_attr_sorted: torch.Tensor,
    ) -> torch.Tensor:
        """Apply metric-aware horizontal attention to ``[B, C, N, E]`` inputs."""

        if segment_csr is None:
            raise RuntimeError("G3 metric attention requires torch-scatter segment_csr.")
        batch, channels, nodes, embed = h_in.shape
        if embed != self.E:
            raise ValueError(f"Expected embed_dim={self.E}, got {embed}.")
        if edge_attr_sorted.ndim != 2 or edge_attr_sorted.shape[0] != src_sorted.numel():
            raise ValueError("edge_attr_sorted must align with CSR-sorted base edges.")

        bc_total = batch * channels
        transformed = self.lin(h_in.reshape(bc_total, nodes, embed))
        transformed = transformed.view(bc_total, nodes, self.H, self.Dh).contiguous()
        a_src = self.a_src.to(device=h_in.device, dtype=h_in.dtype).contiguous()
        a_dst = self.a_dst.to(device=h_in.device, dtype=h_in.dtype).contiguous()
        src_sorted = src_sorted.to(device=h_in.device, non_blocking=True)
        rowptr = rowptr.to(device=h_in.device, non_blocking=True)
        degree = degree.to(device=h_in.device, non_blocking=True)
        edge_attr_sorted = edge_attr_sorted.to(device=h_in.device, dtype=h_in.dtype, non_blocking=True)
        metric_bias = self.edge_bias(edge_attr_sorted).to(dtype=h_in.dtype)

        out = torch.zeros((bc_total, nodes, embed), device=h_in.device, dtype=h_in.dtype)
        for batch_channel in range(bc_total):
            x = transformed[batch_channel]
            score_src = (x * a_src.unsqueeze(0)).sum(-1)
            score_dst = (x * a_dst.unsqueeze(0)).sum(-1)
            logits = score_src.index_select(0, src_sorted)
            logits = logits + score_dst.repeat_interleave(degree, dim=0) + metric_bias
            logits = torch.clamp(self.leaky(logits), _CLAMP_MIN, _CLAMP_MAX)

            max_per_dst = segment_csr(logits, rowptr, reduce="max")
            shifted = logits - max_per_dst.repeat_interleave(degree, dim=0)
            weights = torch.exp(shifted)
            if self.attn_drop > 0.0:
                weights = F.dropout(weights, p=self.attn_drop, training=self.training)
            denom = segment_csr(weights, rowptr, reduce="sum")
            alpha = weights / (denom.repeat_interleave(degree, dim=0) + 1e-12)
            messages = alpha.unsqueeze(-1) * x.index_select(0, src_sorted)
            out_nodes = segment_csr(messages, rowptr, reduce="sum")
            out[batch_channel] = out_nodes.reshape(nodes, embed)

        out = self.out_proj(out)
        out = self.act(out)
        return out.view(batch, channels, nodes, embed).permute(0, 3, 1, 2).contiguous()


__all__ = ["MetricGraphGATMixer"]
