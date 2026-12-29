from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sdpa_no_flash_ctx():
    """Disable Flash backend to avoid surprises; use MATH/EFFICIENT."""
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        return sdpa_kernel(backends=[SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION])
    except Exception:
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=True)


class EfficientScaledDotProductAttention(nn.Module):
    """Vertical attention over a *very small* token dimension (C=4).

    We apply this module to tensors shaped [B*N_nodes, C, E], where C is the
    number of vertical levels (typically 4). Under torch.compile, SDPA's
    efficient backend can be fragile w.r.t. tensor strides when B>1, so we
    implement attention explicitly via matmul/bmm and enforce contiguous layouts.
    """

    def __init__(self, embed_dim: int, num_heads: int, *, dropout_p: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.h = num_heads
        self.E = embed_dim
        self.d = embed_dim // num_heads
        self.scale = self.d ** -0.5
        self.dropout_p = float(dropout_p)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, E]  (in our use-case: B=B*N_nodes, N=C=4)
        B, N, _ = x.shape

        # [B, N, E] -> [B, h, N, d], and force contiguous after transpose:
        q = self.q_proj(x).reshape(B, N, self.h, self.d).transpose(1, 2).contiguous()
        k = self.k_proj(x).reshape(B, N, self.h, self.d).transpose(1, 2).contiguous()
        v = self.v_proj(x).reshape(B, N, self.h, self.d).transpose(1, 2).contiguous()

        # fp32 attention (cheap since N is tiny), then cast back:
        qf = q.to(torch.float32)
        kf = k.to(torch.float32)
        vf = v.to(torch.float32)

        scores = torch.matmul(qf, kf.transpose(-2, -1)) * self.scale   # [B,h,N,N]
        attn = torch.softmax(scores, dim=-1)

        if self.dropout_p > 0.0 and self.training:
            attn = F.dropout(attn, p=self.dropout_p)

        out = torch.matmul(attn, vf).to(q.dtype)  # [B,h,N,d]

        a = out.transpose(1, 2).contiguous().reshape(B, N, self.E)     # [B,N,E]
        y = self.out_proj(a)
        return self.norm(y + x)


__all__ = ["EfficientScaledDotProductAttention"]
