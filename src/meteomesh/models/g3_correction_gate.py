"""G3 correction gates conditioned on physical sizing bands, never evaluation zones."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
import torch.nn as nn


class StaticBandAnchorCorrectionGate(nn.Module):
    """Interpretable lead x sizing-band x channel anchor-correction gate."""

    def __init__(
        self,
        *,
        num_channels: int,
        boundary_band_id: torch.Tensor,
        horizons: Sequence[int],
        band_values: Sequence[int],
        initial_logit: float = -3.0,
        max_gate_by_horizon: Mapping[int, float] | None = None,
        channel_max_gate: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.horizons = [int(value) for value in horizons]
        self.band_values = [int(value) for value in band_values]
        if not self.horizons or not self.band_values:
            raise ValueError("horizons and band_values must not be empty.")
        band_id = torch.as_tensor(boundary_band_id, dtype=torch.long).reshape(-1)
        slot = torch.zeros_like(band_id)
        known = torch.zeros_like(band_id, dtype=torch.bool)
        for index, value in enumerate(self.band_values):
            mask = band_id == value
            slot[mask] = index
            known |= mask
        if not bool(known.all()):
            unknown = sorted(int(v) for v in torch.unique(band_id[~known]).tolist())
            raise ValueError(f"boundary_band_id contains unknown values: {unknown}")
        self.register_buffer("boundary_band_id", band_id)
        self.register_buffer("band_slot", slot)
        max_gate_by_horizon = max_gate_by_horizon or {}
        self.register_buffer(
            "horizon_max_gate",
            torch.tensor(
                [float(max_gate_by_horizon.get(h, max_gate_by_horizon.get(str(h), 1.0))) for h in self.horizons],
                dtype=torch.float32,
            ),
        )
        if channel_max_gate is None:
            channel_max_gate = torch.ones(self.num_channels, dtype=torch.float32)
        channel_max_gate = torch.as_tensor(channel_max_gate, dtype=torch.float32).reshape(-1)
        if channel_max_gate.numel() != self.num_channels:
            raise ValueError("channel_max_gate must contain one value per channel.")
        self.register_buffer("channel_max_gate", channel_max_gate)
        self.gate_logits = nn.Parameter(torch.full(
            (len(self.horizons), len(self.band_values), self.num_channels), float(initial_logit)
        ))

    def _logits_for_nodes(self, horizon_idx: int) -> torch.Tensor:
        return self.gate_logits[int(horizon_idx)].index_select(0, self.band_slot).transpose(0, 1).contiguous()

    def forward(self, horizon_idx: int) -> torch.Tensor:
        index = int(horizon_idx)
        if index < 0 or index >= len(self.horizons):
            raise IndexError("horizon_idx is out of range.")
        gate = torch.sigmoid(self._logits_for_nodes(index))
        gate = gate * self.horizon_max_gate[index].to(device=gate.device, dtype=gate.dtype)
        gate = gate * self.channel_max_gate.to(device=gate.device, dtype=gate.dtype).view(-1, 1)
        return gate.view(1, 1, self.num_channels, -1)


class DynamicBandAnchorCorrectionGate(StaticBandAnchorCorrectionGate):
    """A static physical-band prior plus a lightweight node-state adjustment."""

    def __init__(self, *, hidden_dim: int = 8, max_dynamic_logit: float = 2.0, **kwargs) -> None:
        super().__init__(**kwargs)
        if int(hidden_dim) < 1 or float(max_dynamic_logit) <= 0.0:
            raise ValueError("hidden_dim and max_dynamic_logit must be positive.")
        self.max_dynamic_logit = float(max_dynamic_logit)
        self.dynamic_mlp = nn.Sequential(nn.Linear(3, int(hidden_dim)), nn.SiLU(), nn.Linear(int(hidden_dim), 1))
        nn.init.zeros_(self.dynamic_mlp[-1].weight)
        nn.init.zeros_(self.dynamic_mlp[-1].bias)

    def forward(self, horizon_idx: int, raw_boundary: torch.Tensor, anchor_boundary: torch.Tensor) -> torch.Tensor:
        if raw_boundary.ndim != 4 or raw_boundary.shape != anchor_boundary.shape:
            raise ValueError("raw_boundary and anchor_boundary must have equal [B,W,C,N] shapes.")
        batch, _, channels, nodes = raw_boundary.shape
        if (channels, nodes) != (self.num_channels, self.boundary_band_id.numel()):
            raise ValueError("Boundary shape is incompatible with the G3 gate.")
        raw = raw_boundary.float()
        delta = anchor_boundary.float() - raw
        features = torch.stack((raw.mean(1), delta.mean(1), delta.abs().mean(1)), dim=-1)
        adjustment = self.dynamic_mlp(features).squeeze(-1).clamp(-self.max_dynamic_logit, self.max_dynamic_logit)
        logits = self._logits_for_nodes(int(horizon_idx)).unsqueeze(0) + adjustment
        gate = torch.sigmoid(logits)
        gate = gate * self.horizon_max_gate[int(horizon_idx)].to(device=gate.device, dtype=gate.dtype)
        gate = gate * self.channel_max_gate.to(device=gate.device, dtype=gate.dtype).view(1, -1, 1)
        return gate.to(dtype=raw_boundary.dtype).view(batch, 1, channels, nodes)


__all__ = ["StaticBandAnchorCorrectionGate", "DynamicBandAnchorCorrectionGate"]
