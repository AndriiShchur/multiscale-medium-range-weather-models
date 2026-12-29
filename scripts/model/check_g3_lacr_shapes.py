"""Synthetic shape and gradient check for G3 LACR A1, A3 and A4.

Run in the GPU training environment:
    python scripts/model/check_g3_lacr_shapes.py
"""

from __future__ import annotations

import torch

from meteomesh.lightning import (
    G3AnchorOnlyGraphWeatherLightning,
    G3DynamicBandGateAnchorCorrectedGraphWeatherLightning,
    G3StaticGateAnchorCorrectedGraphWeatherLightning,
)


def _graph(nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    index = torch.arange(nodes, dtype=torch.long)
    forward = torch.stack((index, torch.roll(index, -1)))
    edge_index = torch.cat((forward, forward.flip(0)), dim=1)
    edges = edge_index.size(1)
    attr = torch.empty(edges, 6)
    attr[:, 0] = 50.0 + torch.rand(edges)
    bearing = 2 * torch.pi * torch.rand(edges)
    attr[:, 1], attr[:, 2] = torch.sin(bearing), torch.cos(bearing)
    attr[:, 3] = 0.8 + 0.4 * torch.rand(edges)
    attr[:, 4] = torch.log1p(attr[:, 0])
    attr[:, 5] = torch.randint(0, 2, (edges,)).float()
    return edge_index, attr


def _common() -> dict:
    nodes, channels = 16, 8
    edge_index, edge_attr = _graph(nodes)
    return {
        "C": channels, "Tin": 2, "target_horizon": 40, "edge_index_base": edge_index,
        "edge_attr_base": edge_attr, "N_mesh": nodes, "metric_node_dim": 9,
        "metric_edge_hidden_dim": 16, "embed_dim": 32, "blocks": 1, "heads_v": 4, "heads_xy": 4,
        "horizons": [8, 16, 24, 32, 40], "predict_window": 2, "anchor_hidden_dim": 32,
        "freeze_backbone": False,
    }


def _inputs(nodes: int, channels: int):
    return (
        torch.randn(1, 2, channels, nodes),
        torch.randn(1, 4, nodes),
        torch.randn(1, 4, nodes),
        torch.randn(1, 9, nodes),
    )


def main() -> None:
    torch.manual_seed(11)
    common = _common()
    x_tuple = _inputs(common["N_mesh"], common["C"])

    a1 = G3AnchorOnlyGraphWeatherLightning(**common)
    anchors = a1(x_tuple)["anchors"]
    assert anchors.shape == (1, 5, 2, common["C"], common["N_mesh"])
    anchors.square().mean().backward()
    assert a1.anchor_head.decoder[-1].weight.grad is not None

    band_id = torch.arange(common["N_mesh"]) % 5
    correction = {
        "boundary_band_id": band_id, "band_values": [0, 1, 2, 3, 4], "freeze_anchor": False,
        "block_weights": [1.0] * 5,
    }
    a3 = G3StaticGateAnchorCorrectedGraphWeatherLightning(**common, **correction)
    a3_out = a3(x_tuple)
    assert a3_out["y_pred40"].shape == (1, 40, common["C"], common["N_mesh"])
    a3_out["y_pred40"].square().mean().backward()
    assert a3.correction_gate.gate_logits.grad is not None

    a4 = G3DynamicBandGateAnchorCorrectedGraphWeatherLightning(**common, **correction)
    a4_out = a4(x_tuple)
    assert a4_out["gates"].shape == (1, 5, 1, common["C"], common["N_mesh"])
    a4_out["y_pred40"].square().mean().backward()
    assert a4.correction_gate.dynamic_mlp[-1].weight.grad is not None
    print("G3 LACR A1/A3/A4 shape and gradient checks passed")


if __name__ == "__main__":
    main()
