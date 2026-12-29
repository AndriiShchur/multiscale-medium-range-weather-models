"""Synthetic shape and gradient check for G3 metric-aware attention.

Run this in the project training environment before launching G3:
    python scripts/model/check_g3_metric_attention_shapes.py
"""

from __future__ import annotations

import torch

from meteomesh.lightning import G3MetricAttentionWeatherLightning


def make_bidirectional_ring(nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a small directed graph with at least one incoming edge per node."""

    source = torch.arange(nodes, dtype=torch.long)
    forward = torch.stack((source, torch.roll(source, shifts=-1)))
    backward = torch.stack((forward[1], forward[0]))
    edge_index = torch.cat((forward, backward), dim=1)
    edges = edge_index.shape[1]

    edge_attr = torch.empty(edges, 6, dtype=torch.float32)
    edge_attr[:, 0] = 75.0 + 10.0 * torch.rand(edges)  # distance_km
    bearing = 2.0 * torch.pi * torch.rand(edges)
    edge_attr[:, 1] = torch.sin(bearing)
    edge_attr[:, 2] = torch.cos(bearing)
    edge_attr[:, 3] = 0.8 + 0.4 * torch.rand(edges)  # h_ratio
    edge_attr[:, 4] = torch.log(edge_attr[:, 0])  # log_distance
    edge_attr[:, 5] = torch.randint(0, 2, (edges,), dtype=torch.int64).float()
    return edge_index, edge_attr


def main() -> None:
    torch.manual_seed(7)
    batch, tin, tout, channels, nodes = 2, 2, 4, 8, 16
    metric_node_dim = 9  # sphere_xyz, log(h_target), five sizing-band indicators
    edge_index, edge_attr = make_bidirectional_ring(nodes)

    model = G3MetricAttentionWeatherLightning(
        C=channels,
        Tin=tin,
        Tout=tout,
        edge_index_base=edge_index,
        edge_attr_base=edge_attr,
        N_mesh=nodes,
        metric_node_dim=metric_node_dim,
        metric_edge_hidden_dim=16,
        embed_dim=32,
        blocks=1,
        heads_v=4,
        heads_xy=4,
    )
    x_all = torch.randn(batch, tin, channels, nodes)
    geo = torch.randn(batch, 4, nodes)
    pos2d = torch.randn(batch, 4, nodes)
    metric_static = torch.randn(batch, metric_node_dim, nodes)
    target = torch.randn(batch, tout, channels, nodes)

    prediction = model((x_all, geo, pos2d, metric_static))
    assert prediction.shape == target.shape, (prediction.shape, target.shape)
    loss = torch.nn.functional.mse_loss(prediction, target)
    loss.backward()

    edge_bias_grad = model.net.blocks[0].gat.edge_bias[2].weight.grad
    assert edge_bias_grad is not None and torch.isfinite(edge_bias_grad).all()
    assert edge_bias_grad.abs().sum().item() > 0.0, "Metric edge bias did not receive a gradient."
    print("G3 shape/gradient check passed")
    print(f"  output shape: {tuple(prediction.shape)}")
    print(f"  edge-bias gradient L1: {edge_bias_grad.abs().sum().item():.6e}")


if __name__ == "__main__":
    main()
