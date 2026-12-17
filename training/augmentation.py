"""
Graph data augmentation utilities for robust supply chain GNN training.
"""

import torch
from data.graph_loaders import GraphData


def drop_edges(edge_index: torch.Tensor, drop_prob: float = 0.1) -> torch.Tensor:
    """Randomly drop edges with probability drop_prob."""
    if drop_prob <= 0.0 or edge_index.numel() == 0:
        return edge_index
    keep_mask = torch.rand(edge_index.size(1), device=edge_index.device) >= drop_prob
    return edge_index[:, keep_mask]


def mask_node_features(x: torch.Tensor, mask_prob: float = 0.1) -> torch.Tensor:
    """Randomly zero out node feature entries with probability mask_prob."""
    if mask_prob <= 0.0:
        return x
    keep_mask = (torch.rand_like(x) >= mask_prob).to(x.dtype)
    return x * keep_mask


def augment_graph(
    graph: GraphData,
    edge_drop_prob: float = 0.1,
    feature_mask_prob: float = 0.1,
) -> GraphData:
    """Return an augmented copy of GraphData without mutating the original."""
    return GraphData(
        x=mask_node_features(graph.x, feature_mask_prob),
        edge_index=drop_edges(graph.edge_index, edge_drop_prob),
        y=graph.y,
        graph_label=graph.graph_label,
        batch=graph.batch,
        attack_type=graph.attack_type,
        node_attack_types=graph.node_attack_types,
        timestamp=graph.timestamp,
    )
