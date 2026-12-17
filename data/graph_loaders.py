"""
Graph data structures and DataLoader utilities.
Works natively with pure PyTorch and optionally interoperates with PyTorch Geometric.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence
import torch

try:
    from torch_geometric.data import Data as PyGData
    HAS_PYG = True
except ImportError:
    PyGData = None
    HAS_PYG = False


@dataclass
class GraphData:
    """Lightweight graph container compatible with PyTorch and PyG conventions."""
    x: torch.Tensor                  # [num_nodes, num_features]
    edge_index: torch.Tensor         # [2, num_edges] (source -> target: pkg depends on target)
    y: torch.Tensor                  # [num_nodes] node-level binary labels (0=benign, 1=malicious)
    graph_label: Optional[torch.Tensor] = None  # scalar tensor (0=clean, 1=attacked)
    batch: Optional[torch.Tensor] = None        # [num_nodes] graph index per node
    attack_type: str = "none"
    node_attack_types: List[str] = field(default_factory=list)
    timestamp: float = 0.0

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.size(1))

    def to(self, device: torch.device) -> "GraphData":
        return GraphData(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            y=self.y.to(device),
            graph_label=self.graph_label.to(device) if self.graph_label is not None else None,
            batch=self.batch.to(device) if self.batch is not None else None,
            attack_type=self.attack_type,
            node_attack_types=self.node_attack_types,
            timestamp=self.timestamp,
        )

    def to_pyg(self):
        """Convert to torch_geometric.data.Data if PyG is installed."""
        if not HAS_PYG:
            raise ImportError("torch_geometric is not installed.")
        return PyGData(
            x=self.x,
            edge_index=self.edge_index,
            y=self.y,
            graph_label=self.graph_label,
        )


def collate_graphs(graphs: Sequence[GraphData]) -> GraphData:
    """Batch a sequence of GraphData objects into a single disconnected GraphData."""
    xs = []
    edge_indices = []
    ys = []
    graph_labels = []
    batches = []
    node_offset = 0

    for idx, g in enumerate(graphs):
        n = g.num_nodes
        xs.append(g.x)
        if g.edge_index.numel() > 0:
            edge_indices.append(g.edge_index + node_offset)
        ys.append(g.y)
        if g.graph_label is not None:
            graph_labels.append(g.graph_label.view(1))
        else:
            graph_labels.append(torch.tensor([int(g.y.max().item() > 0)], dtype=torch.long))
        batches.append(torch.full((n,), idx, dtype=torch.long))
        node_offset += n

    x = torch.cat(xs, dim=0)
    edge_index = (
        torch.cat(edge_indices, dim=1)
        if edge_indices
        else torch.zeros((2, 0), dtype=torch.long)
    )
    y = torch.cat(ys, dim=0)
    graph_label = torch.cat(graph_labels, dim=0)
    batch = torch.cat(batches, dim=0)

    return GraphData(
        x=x,
        edge_index=edge_index,
        y=y,
        graph_label=graph_label,
        batch=batch,
    )


class GraphDataLoader:
    """Simple, reproducible mini-batch DataLoader for GraphData sequences."""

    def __init__(
        self,
        dataset: Sequence[GraphData],
        batch_size: int = 16,
        shuffle: bool = False,
        seed: int = 42,
    ):
        self.dataset = list(dataset)
        self.batch_size = max(1, batch_size)
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[GraphData]:
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            gen = torch.Generator()
            gen.manual_seed(self.seed + self._epoch)
            perm = torch.randperm(len(indices), generator=gen).tolist()
            indices = [indices[i] for i in perm]
        self._epoch += 1

        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            yield collate_graphs([self.dataset[i] for i in batch_idx])
