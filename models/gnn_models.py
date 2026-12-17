"""
Graph Neural Networks for software supply chain attack detection.
Pure-PyTorch O(E) sparse/scatter implementations of GCN, GAT, GraphSAGE,
and Direction-Aware SupplyChainGNN (SC-GNN), with no external C++ extension dependencies.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _add_self_loops(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Add self-loops (i -> i) to edge_index [2, E]."""
    loops = torch.arange(num_nodes, device=edge_index.device, dtype=torch.long)
    loop_edges = torch.stack([loops, loops], dim=0)
    if edge_index.numel() == 0:
        return loop_edges
    return torch.cat([edge_index, loop_edges], dim=1)


def _edge_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Compute numerically stable softmax over incoming edges per destination node."""
    # scores: [E, H], dst: [E]
    max_scores = torch.full((num_nodes, scores.size(1)), -1e9, device=scores.device, dtype=scores.dtype)
    max_scores.index_reduce_(0, dst, scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(scores - max_scores[dst])
    denom = torch.zeros((num_nodes, scores.size(1)), device=scores.device, dtype=scores.dtype)
    denom.index_add_(0, dst, exp_scores)
    return exp_scores / (denom[dst] + 1e-12)


def global_mean_pool(x: torch.Tensor, batch: Optional[torch.Tensor]) -> torch.Tensor:
    """Mean-pool node embeddings into graph embeddings."""
    if batch is None:
        return x.mean(dim=0, keepdim=True)
    num_graphs = int(batch.max().item()) + 1
    out = torch.zeros((num_graphs, x.size(1)), device=x.device, dtype=x.dtype)
    counts = torch.zeros((num_graphs, 1), device=x.device, dtype=x.dtype)
    out.index_add_(0, batch, x)
    counts.index_add_(0, batch, torch.ones((x.size(0), 1), device=x.device, dtype=x.dtype))
    return out / counts.clamp(min=1.0)


class GCNLayer(nn.Module):
    """Sparse O(E) Graph Convolutional Layer."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        h = self.linear(x)
        ei = _add_self_loops(edge_index, n)
        src, dst = ei[0], ei[1]

        deg = torch.zeros(n, device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones(dst.size(0), device=x.device, dtype=x.dtype))
        deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
        norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]

        adj = torch.sparse_coo_tensor(torch.stack([dst, src]), norm, (n, n))
        return torch.sparse.mm(adj, h)


class GATLayer(nn.Module):
    """Sparse O(E) Multi-Head Graph Attention Layer."""

    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = max(1, out_dim // num_heads)
        self.total_dim = self.num_heads * self.head_dim

        self.linear = nn.Linear(in_dim, self.total_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(self.total_dim))
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        h = self.linear(x).view(n, self.num_heads, self.head_dim)
        ei = _add_self_loops(edge_index, n)
        src, dst = ei[0], ei[1]

        e_src = (h[src] * self.att_src).sum(dim=-1)
        e_dst = (h[dst] * self.att_dst).sum(dim=-1)
        alpha = _edge_softmax(F.leaky_relu(e_src + e_dst, 0.2), dst, n)
        alpha = self.dropout(alpha)

        msg = h[src] * alpha.unsqueeze(-1)
        out = torch.zeros((n, self.num_heads, self.head_dim), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, msg)
        return out.reshape(n, self.total_dim) + self.bias


class GraphSAGELayer(nn.Module):
    """Sparse O(E) GraphSAGE Mean-Aggregation Layer."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        neigh = torch.zeros_like(x)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            deg = torch.zeros((n, 1), device=x.device, dtype=x.dtype)
            neigh.index_add_(0, dst, x[src])
            deg.index_add_(0, dst, torch.ones((dst.size(0), 1), device=x.device, dtype=x.dtype))
            neigh = neigh / deg.clamp(min=1.0)
        return self.lin_self(x) + self.lin_neigh(neigh)


class _BaseGNNDetector(nn.Module):
    """Shared node- and graph-level classification backbone."""

    def __init__(
        self,
        in_features: int = 24,
        hidden_dim: int = 64,
        num_classes: int = 2,
        num_layers: int = 3,
        dropout: float = 0.25,
        task: str = "node",
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.task = task

        self.conv_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def _encode_nodes(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.conv_layers):
            h = conv(x, edge_index)
            h = self.norms[i](h)
            if i < len(self.conv_layers) - 1:
                h = F.relu(h)
                h = self.dropout(h)
            x = h
        return x

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        node_embed = self._encode_nodes(x, edge_index)
        if self.task == "graph":
            pooled = global_mean_pool(node_embed, batch)
            logits = self.classifier(pooled)
        else:
            logits = self.classifier(node_embed)
        return logits, node_embed


class GCNDetector(_BaseGNNDetector):
    """Graph Convolutional Network for supply chain attack detection."""

    def __init__(
        self,
        in_features: int = 24,
        hidden_dim: int = 64,
        num_classes: int = 2,
        num_layers: int = 3,
        dropout: float = 0.25,
        task: str = "node",
    ):
        super().__init__(in_features, hidden_dim, num_classes, num_layers, dropout, task)
        self.conv_layers.append(GCNLayer(in_features, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))
        for _ in range(max(0, num_layers - 1)):
            self.conv_layers.append(GCNLayer(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))


class GATDetector(_BaseGNNDetector):
    """Graph Attention Network for supply chain attack detection."""

    def __init__(
        self,
        in_features: int = 24,
        hidden_dim: int = 64,
        num_classes: int = 2,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.25,
        task: str = "node",
    ):
        # Ensure hidden_dim is divisible by num_heads
        effective_hidden = max(num_heads, (hidden_dim // num_heads) * num_heads)
        super().__init__(in_features, effective_hidden, num_classes, num_layers, dropout, task)
        self.conv_layers.append(GATLayer(in_features, effective_hidden, num_heads=num_heads, dropout=dropout))
        self.norms.append(nn.LayerNorm(effective_hidden))
        for _ in range(max(0, num_layers - 1)):
            self.conv_layers.append(GATLayer(effective_hidden, effective_hidden, num_heads=num_heads, dropout=dropout))
            self.norms.append(nn.LayerNorm(effective_hidden))


class GraphSAGEDetector(_BaseGNNDetector):
    """GraphSAGE for scalable supply chain attack detection."""

    def __init__(
        self,
        in_features: int = 24,
        hidden_dim: int = 64,
        num_classes: int = 2,
        num_layers: int = 3,
        dropout: float = 0.25,
        task: str = "node",
    ):
        super().__init__(in_features, hidden_dim, num_classes, num_layers, dropout, task)
        self.conv_layers.append(GraphSAGELayer(in_features, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))
        for _ in range(max(0, num_layers - 1)):
            self.conv_layers.append(GraphSAGELayer(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))


class SupplyChainGNN(nn.Module):
    """
    Direction-Aware Risk-Propagation GNN (SC-GNN) for software supply chain security.
    Separately models:
      1. Dependency edges (pkg -> dep): risk propagation from upstream dependencies
      2. Dependent edges (dep -> pkg): popularity/trust context from downstream consumers
      3. Gated residual self-preservation to prevent over-smoothing of local package signals.
    """

    def __init__(
        self,
        in_features: int = 24,
        hidden_dim: int = 64,
        num_classes: int = 2,
        num_layers: int = 3,
        dropout: float = 0.25,
        task: str = "node",
        bidirectional: bool = True,
    ):
        super().__init__()
        self.task = task
        self.bidirectional = bidirectional
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.dep_layers = nn.ModuleList()
        self.rev_layers = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)

        for _ in range(num_layers):
            self.dep_layers.append(GraphSAGELayer(hidden_dim, hidden_dim))
            if bidirectional:
                self.rev_layers.append(GraphSAGELayer(hidden_dim, hidden_dim))
                self.gates.append(nn.Linear(hidden_dim * 3, hidden_dim))
            else:
                self.gates.append(nn.Linear(hidden_dim * 2, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = self.input_proj(x)
        h = h0
        rev_edge_index = edge_index.flip(0) if edge_index.numel() > 0 else edge_index

        for i in range(len(self.dep_layers)):
            # Message from dependencies (target -> source, so reverse edge_index[1] -> edge_index[0])
            h_dep = self.dep_layers[i](h, rev_edge_index)
            if self.bidirectional:
                h_rev = self.rev_layers[i](h, edge_index)
                gate_in = torch.cat([h, h_dep, h_rev], dim=-1)
                msg = h_dep + h_rev
            else:
                gate_in = torch.cat([h, h_dep], dim=-1)
                msg = h_dep

            gate = torch.sigmoid(self.gates[i](gate_in))
            h = self.norms[i](h + gate * F.gelu(msg))
            h = self.dropout(h)

        # Concatenate initial local features with multi-hop structural representation
        final_embed = torch.cat([h0, h], dim=-1)
        if self.task == "graph":
            pooled = global_mean_pool(final_embed, batch)
            logits = self.classifier(pooled)
        else:
            logits = self.classifier(final_embed)
        return logits, h


class AnomalyGNN(nn.Module):
    """GNN for one-class anomaly detection on dependency graphs."""

    def __init__(
        self,
        in_features: int = 24,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        num_layers: int = 3,
    ):
        super().__init__()
        self.encoder = GCNDetector(
            in_features=in_features,
            hidden_dim=hidden_dim,
            num_classes=hidden_dim,
            num_layers=num_layers,
            task="node",
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_features),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, node_embed = self.encoder(x, edge_index, batch)
        latent = self.to_latent(node_embed)
        reconstructed = self.decoder(latent)
        anomaly_score = torch.norm(x - reconstructed, dim=1)
        return anomaly_score, reconstructed


class GNNFactory:
    """Factory for creating GNN models."""

    @staticmethod
    def create(model_type: str = "gcn", **kwargs) -> nn.Module:
        model_type = model_type.lower()
        if model_type == "gcn":
            return GCNDetector(**kwargs)
        elif model_type == "gat":
            return GATDetector(**kwargs)
        elif model_type == "graphsage":
            return GraphSAGEDetector(**kwargs)
        elif model_type in ("scgnn", "supply_chain_gnn"):
            return SupplyChainGNN(**kwargs)
        elif model_type == "anomaly":
            return AnomalyGNN(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
