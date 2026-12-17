"""
One-class / unsupervised anomaly training for AnomalyGNN.
Trains exclusively on benign dependency graphs and scores anomalies via reconstruction error.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from data.graph_loaders import GraphData, GraphDataLoader
from evaluation.metrics import compute_binary_metrics


class AnomalyTrainer:
    """One-class trainer for AnomalyGNN."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.002,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

    def fit(
        self,
        train_graphs: List[GraphData],
        epochs: int = 35,
        batch_size: int = 16,
        seed: int = 42,
    ) -> List[float]:
        """Train only on clean graphs (or benign nodes) to learn normal dependency patterns."""
        torch.manual_seed(seed)
        clean_graphs = [g for g in train_graphs if g.y.max().item() == 0]
        if not clean_graphs:
            clean_graphs = train_graphs

        loader = GraphDataLoader(clean_graphs, batch_size=batch_size, shuffle=True, seed=seed)
        losses: List[float] = []

        for _ in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            total_nodes = 0
            for batch in loader:
                batch = batch.to(self.device)
                self.optimizer.zero_grad()
                _, reconstructed = self.model(batch.x, batch.edge_index, batch.batch)
                loss = nn.functional.mse_loss(reconstructed, batch.x)
                loss.backward()
                self.optimizer.step()

                n = batch.x.size(0)
                epoch_loss += float(loss.item()) * n
                total_nodes += n
            losses.append(epoch_loss / max(1, total_nodes))

        return losses

    @torch.no_grad()
    def predict(self, graphs: List[GraphData]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Return (y_true, normalized_anomaly_scores, node_attack_types)."""
        self.model.eval()
        ys = []
        scores = []
        atk_types: List[str] = []

        for g in graphs:
            gd = g.to(self.device)
            score, _ = self.model(gd.x, gd.edge_index, gd.batch)
            ys.append(gd.y.cpu().numpy())
            scores.append(score.cpu().numpy())
            atk_types.extend(g.node_attack_types or ["none"] * g.num_nodes)

        y_true = np.concatenate(ys)
        raw_scores = np.concatenate(scores)
        # Min-max normalize to [0, 1] for unified metric evaluation
        s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
        norm_scores = (raw_scores - s_min) / (s_max - s_min + 1e-12)
        return y_true, norm_scores, atk_types

    def evaluate(self, graphs: List[GraphData]) -> Dict[str, float]:
        y_true, norm_scores, _ = self.predict(graphs)
        return compute_binary_metrics(y_true, norm_scores)
