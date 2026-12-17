"""
Supervised GNN training loop with class-imbalance weighting and validation early stopping.
"""

import copy
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from data.graph_loaders import GraphData, GraphDataLoader
from training.augmentation import augment_graph
from evaluation.metrics import compute_binary_metrics


class GNNTrainer:
    """Trains and evaluates node-level or graph-level GNN detectors."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.002,
        weight_decay: float = 5e-4,
        edge_drop_prob: float = 0.1,
        feature_mask_prob: float = 0.1,
        use_class_weights: bool = True,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.edge_drop_prob = edge_drop_prob
        self.feature_mask_prob = feature_mask_prob
        self.use_class_weights = use_class_weights

    def _compute_class_weights(self, graphs: List[GraphData]) -> torch.Tensor:
        if not self.use_class_weights:
            return torch.ones(2, device=self.device)
        all_y = torch.cat([g.y for g in graphs], dim=0)
        pos = max(1, int((all_y == 1).sum().item()))
        neg = max(1, int((all_y == 0).sum().item()))
        # Cap positive weight to avoid extreme instability
        pos_weight = min(15.0, float(neg) / float(pos))
        return torch.tensor([1.0, pos_weight], dtype=torch.float32, device=self.device)

    def fit(
        self,
        train_graphs: List[GraphData],
        val_graphs: List[GraphData],
        epochs: int = 40,
        batch_size: int = 16,
        patience: int = 10,
        seed: int = 42,
    ) -> Dict[str, List[float]]:
        """Train model and restore best checkpoint by validation PR-AUC."""
        torch.manual_seed(seed)
        weights = self._compute_class_weights(train_graphs)
        criterion = nn.CrossEntropyLoss(weight=weights)
        train_loader = GraphDataLoader(train_graphs, batch_size=batch_size, shuffle=True, seed=seed)

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_pr_auc": [],
            "val_roc_auc": [],
        }

        best_score = -1.0
        best_state = copy.deepcopy(self.model.state_dict())
        no_improve = 0

        for _ in range(epochs):
            self.model.train()
            total_loss = 0.0
            total_nodes = 0

            for batch in train_loader:
                batch = batch.to(self.device)
                aug = augment_graph(batch, self.edge_drop_prob, self.feature_mask_prob)
                self.optimizer.zero_grad()
                logits, _ = self.model(aug.x, aug.edge_index, aug.batch)
                loss = criterion(logits, aug.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                self.optimizer.step()

                n = aug.y.size(0)
                total_loss += float(loss.item()) * n
                total_nodes += n

            avg_train_loss = total_loss / max(1, total_nodes)
            val_loss, val_metrics = self.evaluate(val_graphs, criterion=criterion)

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(val_loss)
            history["val_pr_auc"].append(val_metrics["pr_auc"])
            history["val_roc_auc"].append(val_metrics["roc_auc"])

            if val_metrics["pr_auc"] > best_score:
                best_score = val_metrics["pr_auc"]
                best_state = copy.deepcopy(self.model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        self.model.load_state_dict(best_state)
        return history

    @torch.no_grad()
    def predict(self, graphs: List[GraphData]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Return (y_true, y_prob_malicious, node_attack_types) across all nodes."""
        self.model.eval()
        ys = []
        probs = []
        atk_types: List[str] = []

        for g in graphs:
            gd = g.to(self.device)
            logits, _ = self.model(gd.x, gd.edge_index, gd.batch)
            p = torch.softmax(logits, dim=-1)[:, 1]
            ys.append(gd.y.cpu().numpy())
            probs.append(p.cpu().numpy())
            atk_types.extend(g.node_attack_types or ["none"] * g.num_nodes)

        return np.concatenate(ys), np.concatenate(probs), atk_types

    @torch.no_grad()
    def evaluate(
        self,
        graphs: List[GraphData],
        criterion: Optional[nn.Module] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Evaluate loss and security metrics on a list of graphs."""
        self.model.eval()
        total_loss = 0.0
        total_nodes = 0
        ys = []
        probs = []

        for g in graphs:
            gd = g.to(self.device)
            logits, _ = self.model(gd.x, gd.edge_index, gd.batch)
            if criterion is not None:
                loss = criterion(logits, gd.y)
                total_loss += float(loss.item()) * gd.y.size(0)
                total_nodes += gd.y.size(0)
            p = torch.softmax(logits, dim=-1)[:, 1]
            ys.append(gd.y.cpu().numpy())
            probs.append(p.cpu().numpy())

        y_true = np.concatenate(ys)
        y_prob = np.concatenate(probs)
        metrics = compute_binary_metrics(y_true, y_prob)
        avg_loss = total_loss / max(1, total_nodes) if criterion is not None else 0.0
        return avg_loss, metrics
