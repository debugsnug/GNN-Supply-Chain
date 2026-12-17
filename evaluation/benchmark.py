"""
Non-GNN tabular and topological baselines for rigorous comparison against GNNs.
"""

from typing import Dict, List, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from data.graph_loaders import GraphData
from evaluation.metrics import compute_binary_metrics


def _graphs_to_node_arrays(
    graphs: List[GraphData],
    include_neighbor_summary: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Flatten GraphData list into node feature matrix X, labels y, and attack types."""
    xs = []
    ys = []
    atks: List[str] = []

    for g in graphs:
        x_np = g.x.cpu().numpy()
        if include_neighbor_summary:
            # 1-hop dependency mean feature summary (simple graph-augmented tabular baseline)
            n = g.num_nodes
            neigh_mean = np.zeros_like(x_np)
            if g.edge_index.numel() > 0:
                src = g.edge_index[0].cpu().numpy()
                dst = g.edge_index[1].cpu().numpy()
                counts = np.zeros((n, 1), dtype=np.float32)
                np.add.at(neigh_mean, src, x_np[dst])
                np.add.at(counts, src, 1.0)
                neigh_mean = neigh_mean / np.maximum(counts, 1.0)
            x_np = np.concatenate([x_np, neigh_mean], axis=1)
        xs.append(x_np)
        ys.append(g.y.cpu().numpy())
        atks.extend(g.node_attack_types or ["none"] * g.num_nodes)

    return np.vstack(xs), np.concatenate(ys), atks


def run_tabular_baselines(
    train_graphs: List[GraphData],
    test_graphs: List[GraphData],
    seed: int = 42,
) -> Dict[str, Tuple[Dict[str, float], np.ndarray, np.ndarray, List[str]]]:
    """
    Train and evaluate strong non-GNN baselines on node features:
      - LogisticRegression
      - RandomForest
      - HistGradientBoosting
      - TabularMLP
    Returns dict[name] -> (metrics, y_true, y_prob, attack_types).
    """
    X_train, y_train, _ = _graphs_to_node_arrays(train_graphs, include_neighbor_summary=False)
    X_test, y_test, atk_test = _graphs_to_node_arrays(test_graphs, include_neighbor_summary=False)

    models = {
        "LogReg": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "HistGBM": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=seed,
        ),
        "TabularMLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=seed),
        ),
    }

    results: Dict[str, Tuple[Dict[str, float], np.ndarray, np.ndarray, List[str]]] = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_prob = clf.predict_proba(X_test)[:, 1]
        metrics = compute_binary_metrics(y_test, y_prob)
        results[name] = (metrics, y_test, y_prob, atk_test)

    return results
