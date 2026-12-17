"""
GNN Supply Chain Demo: End-to-end demonstration on synthetic npm-style dependency graphs.
"""

import sys
import time
from pathlib import Path
import networkx as nx

sys.path.insert(0, str(Path(__file__).parent))

from models.gnn_models import GNNFactory
from models.graph_generator import DependencyGraph, SupplyChainDataset, create_npm_style_graph
from training.trainer import GNNTrainer


def main() -> int:
    print("=" * 80)
    print("GNN Supply Chain: End-to-End Detection Demo")
    print("=" * 80)

    # 1. Build a scale-free npm-style graph
    npm_graph = create_npm_style_graph(num_packages=100, num_features=24, seed=42)
    print(f"\n1. Built npm-style graph: {npm_graph.graph.number_of_nodes()} nodes, "
          f"{npm_graph.graph.number_of_edges()} edges, density={nx.density(npm_graph.graph):.4f}")

    # 2. Instantiate all GNN architectures
    print("\n2. GNN Architectures:")
    for model_type in ["scgnn", "gcn", "gat", "graphsage", "anomaly"]:
        model = GNNFactory.create(model_type, in_features=24, hidden_dim=64)
        params = sum(p.numel() for p in model.parameters())
        print(f"   {model_type.upper():<12} {params:,} parameters")

    # 3. Generate dataset and run a quick real training + evaluation pass
    print("\n3. Training SupplyChainGNN (SC-GNN) on temporal split (10 epochs)...")
    dataset = SupplyChainDataset(num_graphs=40, avg_nodes=50, attack_probability=0.35, num_features=24, seed=42)
    train_g, val_g, test_g = dataset.temporal_split(0.7, 0.15)

    model = GNNFactory.create("scgnn", in_features=24, hidden_dim=64, num_layers=3)
    trainer = GNNTrainer(model, lr=0.002)
    t0 = time.perf_counter()
    trainer.fit(train_g, val_g, epochs=10, batch_size=8, patience=5, seed=42)
    elapsed = time.perf_counter() - t0
    _, metrics = trainer.evaluate(test_g)

    print(f"   Trained in {elapsed:.2f}s | Test PR-AUC={metrics['pr_auc']:.3f} | "
          f"ROC-AUC={metrics['roc_auc']:.3f} | Recall@1%FPR={metrics['recall_at_1pct_fpr']:.3f}")

    print("\nNext Steps:")
    print("  python experiments/run_detection.py")
    print("  python experiments/attack_scenarios.py")
    print("  python experiments/scalability_test.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
