"""
Unit and integration tests for GNN Supply Chain pipeline.
"""

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.gnn_models import GNNFactory
from models.graph_generator import SupplyChainDataset, create_npm_style_graph
from training.trainer import GNNTrainer
from training.anomaly_trainer import AnomalyTrainer
from evaluation.benchmark import run_tabular_baselines
from evaluation.attack_simulation import create_zero_day_split


def test_npm_style_graph():
    g = create_npm_style_graph(num_packages=50, num_features=24, seed=1)
    data = g.get_torch_geometric_data()
    assert data.num_nodes == 50
    assert data.x.shape == (50, 24)
    assert data.edge_index.shape[0] == 2


def test_all_gnn_forward():
    g = create_npm_style_graph(num_packages=30, num_features=24, seed=2)
    data = g.get_torch_geometric_data()
    for m_type in ("scgnn", "gcn", "gat", "graphsage"):
        model = GNNFactory.create(m_type, in_features=24, hidden_dim=32, num_layers=2)
        logits, embed = model(data.x, data.edge_index)
        assert logits.shape == (30, 2)
        assert embed.shape == (30, 32)

    anom = GNNFactory.create("anomaly", in_features=24, hidden_dim=32, latent_dim=8)
    score, recon = anom(data.x, data.edge_index)
    assert score.shape == (30,)
    assert recon.shape == (30, 24)


def test_end_to_end_training_and_baselines():
    ds = SupplyChainDataset(num_graphs=20, avg_nodes=30, attack_probability=0.4, num_features=24, seed=3)
    tr, val, te = ds.temporal_split(0.6, 0.2)

    model = GNNFactory.create("scgnn", in_features=24, hidden_dim=32, num_layers=2)
    trainer = GNNTrainer(model, lr=0.005)
    trainer.fit(tr, val, epochs=3, batch_size=8, patience=3, seed=3)
    _, metrics = trainer.evaluate(te)
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0

    anom = GNNFactory.create("anomaly", in_features=24, hidden_dim=32, latent_dim=8)
    anom_trainer = AnomalyTrainer(anom)
    anom_trainer.fit(tr, epochs=3, batch_size=8, seed=3)
    anom_m = anom_trainer.evaluate(te)
    assert 0.0 <= anom_m["roc_auc"] <= 1.0

    tab = run_tabular_baselines(tr, te, seed=3)
    assert "RandomForest" in tab and "HistGBM" in tab


def test_zero_day_split():
    tr, val, te = create_zero_day_split("transitive_injection", num_train_graphs=15, num_test_graphs=10, avg_nodes=30, seed=4)
    assert len(tr) > 0 and len(val) > 0 and len(te) > 0
    for g in tr + val:
        assert g.attack_type != "transitive_injection"


if __name__ == "__main__":
    test_npm_style_graph()
    test_all_gnn_forward()
    test_end_to_end_training_and_baselines()
    test_zero_day_split()
    print("All tests passed.")
