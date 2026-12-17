"""
Ablation studies and Zero-Day Attack Generalization experiments.
1. Zero-day holdout: train on 3 attack types, evaluate on unseen 4th attack type.
2. Architectural ablations: Bidirectional vs. Unidirectional SC-GNN, and GNN depth (1, 2, 3 layers).
"""

import json
import sys
from pathlib import Path
from typing import Dict
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.gnn_models import GNNFactory
from models.graph_generator import SupplyChainDataset
from training.trainer import GNNTrainer
from training.anomaly_trainer import AnomalyTrainer
from evaluation.attack_simulation import create_zero_day_split
from evaluation.benchmark import run_tabular_baselines


def run_attack_scenarios(config_path: Path = Path("config/gnn_config.yaml")) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dcfg = cfg["data"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    held_out = cfg["evaluation"]["zero_day_held_out_attack"]
    seed = int(cfg["seed"])

    print("=" * 80)
    print(f"Experiment 1: Zero-Day Generalization (Held-Out Attack: {held_out})")
    print("=" * 80)

    tr_g, val_g, te_g = create_zero_day_split(
        held_out_attack=held_out,
        num_train_graphs=100,
        num_test_graphs=40,
        avg_nodes=dcfg["avg_nodes"],
        seed=seed,
    )

    zero_day_results: Dict[str, Dict[str, float]] = {}

    # Tabular baselines on zero-day
    for b_name, (b_metrics, _, _, _) in run_tabular_baselines(tr_g, te_g, seed=seed).items():
        zero_day_results[b_name] = b_metrics

    # Supervised GNNs on zero-day
    for m_type in ("scgnn", "gcn", "graphsage"):
        model = GNNFactory.create(
            m_type,
            in_features=dcfg["num_features"],
            hidden_dim=mcfg["hidden_dim"],
            num_layers=mcfg["num_layers"],
            dropout=mcfg["dropout"],
        )
        trainer = GNNTrainer(model, lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
        trainer.fit(tr_g, val_g, epochs=tcfg["epochs"], batch_size=tcfg["batch_size"], patience=tcfg["patience"], seed=seed)
        _, metrics = trainer.evaluate(te_g)
        zero_day_results[m_type] = metrics

    # One-class AnomalyGNN on zero-day
    anom = GNNFactory.create("anomaly", in_features=dcfg["num_features"], hidden_dim=mcfg["hidden_dim"], latent_dim=mcfg["latent_dim"])
    anom_trainer = AnomalyTrainer(anom, lr=tcfg["learning_rate"])
    anom_trainer.fit(tr_g, epochs=25, batch_size=tcfg["batch_size"], seed=seed)
    zero_day_results["anomaly"] = anom_trainer.evaluate(te_g)

    for name, m in zero_day_results.items():
        print(f"  {name:<15} PR-AUC={m['pr_auc']:.3f}  ROC-AUC={m['roc_auc']:.3f}  Recall@1%FPR={m['recall_at_1pct_fpr']:.3f}")

    print("\n" + "=" * 80)
    print("Experiment 2: SC-GNN Ablation Study (Directionality & Depth)")
    print("=" * 80)

    ds = SupplyChainDataset(
        num_graphs=dcfg["num_graphs"],
        avg_nodes=dcfg["avg_nodes"],
        attack_probability=dcfg["malicious_graph_ratio"],
        num_features=dcfg["num_features"],
        seed=seed,
    )
    tr_a, val_a, te_a = ds.temporal_split(dcfg["train_ratio"], dcfg["val_ratio"])

    ablation_configs = [
        ("SC-GNN (bidir, L=1)", dict(num_layers=1, bidirectional=True)),
        ("SC-GNN (bidir, L=2)", dict(num_layers=2, bidirectional=True)),
        ("SC-GNN (bidir, L=3)", dict(num_layers=3, bidirectional=True)),
        ("SC-GNN (unidir, L=3)", dict(num_layers=3, bidirectional=False)),
    ]
    ablation_results: Dict[str, Dict[str, float]] = {}

    for label, kw in ablation_configs:
        model = GNNFactory.create(
            "scgnn",
            in_features=dcfg["num_features"],
            hidden_dim=mcfg["hidden_dim"],
            dropout=mcfg["dropout"],
            **kw,
        )
        trainer = GNNTrainer(model, lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
        trainer.fit(tr_a, val_a, epochs=tcfg["epochs"], batch_size=tcfg["batch_size"], patience=tcfg["patience"], seed=seed)
        _, metrics = trainer.evaluate(te_a)
        ablation_results[label] = metrics
        print(f"  {label:<24} PR-AUC={metrics['pr_auc']:.3f}  ROC-AUC={metrics['roc_auc']:.3f}  F1={metrics['f1']:.3f}")

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    payload = {"zero_day": zero_day_results, "ablation": ablation_results}
    with open(out_dir / "ablation_and_zeroday.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    run_attack_scenarios()
