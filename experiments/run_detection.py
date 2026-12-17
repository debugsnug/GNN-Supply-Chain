"""
Main Supply Chain Attack Detection Benchmark.
Runs multi-seed training and evaluation of GNNs (SC-GNN, GCN, GAT, GraphSAGE, AnomalyGNN)
and tabular baselines (LogReg, RandomForest, HistGBM, TabularMLP) on temporal splits.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.gnn_models import GNNFactory
from models.graph_generator import SupplyChainDataset
from training.trainer import GNNTrainer
from training.anomaly_trainer import AnomalyTrainer
from evaluation.benchmark import run_tabular_baselines
from evaluation.metrics import compute_per_attack_metrics


def load_config(config_path: Path) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def aggregate_seed_metrics(seed_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = seed_metrics[0].keys()
    agg: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [m[k] for m in seed_metrics]
        agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return agg


def run_detection(config_path: Path = Path("config/gnn_config.yaml")) -> Dict:
    cfg = load_config(config_path)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    dcfg = cfg["data"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    num_seeds = int(cfg.get("num_seeds", 3))
    base_seed = int(cfg.get("seed", 42))

    gnn_types = ["scgnn", "gcn", "gat", "graphsage"]
    all_seed_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in gnn_types + ["anomaly"]}
    baseline_seed_metrics: Dict[str, List[Dict[str, float]]] = {}

    last_history = None
    last_per_attack = None
    last_roc_curves: Dict[str, tuple] = {}

    print("=" * 80)
    print("GNN Supply Chain Attack Detection Benchmark (Multi-Seed, Temporal Split)")
    print("=" * 80)

    for s_idx in range(num_seeds):
        seed = base_seed + s_idx
        dataset = SupplyChainDataset(
            num_graphs=dcfg["num_graphs"],
            avg_nodes=dcfg["avg_nodes"],
            attack_probability=dcfg["malicious_graph_ratio"],
            num_features=dcfg["num_features"],
            seed=seed,
        )
        train_graphs, val_graphs, test_graphs = dataset.temporal_split(
            train_ratio=dcfg["train_ratio"],
            val_ratio=dcfg["val_ratio"],
        )

        # 1. Tabular baselines (node features only)
        tab_results = run_tabular_baselines(train_graphs, test_graphs, seed=seed)
        for b_name, (b_metrics, y_t, y_p, _) in tab_results.items():
            baseline_seed_metrics.setdefault(b_name, []).append(b_metrics)
            if s_idx == 0 and b_name in ("HistGBM", "RandomForest"):
                last_roc_curves[b_name] = roc_curve(y_t, y_p)[:2]

        # 2. Supervised GNNs
        for m_type in gnn_types:
            kwargs = dict(
                in_features=dcfg["num_features"],
                hidden_dim=mcfg["hidden_dim"],
                num_classes=2,
                num_layers=mcfg["num_layers"],
                dropout=mcfg["dropout"],
                task="node",
            )
            if m_type == "gat":
                kwargs["num_heads"] = mcfg["num_heads"]

            model = GNNFactory.create(m_type, **kwargs)
            trainer = GNNTrainer(
                model=model,
                lr=tcfg["learning_rate"],
                weight_decay=tcfg["weight_decay"],
                edge_drop_prob=tcfg["augmentation"]["edge_drop_prob"],
                feature_mask_prob=tcfg["augmentation"]["feature_mask_prob"],
                use_class_weights=tcfg["use_class_weights"],
            )
            history = trainer.fit(
                train_graphs=train_graphs,
                val_graphs=val_graphs,
                epochs=tcfg["epochs"],
                batch_size=tcfg["batch_size"],
                patience=tcfg["patience"],
                seed=seed,
            )
            _, test_metrics = trainer.evaluate(test_graphs)
            all_seed_metrics[m_type].append(test_metrics)

            if s_idx == 0:
                y_t, y_p, atk_t = trainer.predict(test_graphs)
                last_roc_curves[m_type.upper()] = roc_curve(y_t, y_p)[:2]
                if m_type == "scgnn":
                    last_history = history
                    last_per_attack = compute_per_attack_metrics(y_t, y_p, atk_t)

        # 3. One-Class AnomalyGNN (trained only on clean graphs)
        anom_model = GNNFactory.create(
            "anomaly",
            in_features=dcfg["num_features"],
            hidden_dim=mcfg["hidden_dim"],
            latent_dim=mcfg["latent_dim"],
            num_layers=mcfg["num_layers"],
        )
        anom_trainer = AnomalyTrainer(anom_model, lr=tcfg["learning_rate"])
        anom_trainer.fit(train_graphs, epochs=max(20, tcfg["epochs"] // 2), batch_size=tcfg["batch_size"], seed=seed)
        anom_metrics = anom_trainer.evaluate(test_graphs)
        all_seed_metrics["anomaly"].append(anom_metrics)

    # Aggregate results
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, m_list in {**baseline_seed_metrics, **all_seed_metrics}.items():
        summary[name] = aggregate_seed_metrics(m_list)

    print(f"\n{'Model':<16} {'PR-AUC':<18} {'ROC-AUC':<18} {'F1':<18} {'Recall@1%FPR':<18}")
    print("-" * 88)
    for name, stats in summary.items():
        pr = f"{stats['pr_auc']['mean']:.3f} ± {stats['pr_auc']['std']:.3f}"
        roc = f"{stats['roc_auc']['mean']:.3f} ± {stats['roc_auc']['std']:.3f}"
        f1 = f"{stats['f1']['mean']:.3f} ± {stats['f1']['std']:.3f}"
        r1 = f"{stats['recall_at_1pct_fpr']['mean']:.3f} ± {stats['recall_at_1pct_fpr']['std']:.3f}"
        print(f"{name:<16} {pr:<18} {roc:<18} {f1:<18} {r1:<18}")

    with open(out_dir / "detection_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_attack_scgnn": last_per_attack}, f, indent=2)

    # Plot actual measured results
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: SC-GNN Training & Validation Loss
    if last_history:
        ep = range(1, len(last_history["train_loss"]) + 1)
        axes[0, 0].plot(ep, last_history["train_loss"], label="Train Loss", linewidth=2, color="#2ecc71")
        axes[0, 0].plot(ep, last_history["val_loss"], label="Val Loss", linewidth=2, color="#3498db")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Weighted Cross-Entropy Loss")
        axes[0, 0].set_title("SC-GNN Training & Validation Convergence", fontweight="bold")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Model Comparison (PR-AUC with std error bars)
    names = list(summary.keys())
    means = [summary[n]["pr_auc"]["mean"] for n in names]
    stds = [summary[n]["pr_auc"]["std"] for n in names]
    colors = ["#95a5a6" if n in baseline_seed_metrics else "#2980b9" for n in names]
    axes[0, 1].barh(names, means, xerr=stds, color=colors, alpha=0.85, edgecolor="black")
    axes[0, 1].set_xlabel("PR-AUC (mean ± std)")
    axes[0, 1].set_title("GNNs vs. Tabular Baselines (PR-AUC)", fontweight="bold")
    axes[0, 1].set_xlim([0.0, 1.05])
    axes[0, 1].grid(True, alpha=0.3, axis="x")

    # Plot 3: Per-Attack Type PR-AUC (SC-GNN)
    if last_per_attack:
        atks = list(last_per_attack.keys())
        atk_prs = [last_per_attack[a]["pr_auc"] for a in atks]
        axes[1, 0].bar(atks, atk_prs, color="#8e44ad", alpha=0.85, edgecolor="black")
        axes[1, 0].set_ylabel("PR-AUC")
        axes[1, 0].set_title("SC-GNN Per-Attack Type Detection", fontweight="bold")
        axes[1, 0].set_ylim([0.0, 1.05])
        axes[1, 0].grid(True, alpha=0.3, axis="y")
        plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=20, ha="right")

    # Plot 4: Low-FPR ROC Curves (0% to 10% FPR)
    for label, (fpr, tpr) in last_roc_curves.items():
        axes[1, 1].plot(fpr, tpr, linewidth=2, label=label)
    axes[1, 1].axvline(x=0.01, color="red", linestyle="--", linewidth=1.5, label="1% FPR")
    axes[1, 1].set_xlim([0.0, 0.10])
    axes[1, 1].set_ylim([0.0, 1.02])
    axes[1, 1].set_xlabel("False Positive Rate")
    axes[1, 1].set_ylabel("True Positive Rate (Recall)")
    axes[1, 1].set_title("Operational Low-FPR ROC Curve", fontweight="bold")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "gnn_supply_chain_results.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved results to {out_dir / 'detection_results.json'} and {out_dir / 'gnn_supply_chain_results.pdf'}")
    return summary


if __name__ == "__main__":
    run_detection()
