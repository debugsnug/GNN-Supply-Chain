"""
Multi-seed Temporal Benchmark on Real PyPI OpenSSF Malicious Packages (ossf/malicious-packages)
paired with Real PyPI Dependency Subgraphs.
Evaluates:
  - Task A (Direct): Direct malicious package detection (same-ecosystem, degree-matched).
  - Task B (Transitive): Transitive downstream compromise detection across dependency chains.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.real_osv_loader import REAL_FEATURE_NAMES, build_real_osv_benchmark, extract_osv_sample_from_git
from models.gnn_models import GNNFactory
from training.trainer import GNNTrainer
from training.anomaly_trainer import AnomalyTrainer
from evaluation.benchmark import run_tabular_baselines


def aggregate_seed_metrics(seed_metrics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    return {
        k: {
            "mean": float(np.mean([m[k] for m in seed_metrics])),
            "std": float(np.std([m[k] for m in seed_metrics])),
        }
        for k in seed_metrics[0].keys()
    }


def _run_task(jsonl_path: Path, task_mode: str, num_seeds: int = 3, base_seed: int = 42) -> Dict:
    in_features = len(REAL_FEATURE_NAMES)
    gnn_types = ["scgnn", "gcn", "gat", "graphsage"]
    gnn_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in gnn_types + ["anomaly"]}
    tab_metrics: Dict[str, List[Dict[str, float]]] = {}

    for s_idx in range(num_seeds):
        seed = base_seed + s_idx
        train_g, val_g, test_g = build_real_osv_benchmark(
            jsonl_path=jsonl_path,
            num_graphs=100,
            subgraph_size=45,
            attack_probability=0.45,
            task_mode=task_mode,
            seed=seed,
        )

        for b_name, (b_m, _, _, _) in run_tabular_baselines(train_g, test_g, seed=seed).items():
            tab_metrics.setdefault(b_name, []).append(b_m)

        for m_type in gnn_types:
            kwargs = dict(in_features=in_features, hidden_dim=64, num_classes=2, num_layers=3, dropout=0.25)
            if m_type == "gat":
                kwargs["num_heads"] = 4
            model = GNNFactory.create(m_type, **kwargs)
            trainer = GNNTrainer(model, lr=0.002, weight_decay=5e-4, use_class_weights=True)
            trainer.fit(train_g, val_g, epochs=35, batch_size=16, patience=10, seed=seed)
            _, m = trainer.evaluate(test_g)
            gnn_metrics[m_type].append(m)

        anom = GNNFactory.create("anomaly", in_features=in_features, hidden_dim=64, latent_dim=16, num_layers=3)
        anom_trainer = AnomalyTrainer(anom, lr=0.002)
        anom_trainer.fit(train_g, epochs=25, batch_size=16, seed=seed)
        gnn_metrics["anomaly"].append(anom_trainer.evaluate(test_g))

    summary = {name: aggregate_seed_metrics(m_list) for name, m_list in {**tab_metrics, **gnn_metrics}.items()}
    print(f"\n--- Task: {task_mode.upper()} ---")
    print(f"{'Model':<16} {'PR-AUC':<18} {'ROC-AUC':<18} {'F1':<18} {'Recall@1%FPR':<18}")
    print("-" * 88)
    for name, stats in summary.items():
        pr = f"{stats['pr_auc']['mean']:.3f} ± {stats['pr_auc']['std']:.3f}"
        roc = f"{stats['roc_auc']['mean']:.3f} ± {stats['roc_auc']['std']:.3f}"
        f1 = f"{stats['f1']['mean']:.3f} ± {stats['f1']['std']:.3f}"
        r1 = f"{stats['recall_at_1pct_fpr']['mean']:.3f} ± {stats['recall_at_1pct_fpr']['std']:.3f}"
        print(f"{name:<16} {pr:<18} {roc:<18} {f1:<18} {r1:<18}")
    return summary


def run_real_benchmark(num_seeds: int = 3, base_seed: int = 42) -> Dict:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    jsonl_path = extract_osv_sample_from_git()

    print("=" * 88)
    print("PyPI-Only Real OSV Benchmark: Direct Detection vs. Transitive Compromise")
    print("=" * 88)

    direct_summary = _run_task(jsonl_path, "direct", num_seeds=num_seeds, base_seed=base_seed)
    transitive_summary = _run_task(jsonl_path, "transitive", num_seeds=num_seeds, base_seed=base_seed)

    payload = {"direct": direct_summary, "transitive": transitive_summary}
    with open(out_dir / "real_osv_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    tabular_names = {"LogReg", "RandomForest", "HistGBM", "TabularMLP"}

    for ax, (title, summary) in zip(
        axes,
        [
            ("Task A: Direct PyPI Malware Detection", direct_summary),
            ("Task B: Transitive Compromise Detection", transitive_summary),
        ],
    ):
        names = list(summary.keys())
        means = [summary[n]["pr_auc"]["mean"] for n in names]
        stds = [summary[n]["pr_auc"]["std"] for n in names]
        colors = ["#95a5a6" if n in tabular_names else "#2980b9" for n in names]
        ax.barh(names, means, xerr=stds, color=colors, alpha=0.85, edgecolor="black")
        ax.set_xlabel("PR-AUC (mean ± std)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim([0.0, 1.05])
        ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(out_dir / "real_osv_benchmark.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved results to {out_dir / 'real_osv_results.json'} and {out_dir / 'real_osv_benchmark.pdf'}")
    return payload


if __name__ == "__main__":
    run_real_benchmark()
