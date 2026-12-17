"""
Real Wall-Clock Scalability & Memory Benchmark on npm-style dependency graphs.
Measures actual PyTorch inference latency (ms) and peak allocated memory (MB)
across graph sizes from 100 to 100,000 packages.
"""

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.gnn_models import GNNFactory
from models.graph_generator import create_npm_style_graph


def measure_inference(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, repeats: int = 3) -> tuple:
    """Measure median inference latency (ms) and peak Python/PyTorch CPU memory (MB)."""
    model.eval()
    with torch.no_grad():
        # Warm-up pass
        _ = model(x, edge_index)

        tracemalloc.start()
        times_ms: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = model(x, edge_index)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    times_ms.sort()
    return float(times_ms[len(times_ms) // 2]), float(peak_bytes) / (1024.0 * 1024.0)


def scalability_test() -> Dict:
    print("=" * 80)
    print("GNN Supply Chain: Real Wall-Clock Scalability Testing")
    print("=" * 80)

    graph_sizes = [100, 500, 1000, 5000, 10000, 50000, 100000]
    model_types = ["scgnn", "gcn", "gat", "graphsage"]
    results: Dict[str, Dict[str, List[float]]] = {
        m: {"times_ms": [], "memory_mb": []} for m in model_types
    }

    models = {
        m: GNNFactory.create(m, in_features=24, hidden_dim=64, num_layers=3)
        for m in model_types
    }

    print(f"\n{'Nodes':<10} {'Edges':<10} {'SC-GNN (ms)':<14} {'GCN (ms)':<14} {'GAT (ms)':<14} {'SAGE (ms)':<14}")
    print("-" * 76)

    for size in graph_sizes:
        dep_graph = create_npm_style_graph(num_packages=size, num_features=24, seed=42)
        data = dep_graph.get_torch_geometric_data()
        repeats = 3 if size <= 10000 else 1

        row_times = {}
        for m in model_types:
            t_ms, mem_mb = measure_inference(models[m], data.x, data.edge_index, repeats=repeats)
            results[m]["times_ms"].append(t_ms)
            results[m]["memory_mb"].append(mem_mb)
            row_times[m] = t_ms

        print(
            f"{size:<10,} {data.num_edges:<10,} "
            f"{row_times['scgnn']:<14.2f} {row_times['gcn']:<14.2f} "
            f"{row_times['gat']:<14.2f} {row_times['graphsage']:<14.2f}"
        )

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "scalability_results.json", "w", encoding="utf-8") as f:
        json.dump({"graph_sizes": graph_sizes, "results": results}, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"scgnn": "#8e44ad", "gcn": "#3498db", "gat": "#e74c3c", "graphsage": "#2ecc71"}

    for m in model_types:
        axes[0].loglog(graph_sizes, results[m]["times_ms"], marker="o", linewidth=2, label=m.upper(), color=colors[m])
        axes[1].loglog(graph_sizes, results[m]["memory_mb"], marker="s", linewidth=2, label=m.upper(), color=colors[m])

    axes[0].set_xlabel("Graph Size (# packages)")
    axes[0].set_ylabel("Measured Inference Time (ms, log scale)")
    axes[0].set_title("Wall-Clock Inference Latency Scaling", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, which="both")

    axes[1].set_xlabel("Graph Size (# packages)")
    axes[1].set_ylabel("Peak Traced Memory (MB, log scale)")
    axes[1].set_title("Memory Overhead Scaling", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(out_dir / "gnn_scalability_results.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved scalability results to {out_dir / 'scalability_results.json'} and {out_dir / 'gnn_scalability_results.pdf'}")
    return results


if __name__ == "__main__":
    scalability_test()
