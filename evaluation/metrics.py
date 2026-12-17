"""
Security-focused evaluation metrics for imbalanced supply chain attack detection.
"""

from typing import Dict, List
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> float:
    """Compute maximum recall achievable at or below target_fpr."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = tpr[fpr <= target_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def fpr_at_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.90) -> float:
    """Compute minimum FPR incurred to achieve at least target_recall."""
    if len(np.unique(y_true)) < 2:
        return 1.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = fpr[tpr >= target_recall]
    return float(valid.min()) if len(valid) > 0 else 1.0


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute PR-AUC, ROC-AUC, F1, Precision, Recall, and low-FPR operational metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    has_both = len(np.unique(y_true)) >= 2
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both else 0.0
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else 0.5

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, y_score, target_fpr=0.01),
        "recall_at_0_5pct_fpr": recall_at_fpr(y_true, y_score, target_fpr=0.005),
        "fpr_at_90pct_recall": fpr_at_recall(y_true, y_score, target_recall=0.90),
    }


def compute_per_attack_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    node_attack_types: List[str],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Evaluate detection performance separately for each attack type vs benign nodes."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    atk_arr = np.asarray(node_attack_types)

    results: Dict[str, Dict[str, float]] = {}
    attack_names = sorted({a for a in node_attack_types if a != "none"})
    benign_mask = atk_arr == "none"

    for atk in attack_names:
        mask = benign_mask | (atk_arr == atk)
        if int((atk_arr == atk).sum()) == 0:
            continue
        results[atk] = compute_binary_metrics(y_true[mask], y_score[mask], threshold=threshold)

    return results
