"""Explicit soft-label thresholding and undefined-metric handling."""

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    f1_score,
    ndcg_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(targets, scores, threshold: float = 0.5) -> dict[str, float | None]:
    targets, scores = np.asarray(targets, float), np.asarray(scores, float)
    if targets.shape != scores.shape or targets.ndim != 1 or not len(targets):
        raise ValueError("Expected equally sized nonempty one-dimensional arrays")
    if not 0 <= threshold <= 1 or not np.isfinite([targets, scores]).all():
        raise ValueError("Invalid metric inputs")
    if ((targets < 0) | (targets > 1) | (scores < 0) | (scores > 1)).any():
        raise ValueError("Metric scores must lie within [0, 1]")
    labels, predicted = targets >= threshold, scores >= threshold
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
        "average_precision": float(average_precision_score(labels, scores))
        if labels.any()
        else None,
        "pr_auc_trapezoid": float(auc(recall, precision)) if labels.any() else None,
    }


def ranking_metrics(targets, scores, k: int = 5, threshold: float = 0.5) -> dict:
    targets, scores = np.asarray(targets, float), np.asarray(scores, float)
    classification_metrics(targets, scores, threshold)  # shared validation
    if k < 1:
        raise ValueError("k must be positive")
    indices = np.argsort(-scores, kind="stable")[:k]
    varying = len(targets) > 1 and np.ptp(targets) > 0 and np.ptp(scores) > 0
    return {
        "spearman": float(spearmanr(targets, scores).statistic) if varying else None,
        "kendall_tau": float(kendalltau(targets, scores).statistic) if varying else None,
        "precision_at_k": float(np.mean(targets[indices] >= threshold)),
        "ndcg_at_k": float(ndcg_score([targets], [scores], k=k)) if len(targets) > 1 else None,
    }
