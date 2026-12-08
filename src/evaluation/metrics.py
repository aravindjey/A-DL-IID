"""Comprehensive classification, adaptation, and efficiency metrics for IDS evaluation."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    binary_pos_label: int = 1,
) -> dict[str, Any]:
    """Compute complete binary or multi-class IDS evaluation metrics."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    is_binary = len(classes) <= 2 and set(classes.tolist()).issubset({0, 1})

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if is_binary:
        metrics["precision"] = float(
            precision_score(y_true, y_pred, pos_label=binary_pos_label, zero_division=0)
        )
        metrics["recall"] = float(
            recall_score(y_true, y_pred, pos_label=binary_pos_label, zero_division=0)
        )
        metrics["f1"] = float(
            f1_score(y_true, y_pred, pos_label=binary_pos_label, zero_division=0)
        )
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        metrics["tn"] = int(tn)
        metrics["fp"] = int(fp)
        metrics["fn"] = int(fn)
        metrics["tp"] = int(tp)
        metrics["fpr"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        metrics["fnr"] = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        metrics["benign_recall"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        # Paper compatibility error metrics (reported alongside proper classification metrics)
        mse = float(mean_squared_error(y_true, y_pred))
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["mse"] = mse
        metrics["rmse"] = float(np.sqrt(mse))
        pos_mask = y_true != 0
        metrics["mape_pct"] = (
            float(np.mean(np.abs((y_true[pos_mask] - y_pred[pos_mask]) / y_true[pos_mask])) * 100.0)
            if np.any(pos_mask)
            else 0.0
        )

        if y_prob is not None:
            prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            if len(np.unique(y_true)) == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, prob_pos))
                metrics["pr_auc"] = float(average_precision_score(y_true, prob_pos))
            else:
                metrics["roc_auc"] = float("nan")
                metrics["pr_auc"] = float("nan")
    else:
        metrics["precision"] = metrics["macro_precision"]
        metrics["recall"] = metrics["macro_recall"]
        metrics["f1"] = metrics["macro_f1"]
        per_class_f1 = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
        per_class_rec = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
        metrics["per_class_f1"] = {int(c): float(v) for c, v in zip(classes, per_class_f1)}
        metrics["per_class_recall"] = {int(c): float(v) for c, v in zip(classes, per_class_rec)}
        if y_prob is not None and y_prob.ndim == 2 and y_prob.shape[1] == len(classes):
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            except ValueError:
                metrics["roc_auc"] = float("nan")

    return metrics


@torch.no_grad()
def benchmark_torch_inference(
    model: nn.Module,
    X_sample: np.ndarray,
    batch_size: int = 256,
    n_repeats: int = 5,
) -> dict[str, float]:
    """Measure CPU inference latency (ms/sample & ms/batch) and process RSS memory."""
    model.eval()
    x_tensor = torch.as_tensor(X_sample[: min(len(X_sample), 2048)], dtype=torch.float32)

    # Warmup
    _ = model(x_tensor[: min(len(x_tensor), batch_size)])

    latencies_per_sample_ms: list[float] = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        for start in range(0, len(x_tensor), batch_size):
            _ = model(x_tensor[start : start + batch_size])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_per_sample_ms.append(elapsed_ms / len(x_tensor))

    rss_mb = psutil.Process().memory_info().rss / (1024**2)
    return {
        "latency_ms_per_sample": float(np.median(latencies_per_sample_ms)),
        "latency_std_ms_per_sample": float(np.std(latencies_per_sample_ms)),
        "throughput_samples_per_sec": float(1000.0 / max(np.median(latencies_per_sample_ms), 1e-9)),
        "process_rss_mb": float(rss_mb),
    }
