"""Reusable PyTorch training and evaluation engine for DL-IID and neural baselines."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import benchmark_torch_inference, compute_classification_metrics
from src.models.original_dliid import count_parameters, measure_model_size_kb


def train_torch_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    class_weights: np.ndarray | None = None,
    device: torch.device | str = "cpu",
    early_stopping_patience: int | None = None,
    seed: int = 42,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a PyTorch tabular classifier with validation tracking and best-checkpoint restore."""
    torch.manual_seed(seed)
    model = model.to(device)

    train_ds = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.as_tensor(X_val, dtype=torch.float32),
        torch.as_tensor(y_val, dtype=torch.long),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=max(batch_size, 256), shuffle=False)

    w_tensor = (
        torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        if class_weights is not None
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=w_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    t0 = time.perf_counter()

    for _epoch in range(epochs):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * len(by)
            tr_correct += int((out.argmax(dim=1) == by).sum().item())
            tr_total += len(by)

        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                loss = criterion(out, by)
                va_loss_sum += loss.item() * len(by)
                va_correct += int((out.argmax(dim=1) == by).sum().item())
                va_total += len(by)

        tr_loss = tr_loss_sum / max(tr_total, 1)
        va_loss = va_loss_sum / max(va_total, 1)
        tr_acc = tr_correct / max(tr_total, 1)
        va_acc = va_correct / max(va_total, 1)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if early_stopping_patience is not None and no_improve >= early_stopping_patience:
                break

    train_time_sec = time.perf_counter() - t0
    if early_stopping_patience is not None:
        model.load_state_dict(best_state)

    meta = {
        "history": history,
        "train_time_sec": float(train_time_sec),
        "epochs_completed": len(history["train_loss"]),
        "best_val_loss": float(best_val_loss),
    }
    return model, meta


@torch.no_grad()
def predict_torch_classifier(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
    output_is_prob: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference returning (predicted_labels, class_probabilities)."""
    model.eval()
    probs_list: list[np.ndarray] = []
    n = len(X)
    for start in range(0, n, batch_size):
        bx = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32, device=device)
        out = model(bx)
        p = out if output_is_prob else F.softmax(out, dim=1)
        probs_list.append(p.cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def evaluate_torch_model_full(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_is_prob: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Compute detection, size, and latency metrics for a PyTorch model."""
    preds, probs = predict_torch_classifier(model, X_test, device=device, output_is_prob=output_is_prob)
    metrics = compute_classification_metrics(y_test, preds, probs)
    metrics["model_size_kb"] = float(measure_model_size_kb(model))
    metrics["n_params"] = int(count_parameters(model))
    perf = benchmark_torch_inference(model.cpu(), X_test)
    metrics.update(perf)
    return metrics
