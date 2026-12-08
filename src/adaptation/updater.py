"""Drift-triggered selective replay updater with proximal regularization and atomic INT8 re-quantization."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.adaptation.replay import ClassBalancedReplayBuffer
from src.drift.detectors import compute_prediction_entropy
from src.models.original_dliid import measure_model_size_kb, quantize_dliid_dynamic


@dataclass
class AdaptationConfig:
    """Hyperparameters governing selective online adaptation of A-DL-IID."""

    label_budget_per_trigger: int = 300   # Max analyst-labeled samples requested per drift event
    replay_ratio: float = 1.5             # Replay samples = replay_ratio * new_labeled_samples
    adapt_epochs: int = 6
    adapt_batch_size: int = 64
    adapt_lr: float = 5e-4
    proximal_lambda: float = 1e-3         # L2 weight-anchoring against forgetting
    selection_strategy: str = "uncertainty_stratified"  # 'uncertainty_stratified', 'random', 'pseudo_label'
    pseudo_conf_threshold: float = 0.90   # Used only in zero-label self-training ablation
    quantize_linear: bool = False         # False matches Khan et al. {nn.LSTM}; True quantizes LSTM+Linear


def select_query_samples(
    X_win: np.ndarray,
    probs_win: np.ndarray,
    budget: int,
    strategy: str = "uncertainty_stratified",
    seed: int = 42,
) -> np.ndarray:
    """Select indices from a drifted window for bounded analyst labeling.

    'uncertainty_stratified' combines 60% highest-entropy boundary samples with
    40% uniform random samples from the window to preserve unbiased distribution coverage.
    """
    n = len(X_win)
    if budget >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    if strategy == "random":
        return rng.choice(n, size=budget, replace=False)

    ent = compute_prediction_entropy(probs_win)
    n_unc = int(0.6 * budget)
    n_rand = budget - n_unc
    top_unc = np.argsort(-ent)[:n_unc]
    rem = np.setdiff1d(np.arange(n), top_unc)
    rand_pick = rng.choice(rem, size=min(n_rand, len(rem)), replace=False)
    return np.concatenate([top_unc, rand_pick])


def adapt_dliid_model(
    fp32_model: nn.Module,
    X_new: np.ndarray,
    y_new: np.ndarray,
    replay_buffer: ClassBalancedReplayBuffer | None,
    cfg: AdaptationConfig,
    seed: int = 42,
) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Fine-tune FP32 shadow model on drifted samples + class-balanced replay and re-quantize to INT8.

    Returns:
        (updated_fp32_model, updated_int8_model, overhead_metrics)
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)

    # Anchor parameters before update for proximal stability regularization
    anchor_params = {
        name: param.detach().clone()
        for name, param in fp32_model.named_parameters()
        if param.requires_grad
    }

    if replay_buffer is not None and replay_buffer.total_samples() > 0:
        n_rep = max(int(len(y_new) * cfg.replay_ratio), 128)
        X_rep, y_rep = replay_buffer.sample(n_rep)
        X_mix = np.concatenate([X_new, X_rep], axis=0)
        y_mix = np.concatenate([y_new, y_rep], axis=0)
    else:
        X_mix, y_mix = X_new, y_new

    # Inverse-frequency class weighting on the adaptation mini-batch to protect minority attacks
    n_classes = int(fp32_model.output_size)
    counts = np.bincount(y_mix.astype(np.int64), minlength=n_classes).astype(np.float64)
    weights = np.ones(n_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = (len(y_mix) / (np.sum(present) * counts[present])).astype(np.float32)
    weights = np.clip(weights, 0.5, 5.0)

    ds = TensorDataset(
        torch.as_tensor(X_mix, dtype=torch.float32),
        torch.as_tensor(y_mix, dtype=torch.long),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(ds, batch_size=cfg.adapt_batch_size, shuffle=True, generator=g)

    criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(fp32_model.parameters(), lr=cfg.adapt_lr)

    fp32_model.train()
    final_loss = 0.0
    for _ep in range(cfg.adapt_epochs):
        ep_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            out = fp32_model(bx)
            loss = criterion(out, by)
            if cfg.proximal_lambda > 0.0:
                prox = torch.tensor(0.0, dtype=torch.float32)
                for name, p in fp32_model.named_parameters():
                    if name in anchor_params:
                        prox = prox + torch.sum((p - anchor_params[name]) ** 2)
                loss = loss + 0.5 * cfg.proximal_lambda * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fp32_model.parameters(), max_norm=5.0)
            optimizer.step()
            ep_loss += loss.item() * len(by)
        final_loss = ep_loss / max(len(y_mix), 1)

    t_ft = time.perf_counter() - t0

    # Atomic post-adaptation INT8 dynamic re-quantization
    t_q0 = time.perf_counter()
    fp32_model.eval()
    int8_model = quantize_dliid_dynamic(fp32_model, quantize_linear=cfg.quantize_linear)
    t_quant = time.perf_counter() - t_q0

    if replay_buffer is not None:
        replay_buffer.add(X_new, y_new)

    overhead = {
        "finetune_time_sec": float(t_ft),
        "requantize_time_sec": float(t_quant),
        "total_adapt_time_sec": float(t_ft + t_quant),
        "n_new_samples": int(len(y_new)),
        "n_mix_samples": int(len(y_mix)),
        "final_adapt_loss": float(final_loss),
        "int8_size_kb": float(measure_model_size_kb(int8_model)),
        "replay_buffer_kb": float(replay_buffer.memory_kb()) if replay_buffer is not None else 0.0,
    }
    return fp32_model, int8_model, overhead
