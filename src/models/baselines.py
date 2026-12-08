"""Comparative ML and streaming IDS baselines (MLP, RF, XGBoost, LightGBM, River HAT)."""

from __future__ import annotations

import copy
import io
import pickle
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from river import forest as river_forest
from river import tree as river_tree
from sklearn.ensemble import RandomForestClassifier

from src.adaptation.replay import ClassBalancedReplayBuffer
from src.adaptation.updater import select_query_samples
from src.drift.detectors import HybridLabelFreeDriftDetector
from src.evaluation.metrics import compute_classification_metrics
from src.models.original_dliid import measure_model_size_kb
from src.models.trainer import evaluate_torch_model_full, train_torch_classifier


class CompactMLP(nn.Module):
    """Lightweight MLP baseline matching DNN-BiLSTM width without BiLSTM layer."""

    def __init__(self, input_size: int, output_size: int = 2) -> None:
        super().__init__()
        self.output_size = output_size
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def measure_pickle_size_kb(obj: Any) -> float:
    buf = io.BytesIO()
    pickle.dump(obj, buf)
    return buf.tell() / 1024.0


def fit_static_sklearn_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> dict[str, tuple[Any, float, float]]:
    """Train RandomForest, XGBoost, and LightGBM static baselines. Returns {name: (model, train_sec, size_kb)}."""
    results: dict[str, tuple[Any, float, float]] = {}

    # 1. Random Forest
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=16, random_state=seed, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    results["RandomForest"] = (rf, time.perf_counter() - t0, measure_pickle_size_kb(rf))

    # 2. XGBoost
    t0 = time.perf_counter()
    xgb_clf = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        eval_metric="logloss",
        verbosity=0,
    )
    xgb_clf.fit(X_train, y_train)
    results["XGBoost"] = (xgb_clf, time.perf_counter() - t0, measure_pickle_size_kb(xgb_clf))

    # 3. LightGBM
    t0 = time.perf_counter()
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=150,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_clf.fit(X_train, y_train)
    results["LightGBM"] = (lgb_clf, time.perf_counter() - t0, measure_pickle_size_kb(lgb_clf))

    return results


def evaluate_river_hat_stream(
    X_init: np.ndarray,
    y_init: np.ndarray,
    windows: list[Any],
    label_budget_per_window: int | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], float]:
    """Evaluate River HoeffdingAdaptiveTreeClassifier (ADWIN-based streaming baseline) prequentially."""
    hat = river_tree.HoeffdingAdaptiveTreeClassifier(seed=seed)
    rng = np.random.default_rng(seed)

    # Warm-start on bounded subset of initial training data (River processes 1 sample at a time)
    init_cap = min(len(X_init), 4000)
    idx_init = rng.choice(len(X_init), size=init_cap, replace=False) if len(X_init) > init_cap else np.arange(len(X_init))
    for i in idx_init:
        xi = {j: float(v) for j, v in enumerate(X_init[i])}
        hat.learn_one(xi, int(y_init[i]))

    window_logs: list[dict[str, Any]] = []
    for win in windows:
        t0 = time.perf_counter()
        preds = np.zeros(len(win.y), dtype=np.int64)
        probs = np.zeros((len(win.y), 2), dtype=np.float64)
        for idx_s in range(len(win.y)):
            xi = {j: float(v) for j, v in enumerate(win.X[idx_s])}
            p_dict = hat.predict_proba_one(xi)
            p1 = float(p_dict.get(1, 0.5))
            p0 = float(p_dict.get(0, 1.0 - p1))
            probs[idx_s] = [p0, p1]
            preds[idx_s] = 1 if p1 >= p0 else 0
        infer_ms = (time.perf_counter() - t0) * 1000.0
        metrics = compute_classification_metrics(win.y, preds, probs)

        # Online learn_one on budgeted or full window (post-evaluation, leak-free)
        t_up0 = time.perf_counter()
        n_learn = len(win.y) if label_budget_per_window is None else min(len(win.y), label_budget_per_window)
        learn_idx = rng.choice(len(win.y), size=n_learn, replace=False) if n_learn < len(win.y) else np.arange(len(win.y))
        for idx_s in learn_idx:
            xi = {j: float(v) for j, v in enumerate(win.X[idx_s])}
            hat.learn_one(xi, int(win.y[idx_s]))
        up_sec = time.perf_counter() - t_up0

        window_logs.append({
            "window_id": int(win.window_id),
            "regime": win.regime_label,
            "is_true_drift_point": bool(win.is_drift_point),
            "n_labels_used": int(n_learn),
            "adapt_time_sec": float(up_sec),
            "infer_ms_per_sample": float(infer_ms / max(len(win.y), 1)),
            **metrics,
        })

    size_kb = measure_pickle_size_kb(hat)
    return window_logs, size_kb


def train_river_hat_base(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    max_init_samples: int | None = None,
) -> tuple[Any, float, int]:
    """Train River HoeffdingAdaptiveTreeClassifier on full training split (or documented cap).

    Returns (trained_hat, train_sec, n_samples_trained).
    """
    hat = river_tree.HoeffdingAdaptiveTreeClassifier(seed=seed)
    rng = np.random.default_rng(seed)
    n_total = len(X_train)
    if max_init_samples is not None and n_total > max_init_samples:
        order = rng.choice(n_total, size=max_init_samples, replace=False)
    else:
        order = rng.permutation(n_total)

    t0 = time.perf_counter()
    for i in order:
        xi = {j: float(v) for j, v in enumerate(X_train[i])}
        hat.learn_one(xi, int(y_train[i]))
    train_sec = time.perf_counter() - t0
    return hat, float(train_sec), int(len(order))


def evaluate_river_hat_from_base(
    hat_base: Any,
    windows: list[Any],
    label_budget_per_window: int = 150,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], float]:
    """Prequentially evaluate a deep-copied full-train River HAT across stream windows."""
    hat = copy.deepcopy(hat_base)
    rng = np.random.default_rng(seed)
    window_logs: list[dict[str, Any]] = []

    for win in windows:
        t0 = time.perf_counter()
        preds = np.zeros(len(win.y), dtype=np.int64)
        probs = np.zeros((len(win.y), 2), dtype=np.float64)
        for idx_s in range(len(win.y)):
            xi = {j: float(v) for j, v in enumerate(win.X[idx_s])}
            p_dict = hat.predict_proba_one(xi)
            p1 = float(p_dict.get(1, 0.5))
            p0 = float(p_dict.get(0, 1.0 - p1))
            probs[idx_s] = [p0, p1]
            preds[idx_s] = 1 if p1 >= p0 else 0
        infer_ms = (time.perf_counter() - t0) * 1000.0
        metrics = compute_classification_metrics(win.y, preds, probs)

        t_up0 = time.perf_counter()
        n_learn = min(len(win.y), label_budget_per_window)
        learn_idx = rng.choice(len(win.y), size=n_learn, replace=False) if n_learn < len(win.y) else np.arange(len(win.y))
        for idx_s in learn_idx:
            xi = {j: float(v) for j, v in enumerate(win.X[idx_s])}
            hat.learn_one(xi, int(win.y[idx_s]))
        up_sec = time.perf_counter() - t_up0

        window_logs.append({
            "window_id": int(win.window_id),
            "regime": win.regime_label,
            "is_true_drift_point": bool(win.is_drift_point),
            "adapted": True,
            "n_labels_used": int(n_learn),
            "adapt_time_sec": float(up_sec),
            "infer_ms_per_sample": float(infer_ms / max(len(win.y), 1)),
            **metrics,
        })

    return window_logs, measure_pickle_size_kb(hat)


def evaluate_adaptive_gbdt_stream(
    base_clf: Any,
    kind: str,
    X_ref_cal: np.ndarray,
    X_replay_init: np.ndarray,
    y_replay_init: np.ndarray,
    windows: list[Any],
    label_budget_per_trigger: int = 300,
    replay_max_size: int = 4000,
    replay_ratio: float = 1.5,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], float]:
    """Drift-triggered adaptive XGBoost or LightGBM baseline with identical label-free monitor & replay.

    Uses the exact same HybridLabelFreeDriftDetector (feature-space KS + PSI + feature RBF-MMD + entropy),
    uncertainty-stratified budgeted querying (B=300), and ClassBalancedReplayBuffer as A-DL-IID so
    neural vs. GBDT adaptability is compared on strictly equal footing.
    """
    clf = copy.deepcopy(base_clf)
    replay = ClassBalancedReplayBuffer(max_size=replay_max_size, seed=seed)
    replay.add(X_replay_init, y_replay_init)

    det = HybridLabelFreeDriftDetector(mode="hybrid")
    p_ref = clf.predict_proba(X_ref_cal)
    det.fit_reference(
        X_ref_cal,
        X_ref_cal,
        p_ref,
        calibrate_thresholds=True,
        seed=seed,
        reset_cooldown=True,
        preserve_calibrated_ent_std=False,
    )

    logs: list[dict[str, Any]] = []
    for win in windows:
        t_inf0 = time.perf_counter()
        probs = clf.predict_proba(win.X)
        preds = np.argmax(probs, axis=1)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0
        metrics = compute_classification_metrics(win.y, preds, probs)

        t_mon0 = time.perf_counter()
        d_info = det.detect(win.X, win.X, probs, seed=seed + win.window_id)
        mon_ms = (time.perf_counter() - t_mon0) * 1000.0

        adapted = False
        n_labels = 0
        adapt_sec = 0.0
        if d_info["drift_detected"]:
            q_idx = select_query_samples(
                win.X, probs, budget=label_budget_per_trigger,
                strategy="uncertainty_stratified", seed=seed + win.window_id,
            )
            X_new, y_new = win.X[q_idx], win.y[q_idx]
            n_labels = int(len(q_idx))
            n_rep = max(int(n_labels * replay_ratio), 128)
            X_rep, y_rep = replay.sample(n_rep)
            X_mix = np.concatenate([X_new, X_rep], axis=0)
            y_mix = np.concatenate([y_new, y_rep], axis=0)

            t_ad0 = time.perf_counter()
            if kind == "xgboost":
                new_clf = xgb.XGBClassifier(
                    n_estimators=150, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8,
                    random_state=seed + win.window_id, n_jobs=-1,
                    eval_metric="logloss", verbosity=0,
                )
            elif kind == "lightgbm":
                new_clf = lgb.LGBMClassifier(
                    n_estimators=150, max_depth=8, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8,
                    random_state=seed + win.window_id, n_jobs=-1,
                    verbose=-1,
                )
            else:
                raise ValueError(f"Unsupported GBDT kind: {kind}")
            new_clf.fit(X_mix, y_mix)
            clf = new_clf
            adapt_sec = time.perf_counter() - t_ad0
            adapted = True
            replay.add(X_new, y_new)

            p_post = clf.predict_proba(win.X)
            det.fit_reference(
                win.X, win.X, p_post,
                calibrate_thresholds=False,
                seed=seed + win.window_id,
                reset_cooldown=False,
                preserve_calibrated_ent_std=True,
            )

        logs.append({
            "window_id": int(win.window_id),
            "regime": win.regime_label,
            "is_true_drift_point": bool(win.is_drift_point),
            "drift_detected": bool(d_info["drift_detected"]),
            "adapted": adapted,
            "n_labels_used": n_labels,
            "adapt_time_sec": float(adapt_sec),
            "infer_ms_per_sample": float(infer_ms / max(len(win.y), 1)),
            "monitor_ms_per_sample": float(mon_ms / max(len(win.y), 1)),
            **metrics,
        })

    return logs, measure_pickle_size_kb(clf)
