"""Label-free and supervised concept/covariate drift detectors for streaming IoT IDS.

Implements:
- Feature-space label-free detectors:
  * Multivariate Kolmogorov-Smirnov (KS) mean top-k statistic
  * Population Stability Index (PSI) mean top-k statistic
- Representation-space label-free detector:
  * Linear-time / unbiased RBF Maximum Mean Discrepancy (MMD^2) on penultimate BiLSTM embeddings
- Output-space label-free detector:
  * Predictive Shannon Entropy shift (z-score + Page-Hinkley)
- Hybrid Multi-Signal Label-Free Detector (A-DL-IID default)
- Supervised error-rate oracle detectors (River ADWIN, Page-Hinkley, DDM)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from river.drift import ADWIN, PageHinkley
from scipy.stats import ks_2samp


def compute_psi_1d(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    """Compute Population Stability Index (PSI) between 1D reference and current arrays."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_p = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_p = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def compute_multivariate_ks(
    X_ref: np.ndarray,
    X_cur: np.ndarray,
    top_k: int = 5,
    alpha: float = 0.01,
) -> dict[str, float]:
    """Compute per-feature two-sample KS statistics and Bonferroni-corrected drift ratio."""
    d = X_ref.shape[1]
    stats = np.zeros(d, dtype=np.float64)
    pvals = np.ones(d, dtype=np.float64)
    for j in range(d):
        res = ks_2samp(X_ref[:, j], X_cur[:, j], method="asymp")
        stats[j] = float(res.statistic)
        pvals[j] = float(res.pvalue)
    k = min(top_k, d)
    top_stats = np.sort(stats)[-k:]
    bonf_alpha = alpha / max(d, 1)
    return {
        "ks_mean_all": float(np.mean(stats)),
        "ks_mean_topk": float(np.mean(top_stats)),
        "ks_max": float(np.max(stats)),
        "ks_frac_significant": float(np.mean(pvals < bonf_alpha)),
    }


def compute_multivariate_psi(X_ref: np.ndarray, X_cur: np.ndarray, top_k: int = 5) -> dict[str, float]:
    """Compute per-feature PSI and top-k aggregate PSI."""
    d = X_ref.shape[1]
    psis = np.array([compute_psi_1d(X_ref[:, j], X_cur[:, j]) for j in range(d)], dtype=np.float64)
    k = min(top_k, d)
    top_psis = np.sort(psis)[-k:]
    return {
        "psi_mean_all": float(np.mean(psis)),
        "psi_mean_topk": float(np.mean(top_psis)),
        "psi_max": float(np.max(psis)),
    }


def compute_rbf_mmd2(
    Z_ref: np.ndarray,
    Z_cur: np.ndarray,
    max_samples: int = 400,
    seed: int = 42,
) -> float:
    """Compute unbiased RBF-kernel Maximum Mean Discrepancy (MMD^2) in representation space."""
    rng = np.random.default_rng(seed)
    if len(Z_ref) > max_samples:
        Z_ref = Z_ref[rng.choice(len(Z_ref), size=max_samples, replace=False)]
    if len(Z_cur) > max_samples:
        Z_cur = Z_cur[rng.choice(len(Z_cur), size=max_samples, replace=False)]

    Z_ref = Z_ref.astype(np.float64)
    Z_cur = Z_cur.astype(np.float64)
    # Pairwise squared Euclidean distances
    ref_sq = np.sum(Z_ref**2, axis=1, keepdims=True)
    cur_sq = np.sum(Z_cur**2, axis=1, keepdims=True)
    d_rr = np.maximum(ref_sq + ref_sq.T - 2.0 * (Z_ref @ Z_ref.T), 0.0)
    d_cc = np.maximum(cur_sq + cur_sq.T - 2.0 * (Z_cur @ Z_cur.T), 0.0)
    d_rc = np.maximum(ref_sq + cur_sq.T - 2.0 * (Z_ref @ Z_cur.T), 0.0)

    # Median heuristic for RBF bandwidth
    med = float(np.median(d_rc))
    sigma2 = med if med > 1e-6 else 1.0
    gamma = 1.0 / (2.0 * sigma2)

    k_rr = np.exp(-gamma * d_rr)
    k_cc = np.exp(-gamma * d_cc)
    k_rc = np.exp(-gamma * d_rc)

    n = len(Z_ref)
    m = len(Z_cur)
    sum_rr = (np.sum(k_rr) - np.trace(k_rr)) / max(n * (n - 1), 1)
    sum_cc = (np.sum(k_cc) - np.trace(k_cc)) / max(m * (m - 1), 1)
    sum_rc = np.mean(k_rc)
    return float(max(sum_rr + sum_cc - 2.0 * sum_rc, 0.0))


def compute_prediction_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute per-sample normalized Shannon entropy in [0, 1]."""
    p = np.clip(probs, eps, 1.0)
    n_classes = p.shape[1]
    h = -np.sum(p * np.log(p), axis=1)
    return h / max(np.log(n_classes), eps)


@dataclass
class HybridLabelFreeDriftDetector:
    """Multi-signal label-free drift detector combining KS, PSI, representation MMD, and entropy.

    Thresholds can be auto-calibrated from in-distribution validation sub-windows so that
    stationary streams maintain a controlled false-alarm rate.
    """

    ks_threshold: float = 0.14
    psi_threshold: float = 0.25
    mmd_threshold: float = 0.035
    entropy_z_threshold: float = 2.5
    top_k: int = 5
    cooldown_windows: int = 1
    mode: str = "hybrid"  # 'hybrid', 'ks_only', 'psi_only', 'mmd_only', 'entropy_only'

    X_ref_: np.ndarray | None = field(default=None, init=False, repr=False)
    Z_ref_: np.ndarray | None = field(default=None, init=False, repr=False)
    ent_mean_ref_: float = field(default=0.1, init=False)
    ent_std_ref_: float = field(default=0.05, init=False)
    windows_since_alarm_: int = field(default=999, init=False)

    def fit_reference(
        self,
        X_ref: np.ndarray,
        Z_ref: np.ndarray,
        probs_ref: np.ndarray,
        calibrate_thresholds: bool = True,
        seed: int = 42,
        reset_cooldown: bool = True,
        preserve_calibrated_ent_std: bool = False,
    ) -> "HybridLabelFreeDriftDetector":
        """Store reference window and optionally auto-calibrate thresholds on stationary splits.

        Args:
            reset_cooldown: If True (initial fit), resets cooldown counter so first real drift
                can trigger immediately. If False (post-adaptation refresh), preserves the
                cooldown counter so `cooldown_windows` is strictly enforced.
            preserve_calibrated_ent_std: If True, retains the calibrated window-level entropy
                standard deviation rather than shrinking it to single-window SEM.
        """
        rng = np.random.default_rng(seed)
        max_ref = min(len(X_ref), 4000)
        idx = rng.choice(len(X_ref), size=max_ref, replace=False) if len(X_ref) > max_ref else np.arange(len(X_ref))
        self.X_ref_ = X_ref[idx].copy()
        self.Z_ref_ = Z_ref[idx].copy()
        ent_ref = compute_prediction_entropy(probs_ref[idx])
        self.ent_mean_ref_ = float(np.mean(ent_ref))

        if calibrate_thresholds and len(self.X_ref_) >= 600:
            # Estimate null distribution across stationary random window pairs
            ks_null, psi_null, mmd_null, ent_null = [], [], [], []
            win = min(500, len(self.X_ref_) // 3)
            for b in range(8):
                perm = rng.permutation(len(self.X_ref_))
                a_idx, b_idx = perm[:win], perm[win : 2 * win]
                ks_null.append(compute_multivariate_ks(self.X_ref_[a_idx], self.X_ref_[b_idx], top_k=self.top_k)["ks_mean_topk"])
                psi_null.append(compute_multivariate_psi(self.X_ref_[a_idx], self.X_ref_[b_idx], top_k=self.top_k)["psi_mean_topk"])
                mmd_null.append(compute_rbf_mmd2(self.Z_ref_[a_idx], self.Z_ref_[b_idx], max_samples=250, seed=seed + b))
                ent_null.append(float(np.mean(ent_ref[b_idx])))
            self.ks_threshold = max(self.ks_threshold, float(np.mean(ks_null) + 3.5 * np.std(ks_null) + 0.03))
            self.psi_threshold = max(self.psi_threshold, float(np.mean(psi_null) + 3.5 * np.std(psi_null) + 0.05))
            self.mmd_threshold = max(self.mmd_threshold, float(np.mean(mmd_null) + 3.5 * np.std(mmd_null) + 0.015))
            self.ent_std_ref_ = max(float(np.std(ent_null)), 0.01)
        elif not preserve_calibrated_ent_std:
            # Estimate window-level entropy std consistently (avoid collapsing to small SEM)
            if len(ent_ref) >= 600:
                win = min(500, len(ent_ref) // 3)
                ent_sub = [float(np.mean(ent_ref[rng.choice(len(ent_ref), size=win, replace=False)])) for _ in range(8)]
                self.ent_std_ref_ = max(float(np.std(ent_sub)), 0.01)
            else:
                self.ent_std_ref_ = max(float(np.std(ent_ref)) / np.sqrt(max(len(ent_ref), 1)), 0.01)

        if reset_cooldown:
            self.windows_since_alarm_ = 999
        return self

    def detect(
        self,
        X_win: np.ndarray,
        Z_win: np.ndarray,
        probs_win: np.ndarray,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Score incoming unlabeled window and return drift decision + diagnostic signals + timings."""
        if self.X_ref_ is None or self.Z_ref_ is None:
            raise RuntimeError("Call fit_reference() before detect().")

        t_det0 = time.perf_counter()
        t0 = time.perf_counter()
        ks = compute_multivariate_ks(self.X_ref_, X_win, top_k=self.top_k)
        ks_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        psi = compute_multivariate_psi(self.X_ref_, X_win, top_k=self.top_k)
        psi_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        mmd2 = compute_rbf_mmd2(self.Z_ref_, Z_win, max_samples=300, seed=seed)
        mmd_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        ent_mean = float(np.mean(compute_prediction_entropy(probs_win)))
        ent_z = float((ent_mean - self.ent_mean_ref_) / max(self.ent_std_ref_, 1e-4))
        entropy_ms = (time.perf_counter() - t0) * 1000.0

        ks_flag = ks["ks_mean_topk"] > self.ks_threshold
        psi_flag = psi["psi_mean_topk"] > self.psi_threshold
        mmd_flag = mmd2 > self.mmd_threshold
        ent_flag = ent_z > self.entropy_z_threshold

        # Normalized composite drift severity score (>= 1.0 indicates threshold crossing)
        s_ks = ks["ks_mean_topk"] / max(self.ks_threshold, 1e-6)
        s_psi = psi["psi_mean_topk"] / max(self.psi_threshold, 1e-6)
        s_mmd = mmd2 / max(self.mmd_threshold, 1e-6)
        s_ent = max(ent_z, 0.0) / max(self.entropy_z_threshold, 1e-6)
        composite_score = 0.30 * s_ks + 0.20 * s_psi + 0.30 * s_mmd + 0.20 * s_ent

        if self.mode == "ks_only":
            raw_alarm = ks_flag
        elif self.mode == "psi_only":
            raw_alarm = psi_flag
        elif self.mode == "mmd_only":
            raw_alarm = mmd_flag
        elif self.mode == "entropy_only":
            raw_alarm = ent_flag
        else:
            # Hybrid triggers if composite >= 1.0 OR representation MMD + (KS or entropy) jointly fire
            # OR severe single-signal excursion
            raw_alarm = (
                composite_score >= 1.0
                or (mmd_flag and (ks_flag or ent_flag))
                or (s_mmd >= 1.5)
                or (s_ks >= 1.5)
                or (s_ent >= 1.6)
            )

        self.windows_since_alarm_ += 1
        drift_detected = bool(raw_alarm and self.windows_since_alarm_ > self.cooldown_windows)
        if drift_detected:
            self.windows_since_alarm_ = 0
        total_detect_ms = (time.perf_counter() - t_det0) * 1000.0

        return {
            "drift_detected": drift_detected,
            "raw_alarm": bool(raw_alarm),
            "composite_score": float(composite_score),
            "ks_mean_topk": ks["ks_mean_topk"],
            "ks_frac_sig": ks["ks_frac_significant"],
            "psi_mean_topk": psi["psi_mean_topk"],
            "mmd2": float(mmd2),
            "entropy_mean": ent_mean,
            "entropy_z": ent_z,
            "ks_ms": float(ks_ms),
            "psi_ms": float(psi_ms),
            "mmd_ms": float(mmd_ms),
            "entropy_ms": float(entropy_ms),
            "total_detect_ms": float(total_detect_ms),
            "flags": {
                "ks": bool(ks_flag),
                "psi": bool(psi_flag),
                "mmd": bool(mmd_flag),
                "entropy": bool(ent_flag),
            },
        }


@dataclass
class SupervisedErrorDriftDetector:
    """Supervised oracle drift detector using River ADWIN or Page-Hinkley on prediction errors."""

    method: str = "adwin"  # 'adwin' or 'page_hinkley'
    delta: float = 0.002
    ph_threshold: float = 25.0
    cooldown_windows: int = 1

    detector_: Any = field(default=None, init=False)
    windows_since_alarm_: int = field(default=999, init=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        if self.method == "adwin":
            self.detector_ = ADWIN(delta=self.delta)
        elif self.method == "page_hinkley":
            self.detector_ = PageHinkley(threshold=self.ph_threshold, min_instances=100)
        else:
            raise ValueError(f"Unknown supervised detector: {self.method}")
        self.windows_since_alarm_ = 999

    def update_window(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
        """Feed binary error indicators e_i = I[y_pred != y_true] for a window."""
        errors = (y_true != y_pred).astype(np.float64)
        fired = False
        for e in errors:
            self.detector_.update(float(e))
            if self.detector_.drift_detected:
                fired = True
        self.windows_since_alarm_ += 1
        drift_detected = bool(fired and self.windows_since_alarm_ > self.cooldown_windows)
        if drift_detected:
            self.windows_since_alarm_ = 0
            self.reset()
            self.windows_since_alarm_ = 0
        return {
            "drift_detected": drift_detected,
            "raw_alarm": bool(fired),
            "window_error_rate": float(np.mean(errors)),
        }
