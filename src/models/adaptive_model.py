"""End-to-end Adaptive Lightweight DNN-BiLSTM Framework (A-DL-IID).

Integrates:
  1. Deployed INT8 dynamically quantized DL-IID (~108-132 KB) for low-latency inference
  2. Compact FP32 shadow DNN-BiLSTM for fast selective updates
  3. Multi-signal label-free drift monitor (KS + PSI + representation MMD + entropy)
  4. Class-balanced reservoir replay + uncertainty-stratified budgeted labeling + proximal update
  5. Atomic post-adaptation INT8 re-quantization
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.adaptation.replay import ClassBalancedReplayBuffer
from src.adaptation.updater import AdaptationConfig, adapt_dliid_model, select_query_samples
from src.drift.detectors import HybridLabelFreeDriftDetector, SupervisedErrorDriftDetector
from src.evaluation.metrics import compute_classification_metrics
from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb, quantize_dliid_dynamic


@dataclass
class AdaptiveDLIIDFramework:
    """Orchestrates prequential (test-then-detect-then-adapt) deployment of A-DL-IID."""

    fp32_model: DNNBiLSTM
    drift_mode: str = "hybrid_label_free"  # 'static', 'periodic', 'hybrid_label_free', 'ks_only', 'mmd_only', 'entropy_only', 'supervised_adwin', 'supervised_ph'
    adapt_cfg: AdaptationConfig = field(default_factory=AdaptationConfig)
    replay_max_size: int = 4000
    periodic_interval: int = 4
    use_replay: bool = True
    seed: int = 42

    int8_model_: nn.Module = field(init=False, repr=False)
    replay_buffer_: ClassBalancedReplayBuffer | None = field(default=None, init=False, repr=False)
    lf_detector_: HybridLabelFreeDriftDetector | None = field(default=None, init=False, repr=False)
    sup_detector_: SupervisedErrorDriftDetector | None = field(default=None, init=False, repr=False)
    total_labels_queried_: int = field(default=0, init=False)
    total_adaptations_: int = field(default=0, init=False)
    total_adapt_time_sec_: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.fp32_model = copy.deepcopy(self.fp32_model).cpu().eval()
        self.int8_model_ = quantize_dliid_dynamic(
            self.fp32_model,
            quantize_linear=self.adapt_cfg.quantize_linear,
        )
        if self.use_replay:
            self.replay_buffer_ = ClassBalancedReplayBuffer(max_size=self.replay_max_size, seed=self.seed)

        if self.drift_mode in ("hybrid_label_free", "ks_only", "psi_only", "mmd_only", "entropy_only"):
            sub_mode = "hybrid" if self.drift_mode == "hybrid_label_free" else self.drift_mode
            self.lf_detector_ = HybridLabelFreeDriftDetector(mode=sub_mode)
        elif self.drift_mode == "supervised_adwin":
            self.sup_detector_ = SupervisedErrorDriftDetector(method="adwin")
        elif self.drift_mode == "supervised_ph":
            self.sup_detector_ = SupervisedErrorDriftDetector(method="page_hinkley")

    def _needs_embeddings(self) -> bool:
        return self.drift_mode in ("hybrid_label_free", "mmd_only")

    @torch.no_grad()
    def _infer_and_embed(
        self,
        X: np.ndarray,
        batch_size: int = 512,
        need_embeddings: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Run INT8 inference and (optionally) extract 128-d FP32 representations, timed separately."""
        self.int8_model_.eval()
        self.fp32_model.eval()
        t0 = time.perf_counter()
        probs_list: list[np.ndarray] = []
        for start in range(0, len(X), batch_size):
            bx = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32)
            logits = self.int8_model_(bx)
            probs_list.append(F.softmax(logits, dim=1).numpy())
        infer_ms = (time.perf_counter() - t0) * 1000.0
        probs = np.concatenate(probs_list, axis=0)
        preds = np.argmax(probs, axis=1)

        embed_ms = 0.0
        if need_embeddings:
            t_e0 = time.perf_counter()
            reps_list: list[np.ndarray] = []
            for start in range(0, len(X), batch_size):
                bx = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32)
                reps_list.append(self.fp32_model.extract_representation(bx).numpy())
            embed_ms = (time.perf_counter() - t_e0) * 1000.0
            reps = np.concatenate(reps_list, axis=0)
        else:
            reps = np.empty((len(X), 0), dtype=np.float32)
        return preds, probs, reps, infer_ms, embed_ms

    def initialize_reference(
        self,
        X_ref: np.ndarray,
        y_ref: np.ndarray | None = None,
        X_replay_init: np.ndarray | None = None,
        y_replay_init: np.ndarray | None = None,
    ) -> None:
        """Seed replay buffer and calibrate label-free drift monitor on strictly disjoint splits.

        If `X_replay_init` and `y_replay_init` are provided, replay memory is seeded strictly
        from that disjoint partition while `X_ref` (unlabeled) is used solely for drift calibration.
        """
        if self.replay_buffer_ is not None:
            if X_replay_init is not None and y_replay_init is not None:
                self.replay_buffer_.add(X_replay_init, y_replay_init)
            elif y_ref is not None:
                self.replay_buffer_.add(X_ref, y_ref)
        if self.lf_detector_ is not None:
            _, probs_ref, reps_ref, _, _ = self._infer_and_embed(
                X_ref, need_embeddings=True
            )
            self.lf_detector_.fit_reference(
                X_ref,
                reps_ref,
                probs_ref,
                calibrate_thresholds=True,
                seed=self.seed,
                reset_cooldown=True,
                preserve_calibrated_ent_std=False,
            )

    def process_window(
        self,
        window_id: int,
        X_win: np.ndarray,
        y_win: np.ndarray,
        regime_label: str = "",
        is_true_drift_point: bool = False,
    ) -> dict[str, Any]:
        """Prequential step: (1) Predict with INT8 model, (2) Monitor drift, (3) Selectively adapt."""
        t_win0 = time.perf_counter()
        # Step 1: Test-first inference (strictly zero leakage from current window!)
        need_emb = self._needs_embeddings() or (self.lf_detector_ is not None)
        preds, probs, reps, infer_ms, embed_ms = self._infer_and_embed(
            X_win, need_embeddings=need_emb
        )
        det_metrics = compute_classification_metrics(y_win, preds, probs)

        # Step 2: Drift detection (timed explicitly)
        t_mon0 = time.perf_counter()
        drift_info: dict[str, Any] = {"drift_detected": False, "composite_score": 0.0}
        if self.drift_mode == "static":
            trigger = False
        elif self.drift_mode == "periodic":
            trigger = (window_id > 0) and (window_id % self.periodic_interval == 0)
            drift_info["drift_detected"] = trigger
        elif self.lf_detector_ is not None:
            drift_info = self.lf_detector_.detect(X_win, reps, probs, seed=self.seed + window_id)
            trigger = bool(drift_info["drift_detected"])
        elif self.sup_detector_ is not None:
            drift_info = self.sup_detector_.update_window(y_win, preds)
            trigger = bool(drift_info["drift_detected"])
        else:
            trigger = False
        monitor_ms = (time.perf_counter() - t_mon0) * 1000.0
        total_pre_adapt_window_ms = (time.perf_counter() - t_win0) * 1000.0

        # Step 3: Selective adaptation if triggered
        adapt_overhead: dict[str, Any] = {
            "adapted": False,
            "total_adapt_time_sec": 0.0,
            "finetune_time_sec": 0.0,
            "requantize_time_sec": 0.0,
            "n_labels_used": 0,
            "int8_size_kb": float(measure_model_size_kb(self.int8_model_)),
        }
        if trigger:
            if self.adapt_cfg.selection_strategy == "pseudo_label":
                # Zero-label self-training ablation (uses high-confidence model predictions only)
                max_conf = np.max(probs, axis=1)
                confident = np.where(max_conf >= self.adapt_cfg.pseudo_conf_threshold)[0]
                if len(confident) >= 32:
                    if len(confident) > self.adapt_cfg.label_budget_per_trigger:
                        rng = np.random.default_rng(self.seed + window_id)
                        confident = rng.choice(confident, size=self.adapt_cfg.label_budget_per_trigger, replace=False)
                    X_adapt = X_win[confident]
                    y_adapt = preds[confident]  # Pseudo-labels (0 human labels!)
                    n_human_labels = 0
                else:
                    X_adapt, y_adapt, n_human_labels = None, None, 0
            else:
                q_idx = select_query_samples(
                    X_win, probs,
                    budget=self.adapt_cfg.label_budget_per_trigger,
                    strategy=self.adapt_cfg.selection_strategy,
                    seed=self.seed + window_id,
                )
                X_adapt = X_win[q_idx]
                y_adapt = y_win[q_idx]
                n_human_labels = len(q_idx)

            if X_adapt is not None and len(X_adapt) > 0:
                self.fp32_model, self.int8_model_, ov = adapt_dliid_model(
                    self.fp32_model,
                    X_adapt,
                    y_adapt,
                    self.replay_buffer_ if self.use_replay else None,
                    self.adapt_cfg,
                    seed=self.seed + window_id,
                )
                self.total_labels_queried_ += n_human_labels
                self.total_adaptations_ += 1
                self.total_adapt_time_sec_ += ov["total_adapt_time_sec"]
                adapt_overhead = {
                    "adapted": True,
                    "n_labels_used": int(n_human_labels),
                    **ov,
                }
                # Refresh reference distribution after adapting WITHOUT resetting cooldown
                # and WITHOUT collapsing calibrated entropy std!
                if self.lf_detector_ is not None:
                    _, probs_post, reps_post, _, _ = self._infer_and_embed(
                        X_win, need_embeddings=True
                    )
                    self.lf_detector_.fit_reference(
                        X_win,
                        reps_post,
                        probs_post,
                        calibrate_thresholds=False,
                        seed=self.seed + window_id,
                        reset_cooldown=False,
                        preserve_calibrated_ent_std=True,
                    )

        n_s = max(len(X_win), 1)
        return {
            "window_id": int(window_id),
            "regime": regime_label,
            "is_true_drift_point": bool(is_true_drift_point),
            "drift_detected": bool(drift_info.get("drift_detected", False)),
            "drift_raw_alarm": bool(drift_info.get("raw_alarm", False)),
            "drift_composite_score": float(drift_info.get("composite_score", 0.0)),
            "ks_mean_topk": float(drift_info.get("ks_mean_topk", 0.0)),
            "psi_mean_topk": float(drift_info.get("psi_mean_topk", 0.0)),
            "mmd2": float(drift_info.get("mmd2", 0.0)),
            "entropy_mean": float(drift_info.get("entropy_mean", 0.0)),
            "adapted": bool(adapt_overhead["adapted"]),
            "n_labels_used": int(adapt_overhead["n_labels_used"]),
            "adapt_time_sec": float(adapt_overhead["total_adapt_time_sec"]),
            "finetune_time_sec": float(adapt_overhead.get("finetune_time_sec", 0.0)),
            "requantize_time_sec": float(adapt_overhead.get("requantize_time_sec", 0.0)),
            "infer_ms_per_sample": float(infer_ms / n_s),
            "embed_ms_per_sample": float(embed_ms / n_s),
            "monitor_ms_per_sample": float(monitor_ms / n_s),
            "total_window_ms_per_sample": float(total_pre_adapt_window_ms / n_s),
            "int8_size_kb": float(adapt_overhead["int8_size_kb"]),
            **det_metrics,
        }
