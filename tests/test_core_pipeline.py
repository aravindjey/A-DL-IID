"""Unit tests verifying core modules: leakage guards, quantization, drift detection, replay, and stats."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.adaptation.replay import ClassBalancedReplayBuffer
from src.adaptation.updater import AdaptationConfig, adapt_dliid_model
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.data.validation import assert_no_leakage_columns
from src.drift.detectors import HybridLabelFreeDriftDetector, compute_multivariate_ks, compute_rbf_mmd2
from src.drift.drift_simulator import build_controlled_stream
from src.evaluation.statistical_tests import paired_comparison, summarize_runs
from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb, quantize_dliid_dynamic


def test_leakage_guard_rejects_id_and_attack_cat() -> None:
    df = pd.DataFrame({"id": [1, 2], "dur": [0.1, 0.2], "attack_cat": ["Normal", "DoS"], "label": [0, 1]})
    with pytest.raises(ValueError):
        assert_no_leakage_columns(df.columns, forbidden_extra=["attack_cat", "label"])
    clean = strip_leaky_columns(df, extra_drop=["attack_cat", "label"])
    assert_no_leakage_columns(clean.columns, forbidden_extra=["attack_cat", "label"])
    assert list(clean.columns) == ["dur"]


def test_preprocessor_handles_inf_nan_and_unseen_categories() -> None:
    tr = pd.DataFrame({"proto": ["tcp", "udp", "tcp"], "rate": [10.0, np.inf, np.nan]})
    te = pd.DataFrame({"proto": ["icmp", "tcp"], "rate": [-np.inf, 20.0]})
    prep = TabularIDSPreprocessor()
    X_tr = prep.fit_transform(tr)
    X_te = prep.transform(te)
    assert np.all(np.isfinite(X_tr))
    assert np.all(np.isfinite(X_te))
    assert X_tr.shape == (3, 2) and X_te.shape == (2, 2)


def test_dliid_forward_and_int8_quantization_reduces_size() -> None:
    model = DNNBiLSTM(input_size=20, hidden_size=64, lstm_layers=1, output_size=2)
    x = torch.randn(16, 20)
    out = model(x)
    assert out.shape == (16, 2)
    fp32_kb = measure_model_size_kb(model)
    q_model = quantize_dliid_dynamic(model, quantize_linear=False)
    int8_kb = measure_model_size_kb(q_model)
    assert int8_kb < fp32_kb * 0.55
    q_out = q_model(x)
    assert q_out.shape == (16, 2)


def test_hybrid_drift_detector_separates_stationary_from_shifted() -> None:
    rng = np.random.default_rng(42)
    X_ref = rng.normal(0.0, 1.0, size=(2000, 10)).astype(np.float32)
    Z_ref = rng.normal(0.0, 1.0, size=(2000, 16)).astype(np.float32)
    p_ref = np.tile([0.95, 0.05], (2000, 1))

    det = HybridLabelFreeDriftDetector(cooldown_windows=0)
    det.fit_reference(X_ref, Z_ref, p_ref, calibrate_thresholds=True, seed=42)

    # Stationary test window
    X_stat = rng.normal(0.0, 1.0, size=(600, 10)).astype(np.float32)
    Z_stat = rng.normal(0.0, 1.0, size=(600, 16)).astype(np.float32)
    p_stat = np.tile([0.95, 0.05], (600, 1))
    res_stat = det.detect(X_stat, Z_stat, p_stat, seed=43)
    assert not res_stat["drift_detected"]

    # Strongly shifted test window
    X_shift = rng.normal(2.0, 1.5, size=(600, 10)).astype(np.float32)
    Z_shift = rng.normal(2.0, 1.5, size=(600, 16)).astype(np.float32)
    p_shift = np.tile([0.55, 0.45], (600, 1))
    res_shift = det.detect(X_shift, Z_shift, p_shift, seed=44)
    assert res_shift["drift_detected"]
    assert res_shift["composite_score"] > res_stat["composite_score"]


def test_replay_buffer_and_adaptation_roundtrip() -> None:
    rng = np.random.default_rng(7)
    buf = ClassBalancedReplayBuffer(max_size=200, seed=7)
    X_init = rng.normal(size=(300, 10)).astype(np.float32)
    y_init = np.array([0] * 250 + [1] * 50, dtype=np.int64)
    buf.add(X_init, y_init)
    assert buf.total_samples() <= 200
    Xs, ys = buf.sample(80)
    assert len(Xs) == len(ys) and len(np.unique(ys)) == 2

    model = DNNBiLSTM(input_size=10, hidden_size=64, lstm_layers=1, output_size=2)
    cfg = AdaptationConfig(adapt_epochs=2, label_budget_per_trigger=50)
    fp32_new, int8_new, ov = adapt_dliid_model(model, Xs[:50], ys[:50], buf, cfg, seed=7)
    assert ov["total_adapt_time_sec"] > 0
    assert ov["int8_size_kb"] < 160.0
    assert int8_new(torch.randn(4, 10)).shape == (4, 2)


def test_controlled_stream_and_statistical_tests() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 8)).astype(np.float32)
    y = rng.integers(0, 2, size=4000, dtype=np.int64)
    wins, meta = build_controlled_stream(X, y, None, scenario="sudden_covariate", n_windows=9, window_size=200, seed=0)
    assert len(wins) == 9
    assert sum(w.is_drift_point for w in wins) == 1

    comp = paired_comparison([0.90, 0.91, 0.89, 0.92, 0.90], [0.75, 0.74, 0.76, 0.75, 0.74])
    assert comp["significant_p05"]
    assert comp["cohens_d"] > 2.0
    s = summarize_runs([0.90, 0.91, 0.89, 0.92, 0.90])
    assert s["ci95_low"] < s["mean"] < s["ci95_high"]
