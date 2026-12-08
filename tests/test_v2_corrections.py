"""Regression tests verifying all Priority 1 & Priority 2 v2 corrections.

Verifies:
  1. Cooldown counter is strictly preserved after post-adaptation reference refresh.
  2. Calibrated window-level entropy std does NOT collapse after reference refresh.
  3. Gradual drift has strictly zero perturbation before t0 and triggers 0 pre-drift alarms.
  4. 5-way disjoint splits and non-overlapping stream windows have strictly 0.0% sample overlap.
  5. Pure unseen-attack stream applies zero synthetic covariate shift.
"""

from __future__ import annotations

import numpy as np

from src.adaptation.updater import AdaptationConfig
from src.data.disjoint_splits import make_disjoint_five_way_split, verify_stream_disjointness
from src.drift.detectors import HybridLabelFreeDriftDetector
from src.drift.drift_simulator import build_controlled_stream, build_disjoint_unseen_attack_stream
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.original_dliid import DNNBiLSTM
from src.utils.reproducibility import configure_quantization_engine


def test_cooldown_enforced_after_adaptation_and_reference_refresh() -> None:
    """Regression test for cooldown reset bug: consecutive shifted windows must respect cooldown_windows."""
    configure_quantization_engine()
    rng = np.random.default_rng(42)
    X_ref = rng.normal(0.0, 1.0, size=(2000, 12)).astype(np.float32)
    y_ref = (X_ref[:, 0] > 0).astype(np.int64)
    X_rep = rng.normal(0.0, 1.0, size=(1000, 12)).astype(np.float32)
    y_rep = (X_rep[:, 0] > 0).astype(np.int64)

    model = DNNBiLSTM(12, 32, 1, 2, original_double_softmax=False)
    cfg = AdaptationConfig(label_budget_per_trigger=60, adapt_epochs=2)
    fw = AdaptiveDLIIDFramework(
        fp32_model=model,
        drift_mode="hybrid_label_free",
        adapt_cfg=cfg,
        replay_max_size=500,
        use_replay=True,
        seed=42,
    )
    assert fw.lf_detector_ is not None
    fw.lf_detector_.cooldown_windows = 1
    fw.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)
    calibrated_ent_std = fw.lf_detector_.ent_std_ref_

    # Feed 4 severely shifting consecutive windows (+3, +6, +9, +12 mean shifts)
    adapted_windows = []
    for w in range(4):
        shift = 3.0 * (w + 1)
        Xw = rng.normal(shift, 1.0, size=(800, 12)).astype(np.float32)
        yw = (Xw[:, 0] > shift).astype(np.int64)
        res = fw.process_window(w, Xw, yw, regime_label=f"shift_{w}", is_true_drift_point=True)
        if res["adapted"]:
            adapted_windows.append(w)

    # Must NEVER adapt on consecutive windows when cooldown_windows == 1
    assert len(adapted_windows) >= 1, "Expected at least one adaptation on severe shift"
    for i in range(1, len(adapted_windows)):
        gap = adapted_windows[i] - adapted_windows[i - 1]
        assert gap > 1, f"COOLDOWN VIOLATION: consecutive adaptations at windows {adapted_windows}"

    # Calibrated entropy std must be preserved (never collapsed!)
    assert fw.lf_detector_.ent_std_ref_ == calibrated_ent_std


def test_detector_fit_reference_preserves_cooldown_when_requested() -> None:
    """Direct unit test of HybridLabelFreeDriftDetector.fit_reference(reset_cooldown=False)."""
    rng = np.random.default_rng(7)
    X_ref = rng.normal(0.0, 1.0, size=(1200, 8)).astype(np.float32)
    Z_ref = rng.normal(0.0, 1.0, size=(1200, 16)).astype(np.float32)
    P_ref = np.tile(np.array([[0.9, 0.1]]), (1200, 1))

    det = HybridLabelFreeDriftDetector(mode="hybrid", cooldown_windows=2)
    det.fit_reference(X_ref, Z_ref, P_ref, calibrate_thresholds=True, seed=7, reset_cooldown=True)
    orig_ent_std = det.ent_std_ref_

    # Severe shift at w=0 triggers alarm -> windows_since_alarm_ becomes 0
    X_s1 = rng.normal(4.0, 1.0, size=(600, 8)).astype(np.float32)
    Z_s1 = rng.normal(4.0, 1.0, size=(600, 16)).astype(np.float32)
    P_s1 = np.tile(np.array([[0.5, 0.5]]), (600, 1))
    r0 = det.detect(X_s1, Z_s1, P_s1, seed=10)
    assert r0["drift_detected"] is True
    assert det.windows_since_alarm_ == 0

    # Refresh reference WITHOUT resetting cooldown
    det.fit_reference(X_s1, Z_s1, P_s1, calibrate_thresholds=False, seed=10, reset_cooldown=False, preserve_calibrated_ent_std=True)
    assert det.windows_since_alarm_ == 0
    assert det.ent_std_ref_ == orig_ent_std

    # Next 2 shifted windows (w=1, w=2) MUST be blocked by cooldown_windows=2
    for step, shift in [(1, 8.0), (2, 12.0)]:
        Xs = rng.normal(shift, 1.0, size=(600, 8)).astype(np.float32)
        Zs = rng.normal(shift, 1.0, size=(600, 16)).astype(np.float32)
        r = det.detect(Xs, Zs, P_s1, seed=10 + step)
        assert r["raw_alarm"] is True
        assert r["drift_detected"] is False, f"Cooldown failed to block alarm at step {step}"

    # Window 3 (windows_since_alarm_ == 3 > 2) must now be allowed to trigger!
    X_s3 = rng.normal(16.0, 1.0, size=(600, 8)).astype(np.float32)
    Z_s3 = rng.normal(16.0, 1.0, size=(600, 16)).astype(np.float32)
    r3 = det.detect(X_s3, Z_s3, P_s1, seed=13)
    assert r3["drift_detected"] is True


def test_gradual_drift_zero_before_onset_and_no_pre_drift_alarms() -> None:
    """Gradual drift must apply zero shift before t0 and raise zero false alarms pre-drift."""
    rng = np.random.default_rng(42)
    X_ref = rng.normal(0.0, 1.0, size=(4000, 20)).astype(np.float32)
    X_pool = rng.normal(0.0, 1.0, size=(12000, 20)).astype(np.float32)
    y_pool = rng.integers(0, 2, size=12000)

    wins, meta = build_controlled_stream(
        X_pool, y_pool, None, scenario="gradual_covariate",
        n_windows=12, window_size=800, seed=42, disjoint_windows=True,
    )
    t0 = meta["drift_start_window"]
    assert t0 == 4

    # Pre-drift windows must have exact regime 'pre_drift' and zero shift
    for w in wins[:t0]:
        assert w.regime_label == "pre_drift"
        assert w.drift_type == "stationary"
        assert abs(float(np.mean(w.X))) < 0.08

    # Verify detector fires ZERO alarms before t0
    det = HybridLabelFreeDriftDetector(mode="hybrid", cooldown_windows=1)
    P_ref = np.tile(np.array([[0.9, 0.1]]), (len(X_ref), 1))
    det.fit_reference(X_ref, X_ref, P_ref, calibrate_thresholds=True, seed=42)
    for w in wins[:t0]:
        P_w = np.tile(np.array([[0.9, 0.1]]), (len(w.X), 1))
        r = det.detect(w.X, w.X, P_w, seed=42 + w.window_id)
        assert r["drift_detected"] is False, f"Pre-drift false alarm on gradual window {w.window_id}"


def test_five_way_disjoint_split_and_non_overlapping_streams() -> None:
    """Verify programmatic 0.0% overlap across train/val/ref/replay/stream and across stream windows."""
    rng = np.random.default_rng(123)
    N = 20000
    X = rng.normal(size=(N, 10)).astype(np.float32)
    y = rng.integers(0, 2, size=N)
    ids = np.arange(100000, 100000 + N, dtype=np.int64)

    split = make_disjoint_five_way_split(y, seed=123, sample_ids=ids)
    audit = split.verify()
    assert audit["all_zero_overlap"] is True

    # Map global IDs back to positional rows for stream pool
    pos_stream = split.stream_pool_idx - 100000
    wins, _ = build_controlled_stream(
        X[pos_stream], y[pos_stream], None,
        scenario="sudden_covariate", n_windows=6, window_size=500,
        seed=123, pool_sample_ids=split.stream_pool_idx, disjoint_windows=True,
    )
    stream_audit = verify_stream_disjointness(
        wins,
        {
            "train": split.train_idx,
            "val": split.val_idx,
            "ref_cal": split.ref_cal_idx,
            "replay_init": split.replay_init_idx,
        },
    )
    assert stream_audit["verified_leak_free"] is True
    assert stream_audit["inter_window_duplicates"] == 0


def test_pure_unseen_attack_stream_is_disjoint_and_zero_covariate_shift() -> None:
    """Pure unseen-attack stream must have 0% overlap and leave Normal flow distribution unshifted."""
    rng = np.random.default_rng(99)
    Xn = rng.normal(0.0, 1.0, size=(6000, 12)).astype(np.float32)
    Xk = rng.normal(1.0, 1.0, size=(4000, 12)).astype(np.float32)
    Xu = rng.normal(-1.5, 1.0, size=(4000, 12)).astype(np.float32)
    wins, meta = build_disjoint_unseen_attack_stream(
        Xn, np.arange(0, 6000),
        Xk, np.arange(10000, 14000),
        Xu, np.arange(20000, 24000),
        n_windows=12, window_size=600, covariate_intensity=0.0, seed=99,
    )
    assert meta["covariate_intensity"] == 0.0
    audit = verify_stream_disjointness(wins, {"dummy_train": np.arange(50000, 51000)})
    assert audit["verified_leak_free"] is True
    # Normal samples in post-drift windows remain centered around 0.0 (unshifted!)
    post_normals = np.concatenate([w.X[w.y == 0] for w in wins[4:]], axis=0)
    assert abs(float(np.mean(post_normals))) < 0.06
