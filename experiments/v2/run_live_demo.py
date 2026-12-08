"""Fast (~30s) Live End-to-End Demonstration on Real UNSW-NB15 Official Capture Shift.

Runs the real v2 pipeline (strictly read-only — never modifies results/v2_corrected/):
  1. Loads real UNSW-NB15 train & official test captures
  2. Creates & verifies a 5-way strictly disjoint split (0 overlaps, 0 duplicates)
  3. Trains DNN-BiLSTM (INT8) + XGBoost live on the disjoint train split
  4. Streams 18 non-overlapping windows (w=0..5 stationary -> w=6..17 official capture shift)
  5. Prints live window-by-window Macro-F1, drift score, alarm trigger, and adaptation recovery
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.adaptation.updater import AdaptationConfig
from src.data.disjoint_splits import make_disjoint_five_way_split, verify_stream_disjointness
from src.data.loaders import load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.drift.drift_simulator import StreamWindow
from src.evaluation.metrics import compute_classification_metrics
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.baselines import evaluate_adaptive_gbdt_stream, fit_static_sklearn_baselines
from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb
from src.models.trainer import train_torch_classifier
from src.utils.reproducibility import configure_quantization_engine, set_global_seed


def main() -> None:
    t_all = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    configure_quantization_engine()
    set_global_seed(42)

    print("=" * 84)
    print("  LIVE END-TO-END DEMO: Model-Agnostic Drift Detection & Selective Adaptation (v2)")
    print("  Dataset: Real UNSW-NB15 Official Train -> Official Test Capture Shift (Seed 42)")
    print("=" * 84)

    # 1. Load & verify zero-leakage 5-way disjoint splits
    tr_df, te_df = load_unsw_nb15(
        root / "data/raw/unsw_nb15/UNSW_NB15_training-set.csv",
        root / "data/raw/unsw_nb15/UNSW_NB15_testing-set.csv",
    )
    X_tr_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    X_te_df = strip_leaky_columns(te_df, extra_drop=["label", "attack_cat"])
    y_tr = tr_df["label"].to_numpy(dtype=np.int64)
    y_te = te_df["label"].to_numpy(dtype=np.int64)

    sp = make_disjoint_five_way_split(
        y_tr, seed=42, dataset_tag="UNSW_LiveDemo", sample_ids=np.arange(len(tr_df), dtype=np.int64)
    )
    cert = sp.verify()
    print(f"\n[Step 1] 5-Way Disjoint Split Verified (all_zero_overlap={cert['all_zero_overlap']}):")
    print(f"         train={cert['counts']['train']:,} | val={cert['counts']['val']:,} | "
          f"ref_cal={cert['counts']['ref_cal']:,} | replay_init={cert['counts']['replay_init']:,} | "
          f"stream_pool={cert['counts']['stream_pool']:,}")

    prep = TabularIDSPreprocessor()
    X_tr = prep.fit_transform(X_tr_df.iloc[sp.train_idx])
    X_va = prep.transform(X_tr_df.iloc[sp.val_idx])
    X_ref = prep.transform(X_tr_df.iloc[sp.ref_cal_idx[:4000]])
    X_rep = prep.transform(X_tr_df.iloc[sp.replay_init_idx[:4000]])
    y_rep = y_tr[sp.replay_init_idx[:4000]]
    X_sp, y_sp = prep.transform(X_tr_df.iloc[sp.stream_pool_idx]), y_tr[sp.stream_pool_idx]
    X_te = prep.transform(X_te_df)

    # 2. Build 18 strictly non-overlapping stream windows (1,500 flows each)
    rng = np.random.default_rng(42)
    p_sp, p_te = rng.permutation(len(X_sp)), rng.permutation(len(X_te))
    ids_te = np.arange(1_000_000, 1_000_000 + len(X_te), dtype=np.int64)
    wins: list[StreamWindow] = []
    for w in range(18):
        if w < 6:
            s = p_sp[w * 1500 : (w + 1) * 1500]
            wins.append(StreamWindow(w, X_sp[s], y_sp[s], None, "InDist_Train", False, "stationary", sample_ids=sp.stream_pool_idx[s]))
        else:
            s = p_te[(w - 6) * 1500 : (w - 5) * 1500]
            wins.append(StreamWindow(w, X_te[s], y_te[s], None, "Official_Shift", w == 6, "natural_capture_shift", sample_ids=ids_te[s]))

    scert = verify_stream_disjointness(
        wins,
        {"train": sp.train_idx, "val": sp.val_idx, "ref_cal": sp.ref_cal_idx, "replay_init": sp.replay_init_idx},
    )
    print(f"[Step 2] Stream Disjointness Verified: {scert['total_stream_samples']:,} unique flows, "
          f"{scert['inter_window_duplicates']} duplicates, 0 split overlaps.")

    # 3. Train base models live
    t_tr = time.perf_counter()
    print("\n[Step 3] Training base DNN-BiLSTM & XGBoost on disjoint train split...")
    base_nn = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    base_nn, _ = train_torch_classifier(
        base_nn, X_tr, y_tr[sp.train_idx], X_va, y_tr[sp.val_idx],
        epochs=8, batch_size=256, lr=1e-3, early_stopping_patience=4, seed=42,
    )
    sk = fit_static_sklearn_baselines(X_tr, y_tr[sp.train_idx], seed=42)
    xgb_clf, _, xgb_kb = sk["XGBoost"]
    print(f"         Base models trained in {time.perf_counter() - t_tr:.1f}s.")

    # 4. Stream windows live (test-before-adapt)
    cfg = AdaptationConfig(
        label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6,
        adapt_batch_size=64, adapt_lr=5e-4, proximal_lambda=1e-3,
        selection_strategy="uncertainty_stratified", quantize_linear=False,
    )
    fw_stat = AdaptiveDLIIDFramework(base_nn, drift_mode="static", adapt_cfg=cfg, use_replay=False, seed=42)
    fw_stat.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)

    fw_prop = AdaptiveDLIIDFramework(base_nn, drift_mode="hybrid_label_free", adapt_cfg=cfg, replay_max_size=4000, use_replay=True, seed=42)
    fw_prop.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)

    print("\n[Step 4] Live Prequential Stream Evaluation (Test-First, Zero Labels for Detection):")
    print(f"{'Win':>3} | {'Regime':14} | {'Static DL-IID':>13} | {'A-DL-IID (Ours)':>15} | {'Drift Score':>11} | {'Event'}")
    print("-" * 84)
    stat_post, prop_post = [], []
    prop_labels = 0
    for w in wins:
        ls = fw_stat.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point)
        lp = fw_prop.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point)
        prop_labels += int(lp["n_labels_used"])
        if w.window_id >= 6:
            stat_post.append(ls["macro_f1"])
            prop_post.append(lp["macro_f1"])
        ev = f">>> DRIFT ALARM -> ADAPTED (B=300, swap {lp['requantize_time_sec']*1000:.1f} ms) <<<" if lp["adapted"] else "stationary / no alarm"
        print(f"{w.window_id:>3} | {w.regime_label:14} | {ls['macro_f1']*100:>12.2f}% | {lp['macro_f1']*100:>14.2f}% | {lp['drift_composite_score']:>11.2f} | {ev}")

    # 5. Model-agnostic check: plug the EXACT SAME framework into XGBoost
    sxgb_post = []
    for w in wins[6:]:
        p = xgb_clf.predict_proba(w.X)
        sxgb_post.append(compute_classification_metrics(w.y, np.argmax(p, axis=1), p)["macro_f1"])
    axgb_logs, axgb_kb = evaluate_adaptive_gbdt_stream(
        xgb_clf, "xgboost", X_ref, X_rep, y_rep, wins,
        label_budget_per_trigger=300, replay_max_size=4000, replay_ratio=1.5, seed=42,
    )
    axgb_post = [l["macro_f1"] for l in axgb_logs[6:]]
    axgb_labels = sum(int(l["n_labels_used"]) for l in axgb_logs)

    nn_kb = float(measure_model_size_kb(fw_prop.int8_model_))
    print("\n" + "=" * 84)
    print("  LIVE POST-DRIFT RESULTS SUMMARY (Windows 6..17 — Official UNSW-NB15 Test Capture)")
    print("=" * 84)
    print(f"  Static DL-IID (INT8)    | Size: {nn_kb:6.1f} KB | Post-Drift Macro-F1: {np.mean(stat_post)*100:6.2f}% | Labels:    0")
    print(f"  A-DL-IID (Ours, INT8)   | Size: {nn_kb:6.1f} KB | Post-Drift Macro-F1: {np.mean(prop_post)*100:6.2f}% | Labels: {prop_labels:4d}  (+{(np.mean(prop_post)-np.mean(stat_post))*100:.2f} pp)")
    print(f"  Static XGBoost          | Size: {xgb_kb:6.1f} KB | Post-Drift Macro-F1: {np.mean(sxgb_post)*100:6.2f}% | Labels:    0")
    print(f"  Adaptive XGBoost (Ours) | Size: {axgb_kb:6.1f} KB | Post-Drift Macro-F1: {np.mean(axgb_post)*100:6.2f}% | Labels: {axgb_labels:4d}  (+{(np.mean(axgb_post)-np.mean(sxgb_post))*100:.2f} pp)")
    print("=" * 84)
    print(f"Total live demo runtime: {time.perf_counter() - t_all:.1f}s (frozen v2 files untouched).")


if __name__ == "__main__":
    main()
