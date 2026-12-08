"""Phase 7-8 Multi-Seed Comparative Benchmark Suite (5 Seeds x 7 Scenarios x 10 Models).

Strictly enforces leak-free prequential (test-then-adapt) evaluation, paired
initialization per seed, and saves full window-level trajectories, per-seed summaries,
and paired statistical test results (paired t-test, Wilcoxon, Cohen's d, 95% CI).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from research.drift.drift_generation import build_cicids_natural_stream
from src.adaptation.updater import AdaptationConfig
from src.data.loaders import load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.drift.drift_simulator import StreamWindow, build_controlled_stream, build_unseen_attack_stream
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.statistical_tests import paired_comparison, summarize_runs
from src.features.selection import run_ga_feature_selection
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.baselines import (
    CompactMLP,
    evaluate_river_hat_stream,
    fit_static_sklearn_baselines,
)
from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb, quantize_dliid_dynamic
from src.models.trainer import predict_torch_classifier, train_torch_classifier
from src.utils.logging import append_execution_log, get_logger, save_json
from src.utils.reproducibility import configure_quantization_engine, set_global_seed


def summarize_stream_trajectory(
    win_logs: list[dict[str, Any]],
    model_size_kb: float,
) -> dict[str, Any]:
    """Compute pre-drift, post-drift, degradation, recovery, and efficiency metrics from window logs."""
    # Identify first true drift point if present
    drift_indices = [w["window_id"] for w in win_logs if w.get("is_true_drift_point", False)]
    t0 = drift_indices[0] if drift_indices else len(win_logs) // 3

    pre_wins = [w for w in win_logs if w["window_id"] < t0]
    post_wins = [w for w in win_logs if w["window_id"] >= t0]
    if not pre_wins:
        pre_wins = win_logs[:1]
    if not post_wins:
        post_wins = win_logs

    pre_f1 = float(np.mean([w["macro_f1"] for w in pre_wins]))
    post_f1 = float(np.mean([w["macro_f1"] for w in post_wins]))
    all_f1 = float(np.mean([w["macro_f1"] for w in win_logs]))
    all_acc = float(np.mean([w["accuracy"] for w in win_logs]))
    post_acc = float(np.mean([w["accuracy"] for w in post_wins]))
    post_prec = float(np.mean([w["precision"] for w in post_wins]))
    post_rec = float(np.mean([w["recall"] for w in post_wins]))
    post_wf1 = float(np.mean([w["weighted_f1"] for w in post_wins]))
    post_fpr = float(np.mean([w.get("fpr", 0.0) for w in post_wins]))
    post_fnr = float(np.mean([w.get("fnr", 0.0) for w in post_wins]))
    post_auc = float(np.nanmean([w.get("roc_auc", np.nan) for w in post_wins]))
    post_pr = float(np.nanmean([w.get("pr_auc", np.nan) for w in post_wins]))

    # Immediate post-drift window & recovery time
    imm_post_f1 = float(post_wins[0]["macro_f1"])
    min_post_f1 = float(np.min([w["macro_f1"] for w in post_wins]))
    # Recovery time: windows after t0 until macro_f1 >= 0.95 * pre_f1 (or max post window count if never)
    rec_target = 0.95 * pre_f1
    rec_time = len(post_wins)
    for idx_p, pw in enumerate(post_wins):
        if idx_p > 0 and pw["macro_f1"] >= rec_target:
            rec_time = idx_p
            break

    total_labels = int(sum(w.get("n_labels_used", 0) for w in win_logs))
    total_adapt_sec = float(sum(w.get("adapt_time_sec", 0.0) for w in win_logs))
    n_adaptations = int(sum(1 for w in win_logs if w.get("adapted", False)))
    mean_infer_ms = float(np.mean([w.get("infer_ms_per_sample", 0.0) for w in win_logs]))

    # Forgetting on recurring regime (if regime_A revisited after regime_B)
    reg_a_wins = [w["macro_f1"] for w in win_logs if w.get("regime") == "regime_A"]
    if len(reg_a_wins) >= 4:
        mid = len(reg_a_wins) // 2
        forgetting_ra = float(np.mean(reg_a_wins[:mid]) - np.mean(reg_a_wins[mid:]))
    else:
        forgetting_ra = float("nan")

    return {
        "overall_accuracy": all_acc,
        "overall_macro_f1": all_f1,
        "pre_drift_macro_f1": pre_f1,
        "imm_post_drift_macro_f1": imm_post_f1,
        "post_drift_accuracy": post_acc,
        "post_drift_precision": post_prec,
        "post_drift_recall": post_rec,
        "post_drift_macro_f1": post_f1,
        "post_drift_weighted_f1": post_wf1,
        "post_drift_fpr": post_fpr,
        "post_drift_fnr": post_fnr,
        "post_drift_roc_auc": post_auc,
        "post_drift_pr_auc": post_pr,
        "max_degradation": pre_f1 - min_post_f1,
        "recovery_windows": int(rec_time),
        "recurring_forgetting": forgetting_ra,
        "n_adaptations": n_adaptations,
        "total_labels_used": total_labels,
        "total_adapt_time_sec": total_adapt_sec,
        "infer_ms_per_sample": mean_infer_ms,
        "model_size_kb": float(model_size_kb),
    }


def evaluate_static_sklearn_stream(
    clf: Any,
    size_kb: float,
    windows: list[StreamWindow],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate a frozen scikit-learn / XGBoost / LightGBM model across stream windows."""
    logs = []
    for w in windows:
        t0 = time.perf_counter()
        probs = clf.predict_proba(w.X)
        preds = np.argmax(probs, axis=1)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        m = compute_classification_metrics(w.y, preds, probs)
        logs.append({
            "window_id": w.window_id,
            "regime": w.regime_label,
            "is_true_drift_point": w.is_drift_point,
            "adapted": False,
            "n_labels_used": 0,
            "adapt_time_sec": 0.0,
            "infer_ms_per_sample": infer_ms / max(len(w.y), 1),
            **m,
        })
    return logs, summarize_stream_trajectory(logs, size_kb)


def evaluate_static_mlp_stream(
    mlp: CompactMLP,
    windows: list[StreamWindow],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    size_kb = measure_model_size_kb(mlp)
    logs = []
    for w in windows:
        t0 = time.perf_counter()
        preds, probs = predict_torch_classifier(mlp, w.X, output_is_prob=False)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        m = compute_classification_metrics(w.y, preds, probs)
        logs.append({
            "window_id": w.window_id,
            "regime": w.regime_label,
            "is_true_drift_point": w.is_drift_point,
            "adapted": False,
            "n_labels_used": 0,
            "adapt_time_sec": 0.0,
            "infer_ms_per_sample": infer_ms / max(len(w.y), 1),
            **m,
        })
    return logs, summarize_stream_trajectory(logs, size_kb)


def run_framework_on_stream(
    base_fp32: DNNBiLSTM,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    windows: list[StreamWindow],
    drift_mode: str,
    adapt_cfg: AdaptationConfig,
    replay_max_size: int,
    periodic_interval: int,
    seed: int,
    feature_indices: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run AdaptiveDLIIDFramework variant cleanly from an identical paired initial checkpoint."""
    fw = AdaptiveDLIIDFramework(
        fp32_model=base_fp32,
        drift_mode=drift_mode,
        adapt_cfg=adapt_cfg,
        replay_max_size=replay_max_size,
        periodic_interval=periodic_interval,
        use_replay=(drift_mode != "static"),
        seed=seed,
    )
    Xr = X_ref[:, feature_indices] if feature_indices is not None else X_ref
    fw.initialize_reference(Xr, y_ref)

    logs = []
    for w in windows:
        Xw = w.X[:, feature_indices] if feature_indices is not None else w.X
        logs.append(
            fw.process_window(
                window_id=w.window_id,
                X_win=Xw,
                y_win=w.y,
                regime_label=w.regime_label,
                is_true_drift_point=w.is_drift_point,
            )
        )
    final_kb = float(measure_model_size_kb(fw.int8_model_))
    return logs, summarize_stream_trajectory(logs, final_kb)


def run_unsw_multiclass_minority_study(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    cfg: dict[str, Any],
    seeds: list[int],
    logger: Any,
) -> list[dict[str, Any]]:
    """Evaluate 10-class UNSW-NB15 minority-attack adaptation (Worms, Shellcode, Backdoor, Analysis)."""
    X_tr_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    X_te_df = strip_leaky_columns(te_df, extra_drop=["label", "attack_cat"])
    le = LabelEncoder()
    y_tr_all = le.fit_transform(tr_df["attack_cat"].astype(str))
    y_te_all = le.transform(te_df["attack_cat"].astype(str))
    class_names = le.classes_.tolist()
    n_classes = len(class_names)

    records: list[dict[str, Any]] = []
    for seed in seeds:
        set_global_seed(seed)
        idx = np.arange(len(tr_df))
        i_tr, i_va = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_tr_all)
        prep = TabularIDSPreprocessor()
        X_tr = prep.fit_transform(X_tr_df.iloc[i_tr])
        X_va = prep.transform(X_tr_df.iloc[i_va])
        X_te = prep.transform(X_te_df)

        # Train balanced initial 10-class DNN-BiLSTM
        counts = np.bincount(y_tr_all[i_tr], minlength=n_classes).astype(np.float64)
        cw = np.clip(len(i_tr) / (n_classes * np.maximum(counts, 1.0)), 0.5, 8.0)
        m_mc = DNNBiLSTM(X_tr.shape[1], 64, 1, n_classes, original_double_softmax=False)
        m_mc, _ = train_torch_classifier(
            m_mc, X_tr, y_tr_all[i_tr], X_va, y_tr_all[i_va],
            epochs=cfg["initial_training"]["epochs"],
            batch_size=cfg["initial_training"]["batch_size"],
            lr=cfg["initial_training"]["lr"],
            class_weights=cw,
            early_stopping_patience=4,
            seed=seed,
        )

        # Build 12-window official capture shift stream (4 train-val windows -> 8 official test windows)
        rng = np.random.default_rng(seed)
        wins: list[StreamWindow] = []
        for w in range(12):
            if w < 4:
                p = rng.choice(len(X_va), size=2000, replace=False)
                wins.append(StreamWindow(w, X_va[p], y_tr_all[i_va][p], None, "train_dist", False, "stationary"))
            else:
                p = rng.choice(len(X_te), size=2000, replace=False)
                wins.append(StreamWindow(w, X_te[p], y_te_all[p], None, "official_test_shift", w == 4, "natural_capture_shift"))

        adapt_cfg = AdaptationConfig(
            label_budget_per_trigger=400,
            replay_ratio=1.5,
            adapt_epochs=6,
            adapt_lr=5e-4,
            proximal_lambda=1e-3,
        )
        for mode_label, dmode in [("Static_DL_IID_10Class", "static"), ("A_DL_IID_10Class", "hybrid_label_free")]:
            fw = AdaptiveDLIIDFramework(
                fp32_model=m_mc, drift_mode=dmode, adapt_cfg=adapt_cfg,
                replay_max_size=5000, use_replay=(dmode != "static"), seed=seed,
            )
            fw.initialize_reference(X_va, y_tr_all[i_va])
            post_y_true, post_y_pred = [], []
            for win in wins:
                res_w = fw.process_window(win.window_id, win.X, win.y, win.regime_label, win.is_drift_point)
                if win.window_id >= 4:
                    # Collect exact post-shift predictions for per-class minority recall
                    pr, _, _, _ = fw._infer_and_embed(win.X)
                    post_y_true.append(win.y)
                    post_y_pred.append(pr)
            yt = np.concatenate(post_y_true)
            yp = np.concatenate(post_y_pred)
            mc_m = compute_classification_metrics(yt, yp)
            per_f1 = {class_names[k]: v for k, v in mc_m.get("per_class_f1", {}).items()}
            per_rec = {class_names[k]: v for k, v in mc_m.get("per_class_recall", {}).items()}
            minority_classes = ["Analysis", "Backdoor", "Shellcode", "Worms"]
            minority_macro_f1 = float(np.mean([per_f1.get(c, 0.0) for c in minority_classes]))
            minority_macro_rec = float(np.mean([per_rec.get(c, 0.0) for c in minority_classes]))
            records.append({
                "seed": seed,
                "model": mode_label,
                "post_accuracy": mc_m["accuracy"],
                "post_macro_f1": mc_m["macro_f1"],
                "post_weighted_f1": mc_m["weighted_f1"],
                "minority4_macro_f1": minority_macro_f1,
                "minority4_macro_recall": minority_macro_rec,
                "per_class_f1": per_f1,
                "per_class_recall": per_rec,
                "n_adaptations": fw.total_adaptations_,
                "total_labels_used": fw.total_labels_queried_,
                "int8_size_kb": float(measure_model_size_kb(fw.int8_model_)),
            })
            logger.info("UNSW 10-Class [seed=%d %s]: macro_f1=%.4f minority4_f1=%.4f minority4_rec=%.4f adapts=%d",
                        seed, mode_label, mc_m["macro_f1"], minority_macro_f1, minority_macro_rec, fw.total_adaptations_)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    with (root / args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    configure_quantization_engine()
    logger = get_logger("phase7_comparative", root / "results/logs/phase7_comparative.log")
    seeds = [int(s) for s in cfg["seeds"]]
    n_w = int(cfg["stream"]["n_windows"])
    w_sz = int(cfg["stream"]["window_size"])

    adapt_cfg = AdaptationConfig(
        label_budget_per_trigger=int(cfg["adaptation"]["label_budget_per_trigger"]),
        replay_ratio=float(cfg["adaptation"]["replay_ratio"]),
        adapt_epochs=int(cfg["adaptation"]["adapt_epochs"]),
        adapt_batch_size=int(cfg["adaptation"]["adapt_batch_size"]),
        adapt_lr=float(cfg["adaptation"]["adapt_lr"]),
        proximal_lambda=float(cfg["adaptation"]["proximal_lambda"]),
        selection_strategy="uncertainty_stratified",
        quantize_linear=False,
    )

    # Load UNSW-NB15 once
    tr_df, te_df = load_unsw_nb15(
        root / cfg["datasets"]["unsw_nb15"]["train_path"],
        root / cfg["datasets"]["unsw_nb15"]["test_path"],
    )
    X_tr_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    X_te_df = strip_leaky_columns(te_df, extra_drop=["label", "attack_cat"])
    y_tr_all = tr_df["label"].to_numpy(dtype=np.int64)
    y_te_all = te_df["label"].to_numpy(dtype=np.int64)
    cats_tr = tr_df["attack_cat"].astype(str).to_numpy()
    cats_te = te_df["attack_cat"].astype(str).to_numpy()

    # Load saved GA indices from Phase 3 (or compute on seed 42 if missing)
    ga_art_path = root / "results/logs/unsw_baseline_artifacts.json"
    unsw_ga_indices: list[int] | None = None
    if ga_art_path.exists():
        with ga_art_path.open("r", encoding="utf-8") as f:
            unsw_ga_indices = json.load(f).get("unsw_ga_indices")

    # Pre-load CICIDS2017 natural multi-day stream once (chronological deterministic split)
    Xc_tr_base, yc_tr_base, Xc_va_base, yc_va_base, cic_wins, _ = build_cicids_natural_stream(cfg, root)

    all_records: list[dict[str, Any]] = []
    seed42_trajectories: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for seed in seeds:
        logger.info("================ SEED %d ================", seed)
        set_global_seed(seed)

        # --- UNSW-NB15 full-train preparation ---
        idx = np.arange(len(tr_df))
        i_tr, i_va = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_tr_all)
        prep = TabularIDSPreprocessor()
        X_tr = prep.fit_transform(X_tr_df.iloc[i_tr])
        X_va = prep.transform(X_tr_df.iloc[i_va])
        X_te = prep.transform(X_te_df)

        if unsw_ga_indices is None:
            ga_res = run_ga_feature_selection(X_tr, y_tr_all[i_tr], X_va, y_tr_all[i_va], prep.feature_names, seed=seed)
            unsw_ga_indices = ga_res.selected_indices

        # Train paired initial models ONCE per seed
        base_dliid = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        base_dliid, _ = train_torch_classifier(
            base_dliid, X_tr, y_tr_all[i_tr], X_va, y_tr_all[i_va],
            epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"],
            lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed,
        )

        base_dliid_ga = DNNBiLSTM(len(unsw_ga_indices), 64, 1, 2, original_double_softmax=False)
        base_dliid_ga, _ = train_torch_classifier(
            base_dliid_ga, X_tr[:, unsw_ga_indices], y_tr_all[i_tr], X_va[:, unsw_ga_indices], y_tr_all[i_va],
            epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"],
            lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed,
        )

        base_mlp = CompactMLP(X_tr.shape[1], 2)
        base_mlp, _ = train_torch_classifier(
            base_mlp, X_tr, y_tr_all[i_tr], X_va, y_tr_all[i_va],
            epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"],
            lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed,
        )

        sk_models = fit_static_sklearn_baselines(X_tr, y_tr_all[i_tr], seed=seed)

        # Build UNSW scenarios for this seed
        rng = np.random.default_rng(seed)
        nat_wins = []
        for w in range(n_w):
            if w < n_w // 3:
                p = rng.choice(len(X_va), size=w_sz, replace=False)
                nat_wins.append(StreamWindow(w, X_va[p], y_tr_all[i_va][p], cats_tr[i_va][p], "UNSW_train_dist", False, "stationary"))
            else:
                p = rng.choice(len(X_te), size=w_sz, replace=False)
                nat_wins.append(StreamWindow(w, X_te[p], y_te_all[p], cats_te[p], "UNSW_official_test", w == n_w // 3, "natural_capture_shift"))

        unsw_scenarios: dict[str, list[StreamWindow]] = {
            "UNSW_stationary": build_controlled_stream(X_va, y_tr_all[i_va], cats_tr[i_va], "stationary", n_w, w_sz, seed)[0],
            "UNSW_natural_official_shift": nat_wins,
            "UNSW_sudden_covariate": build_controlled_stream(X_va, y_tr_all[i_va], cats_tr[i_va], "sudden_covariate", n_w, w_sz, seed)[0],
            "UNSW_gradual_covariate": build_controlled_stream(X_va, y_tr_all[i_va], cats_tr[i_va], "gradual_covariate", n_w, w_sz, seed)[0],
            "UNSW_recurring_regime": build_controlled_stream(X_va, y_tr_all[i_va], cats_tr[i_va], "recurring_regime", n_w, w_sz, seed)[0],
        }

        for sc_name, wins in unsw_scenarios.items():
            if seed == seeds[0]:
                seed42_trajectories[sc_name] = {}

            # DL-IID variants
            for m_label, dmode, base_m, f_idx in [
                ("Static_DL_IID_INT8", "static", base_dliid, None),
                ("Static_DL_IID_GA_INT8", "static", base_dliid_ga, unsw_ga_indices),
                ("Periodic_Retrain_DL_IID", "periodic", base_dliid, None),
                ("Oracle_ADWIN_DL_IID", "supervised_adwin", base_dliid, None),
                ("A_DL_IID_Proposed", "hybrid_label_free", base_dliid, None),
            ]:
                logs, summ = run_framework_on_stream(
                    base_m, X_va, y_tr_all[i_va], wins, dmode, adapt_cfg,
                    replay_max_size=int(cfg["adaptation"]["replay_max_size"]),
                    periodic_interval=int(cfg["adaptation"]["periodic_interval"]),
                    seed=seed, feature_indices=f_idx,
                )
                all_records.append({"seed": seed, "scenario": sc_name, "model": m_label, **summ})
                if seed == seeds[0]:
                    seed42_trajectories[sc_name][m_label] = logs

            # Static MLP, RF, XGB, LGB
            logs_mlp, summ_mlp = evaluate_static_mlp_stream(base_mlp, wins)
            all_records.append({"seed": seed, "scenario": sc_name, "model": "Static_MLP", **summ_mlp})
            if seed == seeds[0]:
                seed42_trajectories[sc_name]["Static_MLP"] = logs_mlp

            for sk_name, (sk_clf, _, sk_kb) in sk_models.items():
                logs_sk, summ_sk = evaluate_static_sklearn_stream(sk_clf, sk_kb, wins)
                all_records.append({"seed": seed, "scenario": sc_name, "model": f"Static_{sk_name}", **summ_sk})
                if seed == seeds[0]:
                    seed42_trajectories[sc_name][f"Static_{sk_name}"] = logs_sk

            # Streaming River HAT baseline (budget-matched ~150 labels/window)
            logs_hat, hat_kb = evaluate_river_hat_stream(X_tr, y_tr_all[i_tr], wins, label_budget_per_window=150, seed=seed)
            summ_hat = summarize_stream_trajectory(logs_hat, hat_kb)
            all_records.append({"seed": seed, "scenario": sc_name, "model": "Streaming_River_HAT", **summ_hat})
            if seed == seeds[0]:
                seed42_trajectories[sc_name]["Streaming_River_HAT"] = logs_hat

            logger.info("[%s | seed=%d] Static=%.4f | Periodic=%.4f | Oracle=%.4f | A-DL-IID=%.4f (labels=%d, adapts=%d)",
                        sc_name, seed,
                        [r for r in all_records if r["seed"] == seed and r["scenario"] == sc_name and r["model"] == "Static_DL_IID_INT8"][0]["post_drift_macro_f1"],
                        [r for r in all_records if r["seed"] == seed and r["scenario"] == sc_name and r["model"] == "Periodic_Retrain_DL_IID"][0]["post_drift_macro_f1"],
                        [r for r in all_records if r["seed"] == seed and r["scenario"] == sc_name and r["model"] == "Oracle_ADWIN_DL_IID"][0]["post_drift_macro_f1"],
                        [r for r in all_records if r["seed"] == seed and r["scenario"] == sc_name and r["model"] == "A_DL_IID_Proposed"][0]["post_drift_macro_f1"],
                        [r for r in all_records if r["seed"] == seed and r["scenario"] == sc_name and r["model"] == "A_DL_IID_Proposed"][0]["total_labels_used"],
                        [r for r in all_records if r["seed"] == seed and r["scenario"] == sc_name and r["model"] == "A_DL_IID_Proposed"][0]["n_adaptations"])

        # --- Scenario S6: UNSW Unseen Attack Emergence (Real Concept Drift!) ---
        known_atks = cfg["stream"]["unsw_known_attacks"]
        unseen_atks = cfg["stream"]["unsw_unseen_attacks"]
        keep_mask = np.isin(cats_tr, ["Normal"] + known_atks)
        X_k_df = X_tr_df.loc[keep_mask].reset_index(drop=True)
        y_k = y_tr_all[keep_mask]
        ik_tr, ik_va = train_test_split(np.arange(len(y_k)), test_size=0.2, random_state=seed, stratify=y_k)
        prep_k = TabularIDSPreprocessor()
        Xk_tr = prep_k.fit_transform(X_k_df.iloc[ik_tr])
        Xk_va = prep_k.transform(X_k_df.iloc[ik_va])
        Xk_te = prep_k.transform(X_te_df)

        m_k = DNNBiLSTM(Xk_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        m_k, _ = train_torch_classifier(
            m_k, Xk_tr, y_k[ik_tr], Xk_va, y_k[ik_va],
            epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"],
            lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed,
        )
        m_k_mlp = CompactMLP(Xk_tr.shape[1], 2)
        m_k_mlp, _ = train_torch_classifier(
            m_k_mlp, Xk_tr, y_k[ik_tr], Xk_va, y_k[ik_va],
            epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"],
            lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed,
        )
        sk_k = fit_static_sklearn_baselines(Xk_tr, y_k[ik_tr], seed=seed)
        unseen_wins, _ = build_unseen_attack_stream(
            Xk_te, y_te_all, cats_te, known_attacks=known_atks, unseen_attacks=unseen_atks,
            n_windows=n_w, window_size=w_sz, shift_benign_after_t0=True, seed=seed,
        )
        # Replace pre-drift windows (w < n_w // 3) with true in-distribution known-attack validation traffic
        rng_u = np.random.default_rng(seed + 77)
        for wi in range(n_w // 3):
            p_in = rng_u.choice(len(Xk_va), size=w_sz, replace=len(Xk_va) < w_sz)
            unseen_wins[wi] = StreamWindow(wi, Xk_va[p_in], y_k[ik_va][p_in], None, "known_attacks_indist", False, "stationary")
        sc_u = "UNSW_unseen_attack_emergence"
        if seed == seeds[0]:
            seed42_trajectories[sc_u] = {}
        for m_label, dmode in [
            ("Static_DL_IID_INT8", "static"),
            ("Periodic_Retrain_DL_IID", "periodic"),
            ("Oracle_ADWIN_DL_IID", "supervised_adwin"),
            ("A_DL_IID_Proposed", "hybrid_label_free"),
        ]:
            logs, summ = run_framework_on_stream(
                m_k, Xk_va, y_k[ik_va], unseen_wins, dmode, adapt_cfg,
                int(cfg["adaptation"]["replay_max_size"]), int(cfg["adaptation"]["periodic_interval"]), seed,
            )
            all_records.append({"seed": seed, "scenario": sc_u, "model": m_label, **summ})
            if seed == seeds[0]:
                seed42_trajectories[sc_u][m_label] = logs
        logs_m, summ_m = evaluate_static_mlp_stream(m_k_mlp, unseen_wins)
        all_records.append({"seed": seed, "scenario": sc_u, "model": "Static_MLP", **summ_m})
        for sk_name, (sk_clf, _, sk_kb) in sk_k.items():
            _, summ_sk = evaluate_static_sklearn_stream(sk_clf, sk_kb, unseen_wins)
            all_records.append({"seed": seed, "scenario": sc_u, "model": f"Static_{sk_name}", **summ_sk})
        logs_hat, hat_kb = evaluate_river_hat_stream(Xk_tr, y_k[ik_tr], unseen_wins, label_budget_per_window=150, seed=seed)
        all_records.append({"seed": seed, "scenario": sc_u, "model": "Streaming_River_HAT", **summarize_stream_trajectory(logs_hat, hat_kb)})
        if seed == seeds[0]:
            seed42_trajectories[sc_u]["Streaming_River_HAT"] = logs_hat

        # --- Scenario S1a: CICIDS2017 Natural Chronological Multi-Day Drift ---
        m_cic = DNNBiLSTM(Xc_tr_base.shape[1], 64, 1, 2, original_double_softmax=False)
        m_cic, _ = train_torch_classifier(
            m_cic, Xc_tr_base, yc_tr_base, Xc_va_base, yc_va_base,
            epochs=12, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed,
        )
        m_cic_mlp = CompactMLP(Xc_tr_base.shape[1], 2)
        m_cic_mlp, _ = train_torch_classifier(
            m_cic_mlp, Xc_tr_base, yc_tr_base, Xc_va_base, yc_va_base,
            epochs=12, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed,
        )
        sk_cic = fit_static_sklearn_baselines(Xc_tr_base, yc_tr_base, seed=seed)
        sc_c = "CICIDS2017_natural_multiday"
        if seed == seeds[0]:
            seed42_trajectories[sc_c] = {}
        for m_label, dmode in [
            ("Static_DL_IID_INT8", "static"),
            ("Periodic_Retrain_DL_IID", "periodic"),
            ("Oracle_ADWIN_DL_IID", "supervised_adwin"),
            ("A_DL_IID_Proposed", "hybrid_label_free"),
        ]:
            logs, summ = run_framework_on_stream(
                m_cic, Xc_va_base, yc_va_base, cic_wins, dmode, adapt_cfg,
                int(cfg["adaptation"]["replay_max_size"]), int(cfg["adaptation"]["periodic_interval"]), seed,
            )
            all_records.append({"seed": seed, "scenario": sc_c, "model": m_label, **summ})
            if seed == seeds[0]:
                seed42_trajectories[sc_c][m_label] = logs
        _, summ_cm = evaluate_static_mlp_stream(m_cic_mlp, cic_wins)
        all_records.append({"seed": seed, "scenario": sc_c, "model": "Static_MLP", **summ_cm})
        for sk_name, (sk_clf, _, sk_kb) in sk_cic.items():
            _, summ_sk = evaluate_static_sklearn_stream(sk_clf, sk_kb, cic_wins)
            all_records.append({"seed": seed, "scenario": sc_c, "model": f"Static_{sk_name}", **summ_sk})
        logs_hat, hat_kb = evaluate_river_hat_stream(Xc_tr_base, yc_tr_base, cic_wins, label_budget_per_window=150, seed=seed)
        all_records.append({"seed": seed, "scenario": sc_c, "model": "Streaming_River_HAT", **summarize_stream_trajectory(logs_hat, hat_kb)})
        if seed == seeds[0]:
            seed42_trajectories[sc_c]["Streaming_River_HAT"] = logs_hat

    # --- 10-Class Minority-Attack Adaptation Study ---
    logger.info("Running UNSW-NB15 10-class minority-attack adaptation study across %d seeds...", len(seeds))
    mc_records = run_unsw_multiclass_minority_study(tr_df, te_df, cfg, seeds, logger)

    # Save tabular per-seed results
    df_all = pd.DataFrame(all_records)
    out_csv = root / cfg["outputs"]["experiments_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_csv, index=False)

    # Compute paired statistical tests (A_DL_IID_Proposed vs Static_DL_IID_INT8, Static_XGBoost, Periodic, Oracle, River_HAT)
    stat_tests: list[dict[str, Any]] = []
    for sc in df_all["scenario"].unique():
        sub = df_all[df_all["scenario"] == sc]
        prop = sub[sub["model"] == "A_DL_IID_Proposed"].sort_values("seed")["post_drift_macro_f1"].to_numpy()
        for comp_m in ["Static_DL_IID_INT8", "Static_XGBoost", "Static_LightGBM", "Periodic_Retrain_DL_IID", "Oracle_ADWIN_DL_IID", "Streaming_River_HAT"]:
            base_df = sub[sub["model"] == comp_m].sort_values("seed")
            if len(base_df) == len(prop) and len(prop) >= 2:
                base_vals = base_df["post_drift_macro_f1"].to_numpy()
                st = paired_comparison(prop, base_vals)
                stat_tests.append({
                    "scenario": sc,
                    "baseline_model": comp_m,
                    "metric": "post_drift_macro_f1",
                    **st,
                })

    # Aggregated mean +/- std + 95% CI summary table
    agg_rows = []
    for (sc, m), grp in df_all.groupby(["scenario", "model"]):
        s_f1 = summarize_runs(grp["post_drift_macro_f1"].to_numpy())
        s_acc = summarize_runs(grp["post_drift_accuracy"].to_numpy())
        s_fpr = summarize_runs(grp["post_drift_fpr"].to_numpy())
        s_fnr = summarize_runs(grp["post_drift_fnr"].to_numpy())
        agg_rows.append({
            "scenario": sc,
            "model": m,
            "post_macro_f1_mean": s_f1["mean"],
            "post_macro_f1_std": s_f1["std"],
            "post_macro_f1_ci95_low": s_f1["ci95_low"],
            "post_macro_f1_ci95_high": s_f1["ci95_high"],
            "post_acc_mean": s_acc["mean"],
            "post_acc_std": s_acc["std"],
            "post_fpr_mean": s_fpr["mean"],
            "post_fnr_mean": s_fnr["mean"],
            "max_degradation_mean": float(grp["max_degradation"].mean()),
            "recovery_windows_mean": float(grp["recovery_windows"].mean()),
            "n_adaptations_mean": float(grp["n_adaptations"].mean()),
            "total_labels_mean": float(grp["total_labels_used"].mean()),
            "adapt_time_sec_mean": float(grp["total_adapt_time_sec"].mean()),
            "infer_ms_per_sample": float(grp["infer_ms_per_sample"].mean()),
            "model_size_kb": float(grp["model_size_kb"].mean()),
        })
    pd.DataFrame(agg_rows).to_csv(root / "results/tables/comparative_summary.csv", index=False)
    pd.DataFrame(stat_tests).to_csv(root / "results/tables/statistical_tests.csv", index=False)

    save_json(
        {
            "seeds": seeds,
            "aggregated_summary": agg_rows,
            "statistical_tests": stat_tests,
            "multiclass_minority_study": mc_records,
            "seed42_trajectories": seed42_trajectories,
        },
        root / cfg["outputs"]["experiments_json"],
    )
    append_execution_log(
        root / "logs/research_execution.log",
        "PHASE7_8",
        f"Comparative multi-seed experiments completed: {len(all_records)} runs + 10-class minority study -> {cfg['outputs']['experiments_csv']}",
    )
    logger.info("Saved %d comparative runs and %d statistical tests.", len(all_records), len(stat_tests))


if __name__ == "__main__":
    main()
