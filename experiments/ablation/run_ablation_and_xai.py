"""Phase 7-8 Ablation Studies & Pre-Drift vs Post-Adaptation XAI (LIME & SHAP) Audit.

Executes all 5 required ablations across multiple seeds:
  1. Drift Detector Ablation (Hybrid vs KS-only vs PSI-only vs MMD-only vs Entropy-only vs ADWIN vs Periodic vs Static)
  2. Adaptation & Replay Ablation (Full A-DL-IID vs No Replay vs Random Query vs Zero-Label Pseudo-Label vs Budget Sweep)
  3. GA Feature Selection Stability Under Drift (Full 42 vs GA-Pruned, Static vs Adaptive)
  4. Quantization Precision Ablation (FP32 vs INT8 LSTM-only vs INT8 Full LSTM+Linear)
  5. Explainability Audit (LIME & KernelSHAP attributions pre-drift, during drift, and post-adaptation)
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

from experiments.adaptive.run_comparative_experiments import (
    run_framework_on_stream,
    summarize_stream_trajectory,
)
from src.adaptation.updater import AdaptationConfig
from src.data.loaders import load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.drift.drift_simulator import build_controlled_stream, build_unseen_attack_stream
from src.evaluation.metrics import benchmark_torch_inference
from src.explainability.lime_shap_audit import (
    compare_attribution_vectors,
    compute_lime_global_importance,
    compute_shap_global_importance,
)
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb, quantize_dliid_dynamic
from src.models.trainer import evaluate_torch_model_full, train_torch_classifier
from src.utils.logging import append_execution_log, get_logger, save_json
from src.utils.reproducibility import configure_quantization_engine, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    with (root / args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    configure_quantization_engine()
    logger = get_logger("phase7_ablation", root / "results/logs/phase7_ablation.log")
    seeds = [int(s) for s in cfg["seeds"][:3]]  # 3 independent seeds for exhaustive ablation grid
    n_w = int(cfg["stream"]["n_windows"])
    w_sz = int(cfg["stream"]["window_size"])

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

    ga_art_path = root / "results/logs/unsw_baseline_artifacts.json"
    unsw_ga_indices = json.load(ga_art_path.open())["unsw_ga_indices"] if ga_art_path.exists() else list(range(0, 42, 2))

    ablation_rows: list[dict[str, Any]] = []
    xai_audit: dict[str, Any] = {}

    for seed in seeds:
        set_global_seed(seed)
        idx = np.arange(len(tr_df))
        i_tr, i_va = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_tr_all)
        prep = TabularIDSPreprocessor()
        X_tr = prep.fit_transform(X_tr_df.iloc[i_tr])
        X_va = prep.transform(X_tr_df.iloc[i_va])
        X_te = prep.transform(X_te_df)

        base_m = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        base_m, _ = train_torch_classifier(
            base_m, X_tr, y_tr_all[i_tr], X_va, y_tr_all[i_va],
            epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"],
            lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed,
        )

        base_ga = DNNBiLSTM(len(unsw_ga_indices), 64, 1, 2, original_double_softmax=False)
        base_ga, _ = train_torch_classifier(
            base_ga, X_tr[:, unsw_ga_indices], y_tr_all[i_tr], X_va[:, unsw_ga_indices], y_tr_all[i_va],
            epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"],
            lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed,
        )

        wins_stat, _ = build_controlled_stream(X_va, y_tr_all[i_va], cats_tr[i_va], "stationary", n_w, w_sz, seed)
        wins_sudden, _ = build_controlled_stream(X_va, y_tr_all[i_va], cats_tr[i_va], "sudden_covariate", n_w, w_sz, seed)
        wins_rec, _ = build_controlled_stream(X_va, y_tr_all[i_va], cats_tr[i_va], "recurring_regime", n_w, w_sz, seed)

        default_cfg = AdaptationConfig(
            label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6,
            adapt_batch_size=64, adapt_lr=5e-4, proximal_lambda=1e-3,
            selection_strategy="uncertainty_stratified", quantize_linear=False,
        )

        # --- Ablation 1: Drift Detector Variants ---
        for sc_name, wins in [("stationary", wins_stat), ("sudden_covariate", wins_sudden), ("recurring_regime", wins_rec)]:
            for d_name, d_mode in [
                ("Static_None", "static"),
                ("Detector_Hybrid_LF", "hybrid_label_free"),
                ("Detector_KS_Only", "ks_only"),
                ("Detector_PSI_Only", "psi_only"),
                ("Detector_MMD_Only", "mmd_only"),
                ("Detector_Entropy_Only", "entropy_only"),
                ("Detector_Oracle_ADWIN", "supervised_adwin"),
                ("Detector_Periodic_K4", "periodic"),
            ]:
                _, summ = run_framework_on_stream(base_m, X_va, y_tr_all[i_va], wins, d_mode, default_cfg, 4000, 4, seed)
                ablation_rows.append({"ablation": "1_drift_detector", "seed": seed, "scenario": sc_name, "variant": d_name, **summ})

        # --- Ablation 2: Adaptation & Replay Variants (on sudden + recurring to measure forgetting!) ---
        for sc_name, wins in [("sudden_covariate", wins_sudden), ("recurring_regime", wins_rec)]:
            variants = [
                ("Full_ADLIID_Replay_Unc_B300", True, default_cfg),
                ("No_Replay_FineTuneOnly", False, AdaptationConfig(label_budget_per_trigger=300, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=0.0)),
                ("No_Proximal_Lambda0", True, AdaptationConfig(label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=0.0)),
                ("Random_Query_B300", True, AdaptationConfig(label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3, selection_strategy="random")),
                ("ZeroLabel_PseudoLabel", True, AdaptationConfig(label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3, selection_strategy="pseudo_label", pseudo_conf_threshold=0.90)),
                ("Budget_B100", True, AdaptationConfig(label_budget_per_trigger=100, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3)),
                ("Budget_B600", True, AdaptationConfig(label_budget_per_trigger=600, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3)),
            ]
            for v_name, use_rep, v_cfg in variants:
                fw = AdaptiveDLIIDFramework(
                    fp32_model=base_m, drift_mode="hybrid_label_free", adapt_cfg=v_cfg,
                    replay_max_size=4000, use_replay=use_rep, seed=seed,
                )
                fw.initialize_reference(X_va, y_tr_all[i_va])
                logs = [fw.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point) for w in wins]
                summ = summarize_stream_trajectory(logs, float(measure_model_size_kb(fw.int8_model_)))
                ablation_rows.append({"ablation": "2_adaptation_replay", "seed": seed, "scenario": sc_name, "variant": v_name, **summ})

        # --- Ablation 3: GA Feature Selection Under Drift ---
        for sc_name, wins in [("sudden_covariate", wins_sudden), ("recurring_regime", wins_rec)]:
            for v_name, dm, bm, fidx in [
                ("All42_Static", "static", base_m, None),
                ("GA_Pruned_Static", "static", base_ga, unsw_ga_indices),
                ("All42_Adaptive", "hybrid_label_free", base_m, None),
                ("GA_Pruned_Adaptive", "hybrid_label_free", base_ga, unsw_ga_indices),
            ]:
                _, summ = run_framework_on_stream(bm, X_va, y_tr_all[i_va], wins, dm, default_cfg, 4000, 4, seed, feature_indices=fidx)
                ablation_rows.append({"ablation": "3_feature_selection", "seed": seed, "scenario": sc_name, "variant": v_name, **summ})

        # --- Ablation 4: Quantization Precision & Compression Overhead ---
        for q_name, q_mode in [("FP32_Shadow", "fp32"), ("INT8_LSTM_Only_Khan2025", "lstm"), ("INT8_Full_LSTM_Linear", "full")]:
            t0 = time.perf_counter()
            if q_mode == "fp32":
                qm = copy.deepcopy(base_m).cpu().eval()
            elif q_mode == "lstm":
                qm = quantize_dliid_dynamic(base_m, quantize_linear=False)
            else:
                qm = quantize_dliid_dynamic(base_m, quantize_linear=True)
            q_ms = (time.perf_counter() - t0) * 1000.0
            ev = evaluate_torch_model_full(qm, X_te, y_te_all, output_is_prob=False)
            ablation_rows.append({
                "ablation": "4_quantization",
                "seed": seed,
                "scenario": "UNSW_official_test",
                "variant": q_name,
                "post_drift_macro_f1": ev["macro_f1"],
                "post_drift_accuracy": ev["accuracy"],
                "post_drift_fpr": ev["fpr"],
                "post_drift_fnr": ev["fnr"],
                "model_size_kb": ev["model_size_kb"],
                "infer_ms_per_sample": ev["latency_ms_per_sample"],
                "total_adapt_time_sec": q_ms / 1000.0,
            })

        # --- Ablation 5: XAI Pre-Drift vs Drifted vs Post-Adaptation Audit (seed 42) ---
        if seed == seeds[0]:
            logger.info("Running Phase 5/8 LIME & KernelSHAP Pre-Drift vs Post-Adaptation XAI Audit...")
            fw_xai = AdaptiveDLIIDFramework(
                fp32_model=base_m, drift_mode="hybrid_label_free", adapt_cfg=default_cfg,
                replay_max_size=4000, use_replay=True, seed=seed,
            )
            fw_xai.initialize_reference(X_va, y_tr_all[i_va])

            # Panel of 20 balanced samples (10 benign, 10 attack) pre-drift & drifted
            w_pre = wins_sudden[0]
            w_drift = wins_sudden[len(wins_sudden) // 3]
            idx_pre = np.concatenate([np.where(w_pre.y == 0)[0][:10], np.where(w_pre.y == 1)[0][:10]])
            idx_dr = np.concatenate([np.where(w_drift.y == 0)[0][:10], np.where(w_drift.y == 1)[0][:10]])
            X_exp_pre = w_pre.X[idx_pre]
            X_exp_dr = w_drift.X[idx_dr]

            def prob_fn(model_obj):
                def _fn(arr: np.ndarray) -> np.ndarray:
                    model_obj.eval()
                    with torch.no_grad():
                        t = torch.as_tensor(arr, dtype=torch.float32)
                        return torch.softmax(model_obj(t), dim=1).numpy()
                return _fn

            pre_model_snapshot = copy.deepcopy(fw_xai.int8_model_)

            # Run stream through drift & adaptation
            for w in wins_sudden[: (len(wins_sudden) // 3) + 2]:
                fw_xai.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point)
            post_model_snapshot = copy.deepcopy(fw_xai.int8_model_)

            feat_names = prep.feature_names
            lime_pre, lime_pre_s = compute_lime_global_importance(prob_fn(pre_model_snapshot), X_va[:1000], X_exp_pre, feat_names, num_samples=350, seed=seed)
            lime_dr_static, _ = compute_lime_global_importance(prob_fn(pre_model_snapshot), X_va[:1000], X_exp_dr, feat_names, num_samples=350, seed=seed)
            lime_post_adapt, lime_post_s = compute_lime_global_importance(prob_fn(post_model_snapshot), w_drift.X[:1000], X_exp_dr, feat_names, num_samples=350, seed=seed)

            shap_pre, shap_pre_s = compute_shap_global_importance(prob_fn(pre_model_snapshot), X_va[:1000], X_exp_pre, nsamples=100, seed=seed)
            shap_dr_static, _ = compute_shap_global_importance(prob_fn(pre_model_snapshot), X_va[:1000], X_exp_dr, nsamples=100, seed=seed)
            shap_post_adapt, shap_post_s = compute_shap_global_importance(prob_fn(post_model_snapshot), w_drift.X[:1000], X_exp_dr, nsamples=100, seed=seed)

            xai_audit = {
                "feature_names": feat_names,
                "n_explained_samples": int(len(X_exp_pre)),
                "lime_runtime_sec_20samples": float(lime_pre_s),
                "shap_runtime_sec_20samples": float(shap_pre_s),
                "lime_pre_importance": lime_pre.tolist(),
                "lime_drifted_static_importance": lime_dr_static.tolist(),
                "lime_post_adapt_importance": lime_post_adapt.tolist(),
                "shap_pre_importance": shap_pre.tolist(),
                "shap_drifted_static_importance": shap_dr_static.tolist(),
                "shap_post_adapt_importance": shap_post_adapt.tolist(),
                "lime_pre_vs_post_adapt": compare_attribution_vectors(lime_pre, lime_post_adapt, feat_names),
                "shap_pre_vs_post_adapt": compare_attribution_vectors(shap_pre, shap_post_adapt, feat_names),
                "lime_vs_shap_pre_agreement": compare_attribution_vectors(lime_pre, shap_pre, feat_names),
                "lime_vs_shap_post_agreement": compare_attribution_vectors(lime_post_adapt, shap_post_adapt, feat_names),
            }
            logger.info("XAI Audit complete: LIME pre->post rho=%.3f jaccard=%.2f | SHAP pre->post rho=%.3f jaccard=%.2f | LIME vs SHAP post rho=%.3f",
                        xai_audit["lime_pre_vs_post_adapt"]["spearman_rho"],
                        xai_audit["lime_pre_vs_post_adapt"]["topk_jaccard"],
                        xai_audit["shap_pre_vs_post_adapt"]["spearman_rho"],
                        xai_audit["shap_pre_vs_post_adapt"]["topk_jaccard"],
                        xai_audit["lime_vs_shap_post_agreement"]["spearman_rho"])

    df_ab = pd.DataFrame(ablation_rows)
    out_csv = root / cfg["outputs"]["ablation_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_ab.to_csv(out_csv, index=False)
    save_json({"ablation_rows": ablation_rows, "xai_audit": xai_audit}, root / cfg["outputs"]["ablation_json"])
    append_execution_log(
        root / "logs/research_execution.log",
        "PHASE7_ABLATION",
        f"Completed 5-dimension ablation study ({len(ablation_rows)} runs) + LIME/SHAP XAI drift audit -> {cfg['outputs']['ablation_csv']}",
    )
    logger.info("Saved %d ablation runs and XAI audit.", len(ablation_rows))


if __name__ == "__main__":
    main()
