"""Priority 7: Clean, Unconfounded v2 Ablation Suite & Strengthened XAI Attribution Audit.

Corrects all v1 ablation & XAI defects:
  - Ablation 1 (Multi-Seed Drift Detector Comparison on Natural & Controlled Shifts):
      5 seeds x 5 scenarios (UNSW_stationary, UNSW_natural_official_shift,
      UNSW_pure_unseen_attacks, UNSW_pure_sudden_covariate, CICIDS2017_natural_multiday)
      x 8 detectors (Static, Hybrid_LF, KS_Only, PSI_Only, MMD_Only, Entropy_Only,
      Oracle_ADWIN, Periodic_K4) using strictly disjoint 5-way splits!
  - Ablation 2 (Strictly Unconfounded Adaptation Component Isolation):
      Separates replay vs proximal_lambda vs query strategy vs pseudo-labeling vs label budget:
        * Full_Replay_Prox_Unc_B300     (replay=True,  lam=1e-3, unc)
        * No_Replay_KeepProx_B300       (replay=False, lam=1e-3, unc)  <-- pure replay effect!
        * KeepReplay_NoProx_B300        (replay=True,  lam=0.0,  unc)  <-- pure proximal effect!
        * NoReplay_NoProx_B300          (replay=False, lam=0.0,  unc)
        * Random_Query_B300             (replay=True,  lam=1e-3, random)
        * ZeroLabel_PseudoLabel         (replay=True,  lam=1e-3, pseudo_label)
        * Budget_B100, Budget_B600
      across 5 seeds on UNSW_natural_official_shift, UNSW_pure_sudden_covariate, UNSW_recurring_regime.
  - Ablation 3 (Strengthened, Unconfounded XAI Audit):
      3 seeds x 100 balanced flows (50 benign, 50 attack) on BOTH UNSW_natural_official_shift
      and UNSW_pure_sudden_covariate, comparing Static vs Adapted models on the EXACT SAME
      100 explained flows and IDENTICAL fixed background dataset, with LIME (num_samples=800)
      and KernelSHAP (nsamples=300, bg=50), reporting Spearman rho, Kendall tau, Top-10 Jaccard,
      and Top-k feature deletion faithfulness drop!

Writes strictly to results/v2_corrected/ (never touches v1 outputs).
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import kendalltau, spearmanr
from sklearn.model_selection import train_test_split

from experiments.v2.run_v2_comparative import (
    load_cicids_raw_segments,
    run_dliid_variant_disjoint,
    summarize_stream_v2,
)
from src.adaptation.updater import AdaptationConfig
from src.data.disjoint_splits import make_disjoint_five_way_split, verify_stream_disjointness
from src.data.loaders import load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.drift.drift_simulator import (
    StreamWindow,
    build_controlled_stream,
    build_disjoint_unseen_attack_stream,
)
from src.explainability.lime_shap_audit import (
    compute_lime_global_importance,
    compute_shap_global_importance,
)
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb
from src.models.trainer import train_torch_classifier
from src.utils.logging import append_execution_log, get_logger, save_json
from src.utils.reproducibility import configure_quantization_engine, set_global_seed


def compute_rank_comparison(a: np.ndarray, b: np.ndarray, top_k: int = 10) -> dict[str, float]:
    rho, rho_p = spearmanr(a, b)
    tau, tau_p = kendalltau(a, b)
    top_a = set(np.argsort(-a)[:top_k].tolist())
    top_b = set(np.argsort(-b)[:top_k].tolist())
    jacc = len(top_a & top_b) / max(len(top_a | top_b), 1)
    # Mean-centered Pearson correlation (avoids positive-orthant cosine inflation!)
    a_c = a - np.mean(a)
    b_c = b - np.mean(b)
    pearson = float(np.dot(a_c, b_c) / ((np.linalg.norm(a_c) * np.linalg.norm(b_c)) + 1e-12))
    return {
        "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
        "spearman_p": float(rho_p) if np.isfinite(rho_p) else 1.0,
        "kendall_tau": float(tau) if np.isfinite(tau) else 0.0,
        "kendall_p": float(tau_p) if np.isfinite(tau_p) else 1.0,
        "pearson_centered": pearson,
        "top10_jaccard": float(jacc),
    }


def deletion_faithfulness_drop(
    prob_fn: Any,
    X_eval: np.ndarray,
    importance: np.ndarray,
    X_bg_mean: np.ndarray,
    k: int = 5,
) -> float:
    """Measure mean absolute confidence drop on predicted class when masking Top-k attributed features."""
    p_orig = prob_fn(X_eval)
    pred_cls = np.argmax(p_orig, axis=1)
    orig_conf = p_orig[np.arange(len(X_eval)), pred_cls]

    top_idx = np.argsort(-importance)[:k]
    X_masked = X_eval.copy()
    X_masked[:, top_idx] = X_bg_mean[top_idx]
    p_mask = prob_fn(X_masked)
    mask_conf = p_mask[np.arange(len(X_eval)), pred_cls]
    return float(np.mean(orig_conf - mask_conf))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v2_experiments.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    out_dir = root / cfg["outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    configure_quantization_engine()
    logger = get_logger("v2_ablations", out_dir / "v2_ablations.log")
    abl_seeds = [int(s) for s in cfg["ablation_seeds"]]
    xai_seeds = [int(s) for s in cfg["xai_seeds"]]
    n_w = int(cfg["stream"]["n_windows"])
    w_full = int(cfg["stream"]["window_size_unsw_full"])
    w_unseen = int(cfg["stream"]["window_size_unsw_unseen"])
    w_cic = int(cfg["stream"]["window_size_cicids"])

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
    ids_tr = np.arange(0, len(tr_df), dtype=np.int64)
    ids_te = np.arange(1_000_000, 1_000_000 + len(te_df), dtype=np.int64)
    cic_raw = load_cicids_raw_segments(cfg, root)

    known_atks = cfg["stream"]["unsw_known_attacks"]
    unseen_atks = cfg["stream"]["unsw_unseen_attacks"]

    default_cfg = AdaptationConfig(
        label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6,
        adapt_batch_size=64, adapt_lr=5e-4, proximal_lambda=1e-3,
        selection_strategy="uncertainty_stratified", quantize_linear=False,
    )

    abl_rows: list[dict[str, Any]] = []
    xai_rows: list[dict[str, Any]] = []

    for seed in abl_seeds:
        t0_s = time.perf_counter()
        logger.info("=== ABLATION SEED %d ===", seed)
        set_global_seed(seed)

        # --- UNSW Full 5-way disjoint ---
        sp_f = make_disjoint_five_way_split(y_tr_all, seed=seed, dataset_tag="UNSW_Abl", sample_ids=ids_tr)
        prep_f = TabularIDSPreprocessor()
        X_tr = prep_f.fit_transform(X_tr_df.iloc[sp_f.train_idx])
        X_va = prep_f.transform(X_tr_df.iloc[sp_f.val_idx])
        X_ref = prep_f.transform(X_tr_df.iloc[sp_f.ref_cal_idx[:4000]])
        X_rep = prep_f.transform(X_tr_df.iloc[sp_f.replay_init_idx[:4000]])
        y_rep = y_tr_all[sp_f.replay_init_idx[:4000]]
        X_sp = prep_f.transform(X_tr_df.iloc[sp_f.stream_pool_idx])
        y_sp = y_tr_all[sp_f.stream_pool_idx]
        cats_sp = cats_tr[sp_f.stream_pool_idx]
        X_te = prep_f.transform(X_te_df)

        m_f = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        m_f, _ = train_torch_classifier(m_f, X_tr, y_tr_all[sp_f.train_idx], X_va, y_tr_all[sp_f.val_idx], epochs=15, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed)

        rng_nat = np.random.default_rng(seed)
        perm_sp = rng_nat.permutation(len(X_sp))
        perm_te = rng_nat.permutation(len(X_te))
        wins_nat = []
        for w in range(n_w):
            if w < n_w // 3:
                sel = perm_sp[w * w_full : (w + 1) * w_full]
                wins_nat.append(StreamWindow(w, X_sp[sel], y_sp[sel], cats_sp[sel], "UNSW_train_dist", False, "stationary", sample_ids=sp_f.stream_pool_idx[sel]))
            else:
                k = w - (n_w // 3)
                sel = perm_te[k * w_full : (k + 1) * w_full]
                wins_nat.append(StreamWindow(w, X_te[sel], y_te_all[sel], cats_te[sel], "UNSW_official_test", w == n_w // 3, "natural_capture_shift", sample_ids=ids_te[sel]))

        wins_stat = build_controlled_stream(X_sp, y_sp, cats_sp, "stationary", n_w, w_full, seed, pool_sample_ids=sp_f.stream_pool_idx, disjoint_windows=True)[0]
        wins_sud = build_controlled_stream(X_sp, y_sp, cats_sp, "sudden_covariate", n_w, w_full, seed, pool_sample_ids=sp_f.stream_pool_idx, disjoint_windows=True)[0]
        wins_rec = build_controlled_stream(X_sp, y_sp, cats_sp, "recurring_regime", n_w, w_full, seed, pool_sample_ids=sp_f.stream_pool_idx, disjoint_windows=True)[0]

        # --- UNSW Pure Unseen Attacks 5-way disjoint ---
        known_pos = np.where(np.isin(cats_tr, ["Normal"] + known_atks))[0]
        unseen_pos = np.where(np.isin(cats_tr, unseen_atks))[0]
        sp_k = make_disjoint_five_way_split(y_tr_all[known_pos], seed=seed, dataset_tag="UNSW_UnseenAbl", sample_ids=ids_tr[known_pos])
        prep_k = TabularIDSPreprocessor()
        Xk_tr = prep_k.fit_transform(X_tr_df.iloc[sp_k.train_idx])
        Xk_va = prep_k.transform(X_tr_df.iloc[sp_k.val_idx])
        Xk_ref = prep_k.transform(X_tr_df.iloc[sp_k.ref_cal_idx[:4000]])
        Xk_rep = prep_k.transform(X_tr_df.iloc[sp_k.replay_init_idx[:4000]])
        yk_rep = y_tr_all[sp_k.replay_init_idx[:4000]]
        m_k = DNNBiLSTM(Xk_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        m_k, _ = train_torch_classifier(m_k, Xk_tr, y_tr_all[sp_k.train_idx], Xk_va, y_tr_all[sp_k.val_idx], epochs=15, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed)

        sp_kc = cats_tr[sp_k.stream_pool_idx]
        n_ids = sp_k.stream_pool_idx[sp_kc == "Normal"]
        k_ids = sp_k.stream_pool_idx[sp_kc != "Normal"]
        wins_pure_unseen = build_disjoint_unseen_attack_stream(
            prep_k.transform(X_tr_df.iloc[n_ids]), n_ids,
            prep_k.transform(X_tr_df.iloc[k_ids]), k_ids,
            prep_k.transform(X_tr_df.iloc[unseen_pos]), ids_tr[unseen_pos],
            n_windows=n_w, window_size=w_unseen, covariate_intensity=0.0, seed=seed,
        )[0]

        # --- CICIDS2017 Natural Multi-Day ---
        lcol = cic_raw["lcol"]
        init_df = cic_raw["init_df"]
        init_ids = cic_raw["init_ids"]
        X_ci = strip_leaky_columns(init_df, extra_drop=[lcol])
        y_ci = (init_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()
        pos_c = np.arange(len(y_ci))
        pc_tr, pc_aux = train_test_split(pos_c, test_size=0.30, random_state=seed, stratify=y_ci)
        pc_va, pc_rr = train_test_split(pc_aux, test_size=0.5333, random_state=seed + 1, stratify=y_ci[pc_aux])
        pc_ref, pc_rep = train_test_split(pc_rr, test_size=0.50, random_state=seed + 2, stratify=y_ci[pc_rr])
        prep_c = TabularIDSPreprocessor()
        Xc_tr = prep_c.fit_transform(X_ci.iloc[pc_tr])
        Xc_va = prep_c.transform(X_ci.iloc[pc_va])
        Xc_ref = prep_c.transform(X_ci.iloc[pc_ref[:4000]])
        Xc_rep = prep_c.transform(X_ci.iloc[pc_rep[:4000]])
        yc_rep = y_ci[pc_rep[:4000]]
        m_c = DNNBiLSTM(Xc_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        m_c, _ = train_torch_classifier(m_c, Xc_tr, y_ci[pc_tr], Xc_va, y_ci[pc_va], epochs=12, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed)
        wins_cic = []
        wid = 0
        for seg_name, seg_df, seg_ids, seg_nw, mark_first, dtype in cic_raw["stream_segments"]:
            Xs = prep_c.transform(strip_leaky_columns(seg_df, extra_drop=[lcol]))
            ys = (seg_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()
            for ci, ch in enumerate(np.array_split(np.arange(len(ys)), seg_nw)):
                ch = ch[:w_cic]
                wins_cic.append(StreamWindow(wid, Xs[ch], ys[ch], None, seg_name, (mark_first and ci == 0), dtype, sample_ids=seg_ids[ch]))
                wid += 1

        # === ABLATION 1: Multi-Seed Detector Comparison Across Natural & Controlled Shifts ===
        det_scenarios = [
            ("UNSW_stationary", wins_stat, m_f, X_ref, X_rep, y_rep),
            ("UNSW_natural_official_shift", wins_nat, m_f, X_ref, X_rep, y_rep),
            ("UNSW_pure_unseen_attacks", wins_pure_unseen, m_k, Xk_ref, Xk_rep, yk_rep),
            ("UNSW_pure_sudden_covariate", wins_sud, m_f, X_ref, X_rep, y_rep),
            ("CICIDS2017_natural_multiday", wins_cic, m_c, Xc_ref, Xc_rep, yc_rep),
        ]
        for sc_name, wins, bm, xr, xrp, yrp in det_scenarios:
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
                _, summ = run_dliid_variant_disjoint(bm, xr, xrp, yrp, wins, d_mode, default_cfg, 4000, 4, seed)
                abl_rows.append({"ablation": "1_drift_detector", "seed": seed, "scenario": sc_name, "variant": d_name, **summ})

        # === ABLATION 2: Strictly Unconfounded Replay vs Proximal vs Query vs Budget ===
        comp_variants = [
            ("Full_Replay_Prox_Unc_B300", True, default_cfg),
            ("No_Replay_KeepProx_B300", False, AdaptationConfig(label_budget_per_trigger=300, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3, selection_strategy="uncertainty_stratified")),
            ("KeepReplay_NoProx_B300", True, AdaptationConfig(label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=0.0, selection_strategy="uncertainty_stratified")),
            ("NoReplay_NoProx_B300", False, AdaptationConfig(label_budget_per_trigger=300, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=0.0, selection_strategy="uncertainty_stratified")),
            ("Random_Query_B300", True, AdaptationConfig(label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3, selection_strategy="random")),
            ("ZeroLabel_PseudoLabel", True, AdaptationConfig(label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3, selection_strategy="pseudo_label", pseudo_conf_threshold=0.90)),
            ("Budget_B100", True, AdaptationConfig(label_budget_per_trigger=100, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3)),
            ("Budget_B600", True, AdaptationConfig(label_budget_per_trigger=600, replay_ratio=1.5, adapt_epochs=6, adapt_lr=5e-4, proximal_lambda=1e-3)),
        ]
        for sc_name, wins in [
            ("UNSW_natural_official_shift", wins_nat),
            ("UNSW_pure_sudden_covariate", wins_sud),
            ("UNSW_recurring_regime", wins_rec),
        ]:
            for v_name, use_rep, v_cfg in comp_variants:
                fw = AdaptiveDLIIDFramework(
                    fp32_model=m_f, drift_mode="hybrid_label_free", adapt_cfg=v_cfg,
                    replay_max_size=4000, use_replay=use_rep, seed=seed,
                )
                fw.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)
                logs = [fw.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point) for w in wins]
                summ = summarize_stream_v2(logs, float(measure_model_size_kb(fw.int8_model_)))
                abl_rows.append({"ablation": "2_adaptation_components", "seed": seed, "scenario": sc_name, "variant": v_name, **summ})

        # === ABLATION 3: Strengthened, Unconfounded XAI Audit (3 seeds x 100 balanced flows, fixed background & fixed test flows) ===
        if seed in xai_seeds:
            feat_names = prep_f.feature_names
            X_bg_fixed = X_ref[:1000]
            X_bg_mean = np.mean(X_bg_fixed, axis=0)

            def _make_prob_fn(model_obj: torch.nn.Module):
                def _fn(arr: np.ndarray) -> np.ndarray:
                    model_obj.eval()
                    with torch.no_grad():
                        return torch.softmax(model_obj(torch.as_tensor(arr, dtype=torch.float32)), dim=1).numpy()
                return _fn

            for sc_xai, wins_xai in [
                ("UNSW_natural_official_shift", wins_nat),
                ("UNSW_pure_sudden_covariate", wins_sud),
            ]:
                fw_x = AdaptiveDLIIDFramework(
                    fp32_model=m_f, drift_mode="hybrid_label_free", adapt_cfg=default_cfg,
                    replay_max_size=4000, use_replay=True, seed=seed,
                )
                fw_x.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)
                static_snap = copy.deepcopy(fw_x.int8_model_)

                # Advance through drift onset & adaptation (w=0..7)
                for w in wins_xai[:8]:
                    fw_x.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point)
                adapted_snap = copy.deepcopy(fw_x.int8_model_)

                # Pick 100 balanced flows strictly from an UNSEEN post-adaptation window (w=8)
                # and hold BOTH the 100 flows AND the background dataset 100% IDENTICAL across Static vs Adapted!
                w_eval = wins_xai[8]
                i0 = np.where(w_eval.y == 0)[0][:50]
                i1 = np.where(w_eval.y == 1)[0][:50]
                X_eval_100 = w_eval.X[np.concatenate([i0, i1])]

                pf_stat = _make_prob_fn(static_snap)
                pf_adap = _make_prob_fn(adapted_snap)

                lime_s, t_ls = compute_lime_global_importance(pf_stat, X_bg_fixed, X_eval_100, feat_names, num_samples=800, seed=seed)
                lime_a, t_la = compute_lime_global_importance(pf_adap, X_bg_fixed, X_eval_100, feat_names, num_samples=800, seed=seed)
                shap_s, t_ss = compute_shap_global_importance(pf_stat, X_bg_fixed, X_eval_100, nsamples=300, seed=seed)
                shap_a, t_sa = compute_shap_global_importance(pf_adap, X_bg_fixed, X_eval_100, nsamples=300, seed=seed)

                xai_rows.append({
                    "seed": seed,
                    "scenario": sc_xai,
                    "n_flows": int(len(X_eval_100)),
                    "n_adaptations": int(fw_x.total_adaptations_),
                    "lime_static_vs_adapted": compute_rank_comparison(lime_s, lime_a, top_k=10),
                    "shap_static_vs_adapted": compute_rank_comparison(shap_s, shap_a, top_k=10),
                    "lime_vs_shap_static": compute_rank_comparison(lime_s, shap_s, top_k=10),
                    "lime_vs_shap_adapted": compute_rank_comparison(lime_a, shap_a, top_k=10),
                    "faithfulness_top5_drop_lime_static": deletion_faithfulness_drop(pf_stat, X_eval_100, lime_s, X_bg_mean, k=5),
                    "faithfulness_top5_drop_lime_adapted": deletion_faithfulness_drop(pf_adap, X_eval_100, lime_a, X_bg_mean, k=5),
                    "faithfulness_top5_drop_shap_static": deletion_faithfulness_drop(pf_stat, X_eval_100, shap_s, X_bg_mean, k=5),
                    "faithfulness_top5_drop_shap_adapted": deletion_faithfulness_drop(pf_adap, X_eval_100, shap_a, X_bg_mean, k=5),
                    "lime_runtime_sec_100": float(t_la),
                    "shap_runtime_sec_100": float(t_sa),
                    "top5_lime_static": [feat_names[i] for i in np.argsort(-lime_s)[:5]],
                    "top5_lime_adapted": [feat_names[i] for i in np.argsort(-lime_a)[:5]],
                    "top5_shap_static": [feat_names[i] for i in np.argsort(-shap_s)[:5]],
                    "top5_shap_adapted": [feat_names[i] for i in np.argsort(-shap_a)[:5]],
                })

        # Checkpoint after every seed
        pd.DataFrame(abl_rows).to_csv(out_dir / "ablation_runs_v2.csv", index=False)
        save_json({"xai_audit_v2": xai_rows}, out_dir / "xai_audit_v2.json")
        logger.info("Finished ABLATION SEED %d in %.1fs | rows=%d", seed, time.perf_counter() - t0_s, len(abl_rows))

    df_ab = pd.DataFrame(abl_rows)
    df_ab.to_csv(out_dir / "ablation_runs_v2.csv", index=False)
    save_json({"xai_audit_v2": xai_rows}, out_dir / "xai_audit_v2.json")
    append_execution_log(
        root / "logs/research_execution.log",
        "V2_ABLATIONS",
        f"v2 clean ablations ({len(df_ab)} runs) + unconfounded 100-flow XAI audit ({len(xai_rows)} evaluations) -> results/v2_corrected/",
    )
    logger.info("ALL V2 ABLATIONS DONE: %d runs, %d XAI evaluations.", len(df_ab), len(xai_rows))


if __name__ == "__main__":
    main()
