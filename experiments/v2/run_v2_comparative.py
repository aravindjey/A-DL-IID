"""Version 2 Corrected Comparative Benchmark Suite (10 Seeds x 8 Scenarios x 12 Models = 960 Runs).

Corrects every Priority 1-5 & 8 audit defect while preserving all v1 artifacts untouched:
  - Fixed cooldown counter & preserved calibrated entropy std (detectors.py / adaptive_model.py)
  - Strictly 5-way disjoint splits (train / val / ref_cal / replay_init / stream_pool) verified
    programmatically via sample IDs (0.0% overlap across splits and across stream windows)
  - Separated unseen-attack conditions:
      (1) UNSW_pure_unseen_attacks (same capture, zero synthetic covariate shift)
      (2) UNSW_pure_sudden_covariate (pure covariate shift)
      (3) UNSW_natural_official_shift (official train -> test capture shift, disjoint slices)
      (4) UNSW_unseen_plus_covariate (compound unseen attacks + explicit 0.55 covariate shift)
  - Fair baselines: full-train River HAT (100% of train split), Adaptive_XGBoost, Adaptive_LightGBM,
    complete Static_DL_IID_GA_INT8 across ALL 8 scenarios, Static_RF/MLP/XGB/LGB, Periodic, Oracle ADWIN
  - Full 10-seed statistical suite across ALL 11 competing baselines (88 paired tests) with
    raw t-test, exact two-sided Wilcoxon, Holm-11, Holm-88, BH-FDR, Cohen's d_z, Hedges' g_z, Shapiro-Wilk
  - Writes strictly to results/v2_corrected/ with per-seed checkpointing & complete experiment manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats
from scipy.stats import false_discovery_control
from sklearn.model_selection import train_test_split

from src.adaptation.updater import AdaptationConfig
from src.data.disjoint_splits import make_disjoint_five_way_split, verify_stream_disjointness
from src.data.loaders import load_cicids2017_day, load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.data.validation import assert_no_leakage_columns
from src.drift.drift_simulator import (
    StreamWindow,
    build_controlled_stream,
    build_disjoint_unseen_attack_stream,
)
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.statistical_tests import paired_comparison, summarize_runs
from src.features.selection import run_ga_feature_selection
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.baselines import (
    CompactMLP,
    evaluate_adaptive_gbdt_stream,
    evaluate_river_hat_from_base,
    fit_static_sklearn_baselines,
    train_river_hat_base,
)
from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb
from src.models.trainer import predict_torch_classifier, train_torch_classifier
from src.utils.logging import append_execution_log, get_logger, save_json
from src.utils.reproducibility import configure_quantization_engine, set_global_seed


def summarize_stream_v2(win_logs: list[dict[str, Any]], model_size_kb: float) -> dict[str, Any]:
    """Compute pre-drift, post-drift, pre-drift false alarms, degradation, recovery, and overhead."""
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

    imm_post_f1 = float(post_wins[0]["macro_f1"])
    min_post_f1 = float(np.min([w["macro_f1"] for w in post_wins]))
    rec_target = 0.95 * pre_f1
    rec_time = len(post_wins)
    for idx_p, pw in enumerate(post_wins):
        if idx_p > 0 and pw["macro_f1"] >= rec_target:
            rec_time = idx_p
            break

    pre_drift_adapts = int(sum(1 for w in pre_wins if w.get("adapted", False)))
    total_adapts = int(sum(1 for w in win_logs if w.get("adapted", False)))
    adapted_wids = [int(w["window_id"]) for w in win_logs if w.get("adapted", False)]
    # Check cooldown violation (any consecutive adaptations)
    consecutive_adapts = sum(1 for i in range(1, len(adapted_wids)) if adapted_wids[i] - adapted_wids[i - 1] == 1)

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
        "pre_drift_adaptations": pre_drift_adapts,
        "n_adaptations": total_adapts,
        "consecutive_adaptations": int(consecutive_adapts),
        "adapted_windows": ",".join(str(x) for x in adapted_wids),
        "total_labels_used": int(sum(w.get("n_labels_used", 0) for w in win_logs)),
        "total_adapt_time_sec": float(sum(w.get("adapt_time_sec", 0.0) for w in win_logs)),
        "infer_ms_per_sample": float(np.mean([w.get("infer_ms_per_sample", 0.0) for w in win_logs])),
        "monitor_ms_per_sample": float(np.mean([w.get("monitor_ms_per_sample", 0.0) for w in win_logs])),
        "total_window_ms_per_sample": float(np.mean([w.get("total_window_ms_per_sample", w.get("infer_ms_per_sample", 0.0)) for w in win_logs])),
        "model_size_kb": float(model_size_kb),
    }


def eval_static_sklearn(clf: Any, size_kb: float, windows: list[StreamWindow]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    logs = []
    for w in windows:
        t0 = time.perf_counter()
        probs = clf.predict_proba(w.X)
        preds = np.argmax(probs, axis=1)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        m = compute_classification_metrics(w.y, preds, probs)
        logs.append({
            "window_id": w.window_id, "regime": w.regime_label,
            "is_true_drift_point": w.is_drift_point, "adapted": False,
            "n_labels_used": 0, "adapt_time_sec": 0.0,
            "infer_ms_per_sample": infer_ms / max(len(w.y), 1), **m,
        })
    return logs, summarize_stream_v2(logs, size_kb)


def eval_static_mlp(mlp: CompactMLP, windows: list[StreamWindow]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    size_kb = measure_model_size_kb(mlp)
    logs = []
    for w in windows:
        t0 = time.perf_counter()
        preds, probs = predict_torch_classifier(mlp, w.X, output_is_prob=False)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        m = compute_classification_metrics(w.y, preds, probs)
        logs.append({
            "window_id": w.window_id, "regime": w.regime_label,
            "is_true_drift_point": w.is_drift_point, "adapted": False,
            "n_labels_used": 0, "adapt_time_sec": 0.0,
            "infer_ms_per_sample": infer_ms / max(len(w.y), 1), **m,
        })
    return logs, summarize_stream_v2(logs, size_kb)


def run_dliid_variant_disjoint(
    base_fp32: DNNBiLSTM,
    X_ref_cal: np.ndarray,
    X_replay_init: np.ndarray,
    y_replay_init: np.ndarray,
    windows: list[StreamWindow],
    drift_mode: str,
    adapt_cfg: AdaptationConfig,
    replay_max_size: int,
    periodic_interval: int,
    seed: int,
    feature_indices: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fw = AdaptiveDLIIDFramework(
        fp32_model=base_fp32,
        drift_mode=drift_mode,
        adapt_cfg=adapt_cfg,
        replay_max_size=replay_max_size,
        periodic_interval=periodic_interval,
        use_replay=(drift_mode != "static"),
        seed=seed,
    )
    Xr = X_ref_cal[:, feature_indices] if feature_indices is not None else X_ref_cal
    Xrep = X_replay_init[:, feature_indices] if feature_indices is not None else X_replay_init
    fw.initialize_reference(Xr, X_replay_init=Xrep, y_replay_init=y_replay_init)

    logs = []
    for w in windows:
        Xw = w.X[:, feature_indices] if feature_indices is not None else w.X
        logs.append(fw.process_window(w.window_id, Xw, w.y, w.regime_label, w.is_drift_point))
    return logs, summarize_stream_v2(logs, float(measure_model_size_kb(fw.int8_model_)))


def load_cicids_raw_segments(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    """Load CICIDS2017 chronological daily captures once with globally unique sample IDs."""
    c = cfg["datasets"]["cicids2017"]

    def cap_chron(df: pd.DataFrame, max_n: int, id_offset: int) -> tuple[pd.DataFrame, np.ndarray]:
        if len(df) > max_n:
            step = max(len(df) // max_n, 1)
            df = df.iloc[::step].iloc[:max_n]
        df = df.reset_index(drop=True)
        ids = np.arange(id_offset, id_offset + len(df), dtype=np.int64)
        return df, ids

    df_tue, ids_tue = cap_chron(load_cicids2017_day(root / c["tuesday_path"]), 45000, 2_000_000)
    df_wed, ids_wed = cap_chron(load_cicids2017_day(root / c["wednesday_path"]), 45000, 3_000_000)
    df_thu, ids_thu = cap_chron(load_cicids2017_day(root / c["thursday_web_path"]), 24000, 4_000_000)
    df_ddos, ids_ddos = cap_chron(load_cicids2017_day(root / c["friday_ddos_path"]), 24000, 5_000_000)
    df_ps, ids_ps = cap_chron(load_cicids2017_day(root / c["friday_portscan_path"]), 24000, 6_000_000)
    lcol = [col for col in df_tue.columns if col.lower() == "label"][0]

    split_w = int(0.70 * len(df_wed))
    init_df = pd.concat([df_tue, df_wed.iloc[:split_w]], ignore_index=True)
    init_ids = np.concatenate([ids_tue, ids_wed[:split_w]])
    wed_tail_df, wed_tail_ids = df_wed.iloc[split_w:].reset_index(drop=True), ids_wed[split_w:]
    return {
        "lcol": lcol,
        "init_df": init_df,
        "init_ids": init_ids,
        "stream_segments": [
            ("Wed_InDist", wed_tail_df, wed_tail_ids, 3, False, "stationary"),
            ("Thu_WebAttacks", df_thu, ids_thu, 4, True, "natural_concept_drift"),
            ("Fri_DDoS", df_ddos, ids_ddos, 4, True, "natural_concept_drift"),
            ("Fri_PortScan", df_ps, ids_ps, 4, True, "natural_concept_drift"),
        ],
    }


def compute_code_fingerprint(root: Path) -> str:
    h = hashlib.sha256()
    for rel in [
        "src/drift/detectors.py",
        "src/models/adaptive_model.py",
        "src/drift/drift_simulator.py",
        "src/data/disjoint_splits.py",
        "src/models/baselines.py",
        "src/adaptation/replay.py",
        "src/adaptation/updater.py",
        "experiments/v2/run_v2_comparative.py",
    ]:
        p = root / rel
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def compute_v2_statistics(df_all: pd.DataFrame) -> pd.DataFrame:
    """Compute paired t-test, exact Wilcoxon, Cohen's d_z, Hedges' g_z, Shapiro-Wilk, Holm-11, Holm-88, BH-FDR."""
    rows: list[dict[str, Any]] = []
    baselines = sorted([m for m in df_all["model"].unique() if m != "A_DL_IID_Proposed"])

    for sc in sorted(df_all["scenario"].unique()):
        sub = df_all[df_all["scenario"] == sc]
        prop = sub[sub["model"] == "A_DL_IID_Proposed"].sort_values("seed")["post_drift_macro_f1"].to_numpy()
        n = len(prop)
        # Small-sample Hedges' correction factor J(df) for paired differences
        df = max(n - 1, 1)
        j_corr = 1.0 - 3.0 / max(4.0 * df - 1.0, 1.0)
        for bm in baselines:
            base_df = sub[sub["model"] == bm].sort_values("seed")
            if len(base_df) != n or n < 2:
                continue
            bvals = base_df["post_drift_macro_f1"].to_numpy()
            diff = prop - bvals
            st = paired_comparison(prop, bvals)
            sw_p = float(stats.shapiro(diff)[1]) if np.std(diff, ddof=1) > 1e-12 else 1.0
            rows.append({
                "scenario": sc,
                "baseline_model": bm,
                "n_seeds": n,
                "mean_proposed": st["mean_proposed"],
                "mean_baseline": st["mean_baseline"],
                "mean_diff": st["mean_diff"],
                "std_diff": st["std_diff"],
                "cohens_dz": st["cohens_d"],
                "hedges_gz": float(st["cohens_d"] * j_corr),
                "paired_t_stat": st["paired_t_stat"],
                "paired_t_p": st["paired_t_p"],
                "wilcoxon_stat": st["wilcoxon_stat"],
                "wilcoxon_p": st["wilcoxon_p"],
                "shapiro_p": sw_p,
                "wins": int(np.sum(diff > 1e-12)),
                "ties": int(np.sum(np.abs(diff) <= 1e-12)),
                "losses": int(np.sum(diff < -1e-12)),
            })

    df_st = pd.DataFrame(rows)
    if df_st.empty:
        return df_st

    # Global BH-FDR across all M tests
    df_st["bh_global_q"] = false_discovery_control(df_st["paired_t_p"].to_numpy(), method="bh")
    df_st["bh_wilcoxon_q"] = false_discovery_control(df_st["wilcoxon_p"].to_numpy(), method="bh")

    # Global Holm-Bonferroni across all M tests
    def _holm(pvals: np.ndarray) -> np.ndarray:
        m = len(pvals)
        order = np.argsort(pvals)
        adj = np.zeros(m, dtype=np.float64)
        rm = 0.0
        for rank, idx in enumerate(order):
            rm = max(rm, min(1.0, pvals[idx] * (m - rank)))
            adj[idx] = rm
        return adj

    df_st["holm_global_p"] = _holm(df_st["paired_t_p"].to_numpy())
    df_st["holm_wilcoxon_global_p"] = _holm(df_st["wilcoxon_p"].to_numpy())

    # Within-scenario Holm-Bonferroni (11 tests per scenario)
    df_st["holm_within_scen_p"] = 1.0
    df_st["holm_within_scen_wilcoxon_p"] = 1.0
    for sc, grp in df_st.groupby("scenario"):
        df_st.loc[grp.index, "holm_within_scen_p"] = _holm(grp["paired_t_p"].to_numpy())
        df_st.loc[grp.index, "holm_within_scen_wilcoxon_p"] = _holm(grp["wilcoxon_p"].to_numpy())

    df_st["sig_raw_p05"] = df_st["paired_t_p"] < 0.05
    df_st["sig_holm_within_p05"] = df_st["holm_within_scen_p"] < 0.05
    df_st["sig_holm_global_p05"] = df_st["holm_global_p"] < 0.05
    df_st["sig_bh_global_q05"] = df_st["bh_global_q"] < 0.05
    df_st["sig_wilcoxon_holm_within_p05"] = df_st["holm_within_scen_wilcoxon_p"] < 0.05
    return df_st


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/v2_experiments.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    out_dir = root / cfg["outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    configure_quantization_engine()
    logger = get_logger("v2_comparative", out_dir / "v2_comparative.log")
    code_rev = compute_code_fingerprint(root)
    seeds = [int(s) for s in cfg["seeds"]]
    n_w = int(cfg["stream"]["n_windows"])
    w_unsw_full = int(cfg["stream"]["window_size_unsw_full"])
    w_unsw_unseen = int(cfg["stream"]["window_size_unsw_unseen"])
    w_cic = int(cfg["stream"]["window_size_cicids"])
    hat_budget = int(cfg["adaptation"]["river_hat_label_budget_per_window"])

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

    logger.info("Starting v2 Comparative Suite | code_hash=%s | seeds=%s", code_rev, seeds)

    # Load raw datasets once with globally unique sample IDs
    tr_df, te_df = load_unsw_nb15(
        root / cfg["datasets"]["unsw_nb15"]["train_path"],
        root / cfg["datasets"]["unsw_nb15"]["test_path"],
    )
    X_tr_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    X_te_df = strip_leaky_columns(te_df, extra_drop=["label", "attack_cat"])
    assert_no_leakage_columns(X_tr_df.columns)
    y_tr_all = tr_df["label"].to_numpy(dtype=np.int64)
    y_te_all = te_df["label"].to_numpy(dtype=np.int64)
    cats_tr = tr_df["attack_cat"].astype(str).to_numpy()
    cats_te = te_df["attack_cat"].astype(str).to_numpy()
    ids_unsw_tr = np.arange(0, len(tr_df), dtype=np.int64)
    ids_unsw_te = np.arange(1_000_000, 1_000_000 + len(te_df), dtype=np.int64)

    cic_raw = load_cicids_raw_segments(cfg, root)

    # Cache clean train/val-only GA indices computed on seed 42 (strictly from train/val splits!)
    ga_indices_cache: dict[str, list[int]] = {}
    all_records: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    leakage_audits: list[dict[str, Any]] = []
    seed42_trajectories: dict[str, dict[str, list[dict[str, Any]]]] = {}

    known_atks = cfg["stream"]["unsw_known_attacks"]
    unseen_atks = cfg["stream"]["unsw_unseen_attacks"]

    def _run_all_12_models(
        seed: int,
        sc_name: str,
        wins: list[StreamWindow],
        base_dliid: DNNBiLSTM,
        base_dliid_ga: DNNBiLSTM,
        ga_idx: list[int],
        base_mlp: CompactMLP,
        sk_models: dict[str, tuple[Any, float, float]],
        hat_base: Any,
        X_ref_cal: np.ndarray,
        X_rep_init: np.ndarray,
        y_rep_init: np.ndarray,
        n_train_samples: int,
    ) -> None:
        if seed == seeds[0]:
            seed42_trajectories[sc_name] = {}

        def _record(model_name: str, fn: Any) -> None:
            t_r0 = time.perf_counter()
            try:
                logs, summ = fn()
                dur = time.perf_counter() - t_r0
                all_records.append({"seed": seed, "scenario": sc_name, "model": model_name, **summ})
                manifest_rows.append({
                    "run_id": f"{sc_name}__{model_name}__s{seed}",
                    "seed": seed, "scenario": sc_name, "model": model_name,
                    "status": "ok", "error": "", "duration_sec": round(dur, 4),
                    "n_train_samples": n_train_samples,
                    "n_adaptations": summ["n_adaptations"],
                    "pre_drift_adaptations": summ["pre_drift_adaptations"],
                    "consecutive_adaptations": summ["consecutive_adaptations"],
                    "total_labels_used": summ["total_labels_used"],
                    "post_drift_macro_f1": round(summ["post_drift_macro_f1"], 6),
                    "model_size_kb": round(summ["model_size_kb"], 3),
                    "code_hash": code_rev,
                })
                if seed == seeds[0]:
                    seed42_trajectories[sc_name][model_name] = logs
            except Exception as exc:
                dur = time.perf_counter() - t_r0
                manifest_rows.append({
                    "run_id": f"{sc_name}__{model_name}__s{seed}",
                    "seed": seed, "scenario": sc_name, "model": model_name,
                    "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                    "duration_sec": round(dur, 4), "n_train_samples": n_train_samples,
                    "n_adaptations": -1, "pre_drift_adaptations": -1, "consecutive_adaptations": -1,
                    "total_labels_used": -1, "post_drift_macro_f1": float("nan"),
                    "model_size_kb": float("nan"), "code_hash": code_rev,
                })
                logger.error("FAILED %s | %s | seed=%d: %s", sc_name, model_name, seed, traceback.format_exc())

        for m_label, dmode, bm, fidx in [
            ("Static_DL_IID_INT8", "static", base_dliid, None),
            ("Static_DL_IID_GA_INT8", "static", base_dliid_ga, ga_idx),
            ("Periodic_Retrain_DL_IID", "periodic", base_dliid, None),
            ("Oracle_ADWIN_DL_IID", "supervised_adwin", base_dliid, None),
            ("A_DL_IID_Proposed", "hybrid_label_free", base_dliid, None),
        ]:
            _record(
                m_label,
                lambda dm=dmode, m0=bm, fi=fidx: run_dliid_variant_disjoint(
                    m0, X_ref_cal, X_rep_init, y_rep_init, wins, dm, adapt_cfg,
                    int(cfg["adaptation"]["replay_max_size"]), int(cfg["adaptation"]["periodic_interval"]),
                    seed, feature_indices=fi,
                ),
            )

        _record("Static_MLP", lambda: eval_static_mlp(base_mlp, wins))
        for sk_name in ["RandomForest", "XGBoost", "LightGBM"]:
            sk_clf, _, sk_kb = sk_models[sk_name]
            _record(f"Static_{sk_name}", lambda c=sk_clf, kb=sk_kb: eval_static_sklearn(c, kb, wins))

        # Adaptive XGBoost & Adaptive LightGBM (identical monitor, replay, and B=300 budget!)
        for kind, sk_key, m_label in [
            ("xgboost", "XGBoost", "Adaptive_XGBoost"),
            ("lightgbm", "LightGBM", "Adaptive_LightGBM"),
        ]:
            sk_clf, _, _ = sk_models[sk_key]
            _record(
                m_label,
                lambda k=kind, c=sk_clf: (
                    lambda res: (res[0], summarize_stream_v2(res[0], res[1]))
                )(
                    evaluate_adaptive_gbdt_stream(
                        c, k, X_ref_cal, X_rep_init, y_rep_init, wins,
                        label_budget_per_trigger=int(cfg["adaptation"]["label_budget_per_trigger"]),
                        replay_max_size=int(cfg["adaptation"]["replay_max_size"]),
                        replay_ratio=float(cfg["adaptation"]["replay_ratio"]),
                        seed=seed,
                    )
                ),
            )

        # Full-train River HAT (100% of training data!)
        _record(
            "Streaming_River_HAT",
            lambda: (
                lambda res: (res[0], summarize_stream_v2(res[0], res[1]))
            )(evaluate_river_hat_from_base(hat_base, wins, label_budget_per_window=hat_budget, seed=seed)),
        )

    for s_idx, seed in enumerate(seeds):
        t_seed0 = time.perf_counter()
        logger.info("================ SEED %d (%d/%d) ================", seed, s_idx + 1, len(seeds))
        set_global_seed(seed)

        # =====================================================================
        # PART A: UNSW-NB15 FULL (5 Scenarios: Stationary, Official, Sudden, Gradual, Recurring)
        # =====================================================================
        sp_full = make_disjoint_five_way_split(
            y_tr_all, seed=seed, dataset_tag="UNSW_Full",
            train_frac=cfg["disjoint_splits"]["train_frac"],
            val_frac=cfg["disjoint_splits"]["val_frac"],
            ref_frac=cfg["disjoint_splits"]["ref_frac"],
            replay_frac=cfg["disjoint_splits"]["replay_frac"],
            stream_frac=cfg["disjoint_splits"]["stream_frac"],
            sample_ids=ids_unsw_tr,
        )
        leakage_audits.append(sp_full.verify())

        prep_f = TabularIDSPreprocessor()
        X_tr = prep_f.fit_transform(X_tr_df.iloc[sp_full.train_idx])
        X_va = prep_f.transform(X_tr_df.iloc[sp_full.val_idx])
        X_ref = prep_f.transform(X_tr_df.iloc[sp_full.ref_cal_idx[:4000]])
        X_rep = prep_f.transform(X_tr_df.iloc[sp_full.replay_init_idx[:4000]])
        y_rep = y_tr_all[sp_full.replay_init_idx[:4000]]
        X_spool = prep_f.transform(X_tr_df.iloc[sp_full.stream_pool_idx])
        y_spool = y_tr_all[sp_full.stream_pool_idx]
        cats_spool = cats_tr[sp_full.stream_pool_idx]
        X_te = prep_f.transform(X_te_df)

        if "UNSW_Full" not in ga_indices_cache:
            ga_res = run_ga_feature_selection(X_tr, y_tr_all[sp_full.train_idx], X_va, y_tr_all[sp_full.val_idx], prep_f.feature_names, seed=seed)
            ga_indices_cache["UNSW_Full"] = ga_res.selected_indices
            logger.info("UNSW_Full GA selected %d features: %s", len(ga_res.selected_indices), ga_res.selected_names)
        ga_f = ga_indices_cache["UNSW_Full"]

        m_f = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        m_f, _ = train_torch_classifier(m_f, X_tr, y_tr_all[sp_full.train_idx], X_va, y_tr_all[sp_full.val_idx], epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"], lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed)

        m_f_ga = DNNBiLSTM(len(ga_f), 64, 1, 2, original_double_softmax=False)
        m_f_ga, _ = train_torch_classifier(m_f_ga, X_tr[:, ga_f], y_tr_all[sp_full.train_idx], X_va[:, ga_f], y_tr_all[sp_full.val_idx], epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"], lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed)

        mlp_f = CompactMLP(X_tr.shape[1], 2)
        mlp_f, _ = train_torch_classifier(mlp_f, X_tr, y_tr_all[sp_full.train_idx], X_va, y_tr_all[sp_full.val_idx], epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"], lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed)

        sk_f = fit_static_sklearn_baselines(X_tr, y_tr_all[sp_full.train_idx], seed=seed)
        hat_f, hat_f_sec, hat_f_n = train_river_hat_base(X_tr, y_tr_all[sp_full.train_idx], seed=seed)
        logger.info("Seed %d UNSW_Full River HAT trained on %d samples (100%% of train) in %.1fs", seed, hat_f_n, hat_f_sec)

        # Build strictly non-overlapping Official Shift stream (w=0..5 from stream_pool, w=6..17 from X_te)
        rng_nat = np.random.default_rng(seed)
        perm_sp = rng_nat.permutation(len(X_spool))
        perm_te = rng_nat.permutation(len(X_te))
        nat_wins: list[StreamWindow] = []
        for w in range(n_w):
            if w < n_w // 3:
                sel = perm_sp[w * w_unsw_full : (w + 1) * w_unsw_full]
                nat_wins.append(StreamWindow(w, X_spool[sel], y_spool[sel], cats_spool[sel], "UNSW_train_dist", False, "stationary", sample_ids=sp_full.stream_pool_idx[sel]))
            else:
                k = w - (n_w // 3)
                sel = perm_te[k * w_unsw_full : (k + 1) * w_unsw_full]
                nat_wins.append(StreamWindow(w, X_te[sel], y_te_all[sel], cats_te[sel], "UNSW_official_test", w == n_w // 3, "natural_capture_shift", sample_ids=ids_unsw_te[sel]))

        forb_full = {
            "train": sp_full.train_idx, "val": sp_full.val_idx,
            "ref_cal": sp_full.ref_cal_idx, "replay_init": sp_full.replay_init_idx,
        }
        unsw_full_streams = {
            "UNSW_stationary": build_controlled_stream(X_spool, y_spool, cats_spool, "stationary", n_w, w_unsw_full, seed, pool_sample_ids=sp_full.stream_pool_idx, disjoint_windows=True)[0],
            "UNSW_natural_official_shift": nat_wins,
            "UNSW_pure_sudden_covariate": build_controlled_stream(X_spool, y_spool, cats_spool, "sudden_covariate", n_w, w_unsw_full, seed, pool_sample_ids=sp_full.stream_pool_idx, disjoint_windows=True)[0],
            "UNSW_gradual_covariate": build_controlled_stream(X_spool, y_spool, cats_spool, "gradual_covariate", n_w, w_unsw_full, seed, pool_sample_ids=sp_full.stream_pool_idx, disjoint_windows=True)[0],
            "UNSW_recurring_regime": build_controlled_stream(X_spool, y_spool, cats_spool, "recurring_regime", n_w, w_unsw_full, seed, pool_sample_ids=sp_full.stream_pool_idx, disjoint_windows=True)[0],
        }
        for sc_name, wins in unsw_full_streams.items():
            aud = verify_stream_disjointness(wins, forb_full)
            leakage_audits.append({"seed": seed, "scenario": sc_name, **aud})
            _run_all_12_models(seed, sc_name, wins, m_f, m_f_ga, ga_f, mlp_f, sk_f, hat_f, X_ref, X_rep, y_rep, len(X_tr))

        # =====================================================================
        # PART B: UNSW-NB15 SEPARATED UNSEEN ATTACKS (Same Capture — Train Partition ONLY!)
        # (1) UNSW_pure_unseen_attacks (cov=0.0) & (2) UNSW_unseen_plus_covariate (cov=0.55)
        # =====================================================================
        known_mask = np.isin(cats_tr, ["Normal"] + known_atks)
        unseen_mask = np.isin(cats_tr, unseen_atks)
        known_pos = np.where(known_mask)[0]
        unseen_pos = np.where(unseen_mask)[0]

        sp_k = make_disjoint_five_way_split(
            y_tr_all[known_pos], seed=seed, dataset_tag="UNSW_KnownOnly",
            train_frac=0.60, val_frac=0.10, ref_frac=0.05, replay_frac=0.05, stream_frac=0.20,
            sample_ids=ids_unsw_tr[known_pos],
        )
        leakage_audits.append(sp_k.verify())

        prep_k = TabularIDSPreprocessor()
        Xk_tr = prep_k.fit_transform(X_tr_df.iloc[sp_k.train_idx])
        Xk_va = prep_k.transform(X_tr_df.iloc[sp_k.val_idx])
        Xk_ref = prep_k.transform(X_tr_df.iloc[sp_k.ref_cal_idx[:4000]])
        Xk_rep = prep_k.transform(X_tr_df.iloc[sp_k.replay_init_idx[:4000]])
        yk_rep = y_tr_all[sp_k.replay_init_idx[:4000]]

        # Separate stream_pool into Normal vs Known attacks + strictly disjoint Unseen attacks (same capture!)
        sp_cats = cats_tr[sp_k.stream_pool_idx]
        sp_norm_ids = sp_k.stream_pool_idx[sp_cats == "Normal"]
        sp_known_ids = sp_k.stream_pool_idx[sp_cats != "Normal"]
        X_norm_pool = prep_k.transform(X_tr_df.iloc[sp_norm_ids])
        X_known_pool = prep_k.transform(X_tr_df.iloc[sp_known_ids])
        X_unseen_pool = prep_k.transform(X_tr_df.iloc[unseen_pos])
        ids_unseen_pool = ids_unsw_tr[unseen_pos]

        if "UNSW_Known" not in ga_indices_cache:
            ga_k = run_ga_feature_selection(Xk_tr, y_tr_all[sp_k.train_idx], Xk_va, y_tr_all[sp_k.val_idx], prep_k.feature_names, seed=seed)
            ga_indices_cache["UNSW_Known"] = ga_k.selected_indices
            logger.info("UNSW_Known GA selected %d features: %s", len(ga_k.selected_indices), ga_k.selected_names)
        ga_k_idx = ga_indices_cache["UNSW_Known"]

        m_k = DNNBiLSTM(Xk_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        m_k, _ = train_torch_classifier(m_k, Xk_tr, y_tr_all[sp_k.train_idx], Xk_va, y_tr_all[sp_k.val_idx], epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"], lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed)

        m_k_ga = DNNBiLSTM(len(ga_k_idx), 64, 1, 2, original_double_softmax=False)
        m_k_ga, _ = train_torch_classifier(m_k_ga, Xk_tr[:, ga_k_idx], y_tr_all[sp_k.train_idx], Xk_va[:, ga_k_idx], y_tr_all[sp_k.val_idx], epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"], lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed)

        mlp_k = CompactMLP(Xk_tr.shape[1], 2)
        mlp_k, _ = train_torch_classifier(mlp_k, Xk_tr, y_tr_all[sp_k.train_idx], Xk_va, y_tr_all[sp_k.val_idx], epochs=cfg["initial_training"]["epochs"], batch_size=cfg["initial_training"]["batch_size"], lr=cfg["initial_training"]["lr"], early_stopping_patience=4, seed=seed)

        sk_k = fit_static_sklearn_baselines(Xk_tr, y_tr_all[sp_k.train_idx], seed=seed)
        hat_k, hat_k_sec, hat_k_n = train_river_hat_base(Xk_tr, y_tr_all[sp_k.train_idx], seed=seed)
        logger.info("Seed %d UNSW_Known River HAT trained on %d samples (100%% of train) in %.1fs", seed, hat_k_n, hat_k_sec)

        forb_k = {
            "train": sp_k.train_idx, "val": sp_k.val_idx,
            "ref_cal": sp_k.ref_cal_idx, "replay_init": sp_k.replay_init_idx,
        }
        for sc_name, cov_int in [
            ("UNSW_pure_unseen_attacks", 0.0),
            ("UNSW_unseen_plus_covariate", 0.55),
        ]:
            wins_u, _ = build_disjoint_unseen_attack_stream(
                X_norm_pool, sp_norm_ids,
                X_known_pool, sp_known_ids,
                X_unseen_pool, ids_unseen_pool,
                n_windows=n_w, window_size=w_unsw_unseen,
                covariate_intensity=cov_int, seed=seed,
            )
            aud = verify_stream_disjointness(wins_u, forb_k)
            leakage_audits.append({"seed": seed, "scenario": sc_name, **aud})
            _run_all_12_models(seed, sc_name, wins_u, m_k, m_k_ga, ga_k_idx, mlp_k, sk_k, hat_k, Xk_ref, Xk_rep, yk_rep, len(Xk_tr))

        # =====================================================================
        # PART C: CICIDS2017 NATURAL CHRONOLOGICAL MULTI-DAY STREAM
        # Strictly 4-way disjoint split of init_df (Tue + first 70% Wed) + strictly disjoint chronological days
        # =====================================================================
        lcol = cic_raw["lcol"]
        init_df = cic_raw["init_df"]
        init_ids = cic_raw["init_ids"]
        X_cic_init_df = strip_leaky_columns(init_df, extra_drop=[lcol])
        assert_no_leakage_columns(X_cic_init_df.columns)
        y_cic_init = (init_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()

        # 4-way disjoint partition of init_df: train(70%) / val(14%) / ref_cal(8%) / replay_init(8%)
        pos_c = np.arange(len(y_cic_init))
        pc_tr, pc_aux = train_test_split(pos_c, test_size=0.30, random_state=seed, stratify=y_cic_init)
        pc_va, pc_rr = train_test_split(pc_aux, test_size=0.5333, random_state=seed + 1, stratify=y_cic_init[pc_aux])
        pc_ref, pc_rep = train_test_split(pc_rr, test_size=0.50, random_state=seed + 2, stratify=y_cic_init[pc_rr])

        prep_c = TabularIDSPreprocessor()
        Xc_tr = prep_c.fit_transform(X_cic_init_df.iloc[pc_tr])
        Xc_va = prep_c.transform(X_cic_init_df.iloc[pc_va])
        Xc_ref = prep_c.transform(X_cic_init_df.iloc[pc_ref[:4000]])
        Xc_rep = prep_c.transform(X_cic_init_df.iloc[pc_rep[:4000]])
        yc_rep = y_cic_init[pc_rep[:4000]]

        # Build strictly chronological non-overlapping windows with global sample IDs
        cic_wins: list[StreamWindow] = []
        wid = 0
        for seg_name, seg_df, seg_ids, seg_nw, mark_first, dtype in cic_raw["stream_segments"]:
            Xs = prep_c.transform(strip_leaky_columns(seg_df, extra_drop=[lcol]))
            ys = (seg_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()
            chunks = np.array_split(np.arange(len(ys)), seg_nw)
            for ci, ch in enumerate(chunks):
                if len(ch) > w_cic:
                    ch = ch[:w_cic]
                cic_wins.append(StreamWindow(
                    window_id=wid, X=Xs[ch], y=ys[ch], attack_cats=None,
                    regime_label=seg_name, is_drift_point=(mark_first and ci == 0),
                    drift_type=dtype, sample_ids=seg_ids[ch],
                ))
                wid += 1

        forb_c = {
            "train": init_ids[pc_tr], "val": init_ids[pc_va],
            "ref_cal": init_ids[pc_ref], "replay_init": init_ids[pc_rep],
        }
        # Verify internal 4-way disjointness of CICIDS init too
        for a_k in forb_c:
            for b_k in forb_c:
                if a_k < b_k:
                    assert len(set(forb_c[a_k].tolist()) & set(forb_c[b_k].tolist())) == 0
        aud_c = verify_stream_disjointness(cic_wins, forb_c)
        leakage_audits.append({"seed": seed, "scenario": "CICIDS2017_natural_multiday", **aud_c})

        if "CICIDS2017" not in ga_indices_cache:
            ga_c = run_ga_feature_selection(Xc_tr, y_cic_init[pc_tr], Xc_va, y_cic_init[pc_va], prep_c.feature_names, seed=seed)
            ga_indices_cache["CICIDS2017"] = ga_c.selected_indices
            logger.info("CICIDS2017 GA selected %d features", len(ga_c.selected_indices))
        ga_c_idx = ga_indices_cache["CICIDS2017"]

        m_c = DNNBiLSTM(Xc_tr.shape[1], 64, 1, 2, original_double_softmax=False)
        m_c, _ = train_torch_classifier(m_c, Xc_tr, y_cic_init[pc_tr], Xc_va, y_cic_init[pc_va], epochs=12, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed)

        m_c_ga = DNNBiLSTM(len(ga_c_idx), 64, 1, 2, original_double_softmax=False)
        m_c_ga, _ = train_torch_classifier(m_c_ga, Xc_tr[:, ga_c_idx], y_cic_init[pc_tr], Xc_va[:, ga_c_idx], y_cic_init[pc_va], epochs=12, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed)

        mlp_c = CompactMLP(Xc_tr.shape[1], 2)
        mlp_c, _ = train_torch_classifier(mlp_c, Xc_tr, y_cic_init[pc_tr], Xc_va, y_cic_init[pc_va], epochs=12, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed)

        sk_c = fit_static_sklearn_baselines(Xc_tr, y_cic_init[pc_tr], seed=seed)
        hat_c, hat_c_sec, hat_c_n = train_river_hat_base(Xc_tr, y_cic_init[pc_tr], seed=seed)
        logger.info("Seed %d CICIDS2017 River HAT trained on %d samples (100%% of train) in %.1fs", seed, hat_c_n, hat_c_sec)

        _run_all_12_models(seed, "CICIDS2017_natural_multiday", cic_wins, m_c, m_c_ga, ga_c_idx, mlp_c, sk_c, hat_c, Xc_ref, Xc_rep, yc_rep, len(Xc_tr))

        # Incremental checkpoint after every seed!
        pd.DataFrame(all_records).to_csv(out_dir / "comparative_runs_v2.csv", index=False)
        pd.DataFrame(manifest_rows).to_csv(out_dir / "experiment_manifest_v2.csv", index=False)
        logger.info("Finished SEED %d in %.1fs | total runs so far: %d", seed, time.perf_counter() - t_seed0, len(all_records))

    # Final aggregation & statistical re-audit
    df_all = pd.DataFrame(all_records)
    df_all.to_csv(out_dir / "comparative_runs_v2.csv", index=False)

    agg_rows = []
    for (sc, m), grp in df_all.groupby(["scenario", "model"]):
        s_f1 = summarize_runs(grp["post_drift_macro_f1"].to_numpy())
        s_acc = summarize_runs(grp["post_drift_accuracy"].to_numpy())
        s_fpr = summarize_runs(grp["post_drift_fpr"].to_numpy())
        s_fnr = summarize_runs(grp["post_drift_fnr"].to_numpy())
        agg_rows.append({
            "scenario": sc,
            "model": m,
            "n_seeds": int(len(grp)),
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
            "pre_drift_adapts_mean": float(grp["pre_drift_adaptations"].mean()),
            "n_adaptations_mean": float(grp["n_adaptations"].mean()),
            "consecutive_adapts_total": int(grp["consecutive_adaptations"].sum()),
            "total_labels_mean": float(grp["total_labels_used"].mean()),
            "adapt_time_sec_mean": float(grp["total_adapt_time_sec"].mean()),
            "infer_ms_per_sample": float(grp["infer_ms_per_sample"].mean()),
            "monitor_ms_per_sample": float(grp["monitor_ms_per_sample"].mean()),
            "model_size_kb": float(grp["model_size_kb"].mean()),
        })
    df_sum = pd.DataFrame(agg_rows)
    df_sum.to_csv(out_dir / "corrected_results_summary.csv", index=False)

    df_stats = compute_v2_statistics(df_all)
    df_stats.to_csv(out_dir / "statistical_tests_v2.csv", index=False)

    save_json(
        {
            "version": "v2_corrected",
            "code_hash": code_rev,
            "environment": {"os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__},
            "seeds": seeds,
            "ga_indices": ga_indices_cache,
            "leakage_audits": leakage_audits,
            "seed42_trajectories": seed42_trajectories,
        },
        out_dir / "v2_comparative_artifacts.json",
    )
    save_json({"leakage_audits": leakage_audits}, out_dir / "leakage_audit_v2.json")
    append_execution_log(
        root / "logs/research_execution.log",
        "V2_COMPARATIVE",
        f"v2 corrected comparative suite completed: {len(df_all)} runs, {len(df_stats)} paired stats, 0 leakage verified -> results/v2_corrected/",
    )
    logger.info("ALL DONE: %d runs, %d statistical tests, %d manifest entries.", len(df_all), len(df_stats), len(manifest_rows))


if __name__ == "__main__":
    main()
