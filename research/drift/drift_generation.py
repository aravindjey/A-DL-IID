"""Phase 4 Drift Generation & Static DL-IID Degradation Analysis Script.

Evaluates how static DL-IID (with full features vs offline GA-selected features)
degrades across:
  - S0: Stationary control stream
  - S1a: Natural CICIDS2017 multi-day chronological stream (Tue -> Wed -> Thu -> Fri)
  - S1b: Natural UNSW-NB15 official train -> test stream
  - S2: Gradual covariate shift
  - S3: Sudden covariate shift
  - S4: Incremental covariate shift
  - S5: Recurring regime drift (A -> B -> A -> B)
  - S6: Unseen attack emergence (real concept drift on held-out UNSW-NB15 attacks)
  - S7: Prior probability shift (25% -> 80% -> 30% attack prevalence)
Also benchmarks label-free vs supervised drift detector responsiveness and false-alarm rates.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.data.loaders import load_cicids2017_day, load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.data.validation import assert_no_leakage_columns
from src.drift.detectors import HybridLabelFreeDriftDetector, SupervisedErrorDriftDetector
from src.drift.drift_simulator import StreamWindow, build_controlled_stream, build_unseen_attack_stream
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.original_dliid import DNNBiLSTM
from src.models.trainer import train_torch_classifier
from src.utils.logging import append_execution_log, get_logger, save_json
from src.utils.reproducibility import configure_quantization_engine, set_global_seed


def build_cicids_natural_stream(cfg: dict[str, Any], root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[StreamWindow], list[str]]:
    """Construct chronological multi-day CICIDS2017 stream (Tue+Wed train -> Tue/Wed/Thu/Fri stream)."""
    c = cfg["datasets"]["cicids2017"]
    df_tue = load_cicids2017_day(root / c["tuesday_path"])
    df_wed = load_cicids2017_day(root / c["wednesday_path"])
    df_thu = load_cicids2017_day(root / c["thursday_web_path"])
    df_ddos = load_cicids2017_day(root / c["friday_ddos_path"])
    df_ps = load_cicids2017_day(root / c["friday_portscan_path"])
    lcol = [col for col in df_tue.columns if col.lower() == "label"][0]

    def cap_chron(df: pd.DataFrame, max_n: int) -> pd.DataFrame:
        if len(df) <= max_n:
            return df.reset_index(drop=True)
        step = max(len(df) // max_n, 1)
        return df.iloc[::step].iloc[:max_n].reset_index(drop=True)

    # First 70% of Tue + Wed used for initial training; remaining 30% of Wed starts the pre-drift stream
    tue_c = cap_chron(df_tue, 45000)
    wed_c = cap_chron(df_wed, 45000)
    split_w = int(0.70 * len(wed_c))
    init_df = pd.concat([tue_c, wed_c.iloc[:split_w]], ignore_index=True)

    X_init_df = strip_leaky_columns(init_df, extra_drop=[lcol])
    assert_no_leakage_columns(X_init_df.columns)
    y_init = (init_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()

    idx = np.arange(len(init_df))
    i_tr, i_va = train_test_split(idx, test_size=0.2, random_state=42, stratify=y_init)
    prep = TabularIDSPreprocessor()
    X_tr = prep.fit_transform(X_init_df.iloc[i_tr])
    X_va = prep.transform(X_init_df.iloc[i_va])

    # Build chronological windows: Wed-tail (3 wins, in-dist) -> Thu-Web (4 wins) -> Fri-DDoS (4 wins) -> Fri-PortScan (4 wins)
    day_segments = [
        ("Wed_InDist", wed_c.iloc[split_w:], 3, False, "stationary"),
        ("Thu_WebAttacks", cap_chron(df_thu, 24000), 4, True, "natural_concept_drift"),
        ("Fri_DDoS", cap_chron(df_ddos, 24000), 4, True, "natural_concept_drift"),
        ("Fri_PortScan", cap_chron(df_ps, 24000), 4, True, "natural_concept_drift"),
    ]
    windows: list[StreamWindow] = []
    wid = 0
    for seg_name, seg_df, n_w, mark_first, dtype in day_segments:
        Xs = prep.transform(strip_leaky_columns(seg_df, extra_drop=[lcol]))
        ys = (seg_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()
        cats = seg_df[lcol].astype(str).to_numpy()
        chunks = np.array_split(np.arange(len(ys)), n_w)
        for ci, ch in enumerate(chunks):
            if len(ch) > 2000:
                ch = ch[:2000]
            windows.append(
                StreamWindow(
                    window_id=wid,
                    X=Xs[ch],
                    y=ys[ch],
                    attack_cats=cats[ch],
                    regime_label=seg_name,
                    is_drift_point=(mark_first and ci == 0),
                    drift_type=dtype,
                )
            )
            wid += 1

    return X_tr, y_init[i_tr], X_va, y_init[i_va], windows, prep.feature_names


def evaluate_static_and_detectors(
    model: DNNBiLSTM,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    windows: list[StreamWindow],
    scenario_name: str,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run static INT8 DL-IID plus all drift detectors (without adapting) to log degradation & alarms."""
    fw_static = AdaptiveDLIIDFramework(fp32_model=model, drift_mode="static", use_replay=False, seed=seed)
    fw_static.initialize_reference(X_ref, y_ref)

    # Calibrate independent label-free and supervised detectors on the exact same frozen predictions
    det_hybrid = HybridLabelFreeDriftDetector(mode="hybrid")
    det_ks = HybridLabelFreeDriftDetector(mode="ks_only")
    det_psi = HybridLabelFreeDriftDetector(mode="psi_only")
    det_mmd = HybridLabelFreeDriftDetector(mode="mmd_only")
    det_ent = HybridLabelFreeDriftDetector(mode="entropy_only")
    det_adwin = SupervisedErrorDriftDetector(method="adwin")
    det_ph = SupervisedErrorDriftDetector(method="page_hinkley")

    _, p_ref, z_ref, _ = fw_static._infer_and_embed(X_ref)
    for d in (det_hybrid, det_ks, det_psi, det_mmd, det_ent):
        d.fit_reference(X_ref, z_ref, p_ref, calibrate_thresholds=True, seed=seed)

    win_logs: list[dict[str, Any]] = []
    for win in windows:
        preds, probs, reps, infer_ms = fw_static._infer_and_embed(win.X)
        from src.evaluation.metrics import compute_classification_metrics
        m = compute_classification_metrics(win.y, preds, probs)

        r_hyb = det_hybrid.detect(win.X, reps, probs, seed=seed + win.window_id)
        r_ks = det_ks.detect(win.X, reps, probs, seed=seed + win.window_id)
        r_psi = det_psi.detect(win.X, reps, probs, seed=seed + win.window_id)
        r_mmd = det_mmd.detect(win.X, reps, probs, seed=seed + win.window_id)
        r_ent = det_ent.detect(win.X, reps, probs, seed=seed + win.window_id)
        r_adw = det_adwin.update_window(win.y, preds)
        r_ph = det_ph.update_window(win.y, preds)

        win_logs.append({
            "scenario": scenario_name,
            "window_id": win.window_id,
            "regime": win.regime_label,
            "drift_type": win.drift_type,
            "is_true_drift_point": win.is_drift_point,
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "f1": m["f1"],
            "recall": m["recall"],
            "fpr": m["fpr"],
            "fnr": m["fnr"],
            "roc_auc": m.get("roc_auc", float("nan")),
            "pr_auc": m.get("pr_auc", float("nan")),
            "composite_score": r_hyb["composite_score"],
            "ks_mean_topk": r_hyb["ks_mean_topk"],
            "psi_mean_topk": r_hyb["psi_mean_topk"],
            "mmd2": r_hyb["mmd2"],
            "entropy_mean": r_hyb["entropy_mean"],
            "alarm_hybrid": r_hyb["drift_detected"],
            "alarm_ks": r_ks["drift_detected"],
            "alarm_psi": r_psi["drift_detected"],
            "alarm_mmd": r_mmd["drift_detected"],
            "alarm_entropy": r_ent["drift_detected"],
            "alarm_adwin": r_adw["drift_detected"],
            "alarm_ph": r_ph["drift_detected"],
        })

    pre = [w["macro_f1"] for w in win_logs if w["drift_type"] == "stationary"]
    post = [w["macro_f1"] for w in win_logs if w["drift_type"] != "stationary"]
    pre_mean = float(np.mean(pre)) if pre else float(win_logs[0]["macro_f1"])
    post_mean = float(np.mean(post)) if post else pre_mean
    post_min = float(np.min(post)) if post else float(np.min([w["macro_f1"] for w in win_logs]))

    summary = {
        "scenario": scenario_name,
        "n_windows": len(win_logs),
        "pre_drift_macro_f1": pre_mean,
        "post_drift_macro_f1": post_mean,
        "min_macro_f1": post_min,
        "max_degradation": pre_mean - post_min,
        "mean_degradation": pre_mean - post_mean,
        "post_drift_fpr": float(np.mean([w["fpr"] for w in win_logs if w["drift_type"] != "stationary"])) if post else float(np.mean([w["fpr"] for w in win_logs])),
        "post_drift_fnr": float(np.mean([w["fnr"] for w in win_logs if w["drift_type"] != "stationary"])) if post else float(np.mean([w["fnr"] for w in win_logs])),
        "alarms_hybrid": int(sum(w["alarm_hybrid"] for w in win_logs)),
        "alarms_ks": int(sum(w["alarm_ks"] for w in win_logs)),
        "alarms_psi": int(sum(w["alarm_psi"] for w in win_logs)),
        "alarms_mmd": int(sum(w["alarm_mmd"] for w in win_logs)),
        "alarms_entropy": int(sum(w["alarm_entropy"] for w in win_logs)),
        "alarms_adwin": int(sum(w["alarm_adwin"] for w in win_logs)),
        "alarms_ph": int(sum(w["alarm_ph"] for w in win_logs)),
    }
    return win_logs, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    with (root / args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    configure_quantization_engine()
    seed = int(cfg["seeds"][0])
    set_global_seed(seed)
    logger = get_logger("phase4_drift", root / "results/logs/phase4_drift.log")

    # 1. Load UNSW-NB15 sanitized official split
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

    idx = np.arange(len(tr_df))
    i_tr, i_va = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_tr_all)
    prep = TabularIDSPreprocessor()
    X_tr = prep.fit_transform(X_tr_df.iloc[i_tr])
    X_va = prep.transform(X_tr_df.iloc[i_va])
    X_te = prep.transform(X_te_df)

    # Train base static DL-IID on full UNSW-NB15 train
    base_model = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    base_model, _ = train_torch_classifier(
        base_model, X_tr, y_tr_all[i_tr], X_va, y_tr_all[i_va],
        epochs=cfg["initial_training"]["epochs"],
        batch_size=cfg["initial_training"]["batch_size"],
        lr=cfg["initial_training"]["lr"],
        early_stopping_patience=cfg["initial_training"]["early_stopping_patience"],
        seed=seed,
    )

    all_logs: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    n_w = int(cfg["stream"]["n_windows"])
    w_sz = int(cfg["stream"]["window_size"])

    # Controlled scenarios S0, S2, S3, S4, S5, S7 on UNSW-NB15 held-out validation+test pool
    for sc_name in ["stationary", "sudden_covariate", "gradual_covariate", "incremental_covariate", "recurring_regime", "prior_shift"]:
        wins, _ = build_controlled_stream(
            X_va, y_tr_all[i_va], cats_tr[i_va],
            scenario=sc_name, n_windows=n_w, window_size=w_sz, seed=seed,
        )
        wlogs, summ = evaluate_static_and_detectors(base_model, X_va, y_tr_all[i_va], wins, f"UNSW_{sc_name}", seed=seed)
        all_logs[f"UNSW_{sc_name}"] = wlogs
        summaries.append(summ)
        logger.info("Drift [%s]: pre=%.4f post=%.4f min=%.4f drop=%.4f hybrid_alarms=%d adwin_alarms=%d",
                    summ["scenario"], summ["pre_drift_macro_f1"], summ["post_drift_macro_f1"],
                    summ["min_macro_f1"], summ["max_degradation"], summ["alarms_hybrid"], summ["alarms_adwin"])

    # S1b: Natural UNSW-NB15 official capture shift stream (first 6 windows from val, next 12 from official test!)
    rng = np.random.default_rng(seed)
    nat_unsw_wins: list[StreamWindow] = []
    for w in range(n_w):
        if w < n_w // 3:
            p = rng.choice(len(X_va), size=w_sz, replace=False)
            nat_unsw_wins.append(StreamWindow(w, X_va[p], y_tr_all[i_va][p], cats_tr[i_va][p], "UNSW_train_dist", False, "stationary"))
        else:
            p = rng.choice(len(X_te), size=w_sz, replace=False)
            nat_unsw_wins.append(StreamWindow(w, X_te[p], y_te_all[p], cats_te[p], "UNSW_official_test_shift", w == n_w // 3, "natural_capture_shift"))
    wlogs, summ = evaluate_static_and_detectors(base_model, X_va, y_tr_all[i_va], nat_unsw_wins, "UNSW_natural_official_shift", seed=seed)
    all_logs["UNSW_natural_official_shift"] = wlogs
    summaries.append(summ)
    logger.info("Drift [UNSW_natural_official_shift]: pre=%.4f post=%.4f min=%.4f hybrid_alarms=%d",
                summ["pre_drift_macro_f1"], summ["post_drift_macro_f1"], summ["min_macro_f1"], summ["alarms_hybrid"])

    # S6: Unseen attack emergence (train strictly on Normal + known attacks; stream introduces 6 withheld attacks!)
    known_atks = cfg["stream"]["unsw_known_attacks"]
    unseen_atks = cfg["stream"]["unsw_unseen_attacks"]
    keep_mask = np.isin(cats_tr, ["Normal"] + known_atks)
    X_known_df = X_tr_df.loc[keep_mask].reset_index(drop=True)
    y_known = y_tr_all[keep_mask]
    ik = np.arange(len(y_known))
    ik_tr, ik_va = train_test_split(ik, test_size=0.2, random_state=seed, stratify=y_known)
    prep_k = TabularIDSPreprocessor()
    Xk_tr = prep_k.fit_transform(X_known_df.iloc[ik_tr])
    Xk_va = prep_k.transform(X_known_df.iloc[ik_va])
    Xk_te = prep_k.transform(X_te_df)

    m_known = DNNBiLSTM(Xk_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    m_known, _ = train_torch_classifier(
        m_known, Xk_tr, y_known[ik_tr], Xk_va, y_known[ik_va],
        epochs=cfg["initial_training"]["epochs"],
        batch_size=cfg["initial_training"]["batch_size"],
        lr=cfg["initial_training"]["lr"],
        early_stopping_patience=cfg["initial_training"]["early_stopping_patience"],
        seed=seed,
    )
    unseen_wins, _ = build_unseen_attack_stream(
        Xk_te, y_te_all, cats_te, known_attacks=known_atks, unseen_attacks=unseen_atks,
        n_windows=n_w, window_size=w_sz, shift_benign_after_t0=True, seed=seed,
    )
    wlogs, summ = evaluate_static_and_detectors(m_known, Xk_va, y_known[ik_va], unseen_wins, "UNSW_unseen_attack_emergence", seed=seed)
    all_logs["UNSW_unseen_attack_emergence"] = wlogs
    summaries.append(summ)
    logger.info("Drift [UNSW_unseen_attack_emergence]: pre=%.4f post=%.4f min=%.4f hybrid_alarms=%d",
                summ["pre_drift_macro_f1"], summ["post_drift_macro_f1"], summ["min_macro_f1"], summ["alarms_hybrid"])

    # S1a: CICIDS2017 natural chronological multi-day stream
    Xc_tr, yc_tr, Xc_va, yc_va, cic_wins, _ = build_cicids_natural_stream(cfg, root)
    m_cic = DNNBiLSTM(Xc_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    m_cic, _ = train_torch_classifier(
        m_cic, Xc_tr, yc_tr, Xc_va, yc_va,
        epochs=12, batch_size=256, lr=0.001, early_stopping_patience=4, seed=seed,
    )
    wlogs, summ = evaluate_static_and_detectors(m_cic, Xc_va, yc_va, cic_wins, "CICIDS2017_natural_multiday", seed=seed)
    all_logs["CICIDS2017_natural_multiday"] = wlogs
    summaries.append(summ)
    logger.info("Drift [CICIDS2017_natural_multiday]: pre=%.4f post=%.4f min=%.4f hybrid_alarms=%d",
                summ["pre_drift_macro_f1"], summ["post_drift_macro_f1"], summ["min_macro_f1"], summ["alarms_hybrid"])

    df_sum = pd.DataFrame(summaries)
    out_csv = root / cfg["outputs"]["drift_summary_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_csv, index=False)
    save_json({"summaries": summaries, "window_logs": all_logs}, root / cfg["outputs"]["drift_logs_json"])

    append_execution_log(
        root / "logs/research_execution.log",
        "PHASE4",
        f"Drift degradation experiments finished across {len(summaries)} scenarios -> {cfg['outputs']['drift_summary_csv']}",
    )
    logger.info("Saved Phase 4 drift summary to %s", out_csv)


if __name__ == "__main__":
    main()
