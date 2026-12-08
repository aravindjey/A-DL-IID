"""Phase 3 Baseline Reproduction Script for Khan et al. (2025) DL-IID.

Executes and logs both:
  (A) Faithful as-coded reproductions (RF Fingerprinting, UNSW-NB15 leaky audit)
  (B) Scientifically valid leakage-sanitized baselines (UNSW-NB15 official split
      binary & 10-class, CICIDS2017 DDoS & multi-day temporal generalization).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.data.loaders import (
    load_cicids2017_day,
    load_rf_fingerprinting,
    load_unsw_nb15,
)
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.data.validation import assert_no_leakage_columns
from src.features.selection import run_ga_feature_selection
from src.models.original_dliid import DNNBiLSTM, quantize_dliid_dynamic
from src.models.trainer import evaluate_torch_model_full, train_torch_classifier
from src.utils.logging import append_execution_log, get_logger, save_json
from src.utils.reproducibility import (
    configure_quantization_engine,
    get_environment_metadata,
    set_global_seed,
)


def run_rf_reproduction(cfg: dict[str, Any], root: Path, logger: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Faithfully reproduce Khan et al. (2025) RF Fingerprinting DLB, DLB+GA, and DL-IID+GA."""
    seed = int(cfg["seed"])
    set_global_seed(seed)
    csv_path = root / cfg["datasets"]["rf_fingerprinting"]["csv_path"]
    df = load_rf_fingerprinting(csv_path, replicate_header_bug=True)
    logger.info("RF dataset loaded (as-coded header bug): shape=%s", df.shape)

    # Exact unscaled K-Means pseudo-labeling from DL_IID_with_XAI.ipynb Cell 10
    kmeans = KMeans(n_clusters=2, random_state=42, n_init="auto")
    y = kmeans.fit_predict(df)
    X = df.to_numpy(dtype=np.float32)

    rows: list[dict[str, Any]] = []
    histories: dict[str, Any] = {}

    # 1. DLB (all 7 features, test_size=0.2, 20 epochs, double_softmax=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.2, random_state=42)
    sc = StandardScaler()
    X_tr_s, X_va_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_va), sc.transform(X_te)

    m_all = DNNBiLSTM(
        input_size=X_tr_s.shape[1],
        hidden_size=cfg["model"]["hidden_size"],
        lstm_layers=cfg["model"]["lstm_layers"],
        output_size=2,
        original_double_softmax=True,
    )
    m_all, meta_all = train_torch_classifier(
        m_all, X_tr_s, y_tr, X_va_s, y_va,
        epochs=cfg["training"]["rf_epochs_all"],
        batch_size=cfg["training"]["batch_size_original"],
        lr=cfg["training"]["lr_original"],
        seed=seed,
    )
    res_all = evaluate_torch_model_full(m_all, X_te_s, y_te, output_is_prob=True)
    res_all.update({
        "dataset": "RF_Fingerprinting",
        "protocol": "as_coded_kmeans_random80_20",
        "model": "DLB_All7_FP32",
        "n_features": 7,
        "quantized": False,
        "train_time_sec": meta_all["train_time_sec"],
    })
    rows.append(res_all)
    histories["RF_DLB_All7"] = meta_all["history"]
    logger.info("RF DLB All7: acc=%.4f f1=%.4f size=%.2f KB", res_all["accuracy"], res_all["f1"], res_all["model_size_kb"])

    # 2. DLB + GA (features [0, 4], test_size=0.3 as in notebook Cell 55, 50 epochs)
    ga_idx = cfg["datasets"]["rf_fingerprinting"]["ga_selected_indices"]
    X_ga = X[:, ga_idx]
    X_tr, X_te, y_tr, y_te = train_test_split(X_ga, y, test_size=0.3, random_state=42)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.2, random_state=42)
    sc_ga = StandardScaler()
    X_tr_s, X_va_s, X_te_s = sc_ga.fit_transform(X_tr), sc_ga.transform(X_va), sc_ga.transform(X_te)

    m_ga = DNNBiLSTM(
        input_size=len(ga_idx),
        hidden_size=cfg["model"]["hidden_size"],
        lstm_layers=cfg["model"]["lstm_layers"],
        output_size=2,
        original_double_softmax=True,
    )
    m_ga, meta_ga = train_torch_classifier(
        m_ga, X_tr_s, y_tr, X_va_s, y_va,
        epochs=cfg["training"]["rf_epochs_ga"],
        batch_size=cfg["training"]["batch_size_original"],
        lr=cfg["training"]["lr_original"],
        seed=seed,
    )
    res_ga = evaluate_torch_model_full(m_ga, X_te_s, y_te, output_is_prob=True)
    res_ga.update({
        "dataset": "RF_Fingerprinting",
        "protocol": "as_coded_kmeans_random70_30",
        "model": "DLB_GA2_FP32",
        "n_features": len(ga_idx),
        "quantized": False,
        "train_time_sec": meta_ga["train_time_sec"],
    })
    rows.append(res_ga)
    histories["RF_DLB_GA2"] = meta_ga["history"]

    # 3. DL-IID + GA (INT8 Dynamic Quantization on {nn.LSTM})
    m_q = quantize_dliid_dynamic(m_ga, quantize_linear=False)
    res_q = evaluate_torch_model_full(m_q, X_te_s, y_te, output_is_prob=True)
    res_q.update({
        "dataset": "RF_Fingerprinting",
        "protocol": "as_coded_kmeans_random70_30",
        "model": "DL_IID_GA2_INT8",
        "n_features": len(ga_idx),
        "quantized": True,
        "train_time_sec": meta_ga["train_time_sec"],
    })
    rows.append(res_q)
    logger.info("RF DL-IID+GA INT8: acc=%.4f prec=%.4f rec=%.4f f1=%.4f size=%.2f KB",
                res_q["accuracy"], res_q["precision"], res_q["recall"], res_q["f1"], res_q["model_size_kb"])
    return rows, histories


def run_unsw_reproduction(cfg: dict[str, Any], root: Path, logger: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reproduce UNSW-NB15 under (a) leaky as-coded, (b) sanitized random split, and (c) sanitized official shift split."""
    seed = int(cfg["seed"])
    tr_df, te_df = load_unsw_nb15(
        root / cfg["datasets"]["unsw_nb15"]["train_path"],
        root / cfg["datasets"]["unsw_nb15"]["test_path"],
    )
    rows: list[dict[str, Any]] = []
    histories: dict[str, Any] = {}

    # (a) As-coded LEAKY reproduction on training-set.csv only (demonstrating target leakage)
    set_global_seed(seed)
    X_leak = tr_df.drop(columns=["label"]).copy()
    y_leak = tr_df["label"].to_numpy(dtype=np.int64)
    for col in X_leak.select_dtypes(include=["object"]).columns:
        X_leak[col] = LabelEncoder().fit_transform(X_leak[col].astype(str))
    X_leak = X_leak.replace([np.inf, -np.inf], np.nan).fillna(X_leak.mean(numeric_only=True))
    X_tr, X_te, y_tr, y_te = train_test_split(X_leak.to_numpy(dtype=np.float32), y_leak, test_size=0.2, random_state=42)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.2, random_state=42)
    sc = StandardScaler()
    X_tr_s, X_va_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_va), sc.transform(X_te)

    m_leak = DNNBiLSTM(X_tr_s.shape[1], 64, 1, 2, original_double_softmax=True)
    m_leak, meta_leak = train_torch_classifier(
        m_leak, X_tr_s, y_tr, X_va_s, y_va, epochs=10, batch_size=128, lr=0.0005, seed=seed
    )
    res_leak = evaluate_torch_model_full(m_leak, X_te_s, y_te, output_is_prob=True)
    res_leak.update({
        "dataset": "UNSW_NB15",
        "protocol": "as_coded_LEAKY_random_split",
        "model": "DLB_Leaky44_FP32",
        "n_features": int(X_tr_s.shape[1]),
        "quantized": False,
        "train_time_sec": meta_leak["train_time_sec"],
    })
    rows.append(res_leak)
    logger.info("UNSW Leaky audit (id+attack_cat kept): acc=%.4f f1=%.4f", res_leak["accuracy"], res_leak["f1"])

    # (b) Leakage-Sanitized Official Train -> Official Test Split (Binary)
    set_global_seed(seed)
    X_tr_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    X_te_df = strip_leaky_columns(te_df, extra_drop=["label", "attack_cat"])
    assert_no_leakage_columns(X_tr_df.columns, forbidden_extra=["label", "attack_cat"])
    y_tr_all = tr_df["label"].to_numpy(dtype=np.int64)
    y_te_off = te_df["label"].to_numpy(dtype=np.int64)

    # Random i.i.d. split inside training-set (sanitized) for fair comparison against official shift split
    idx_all = np.arange(len(X_tr_df))
    idx_tr_r, idx_te_r = train_test_split(idx_all, test_size=0.2, random_state=42, stratify=y_tr_all)
    idx_tr_r, idx_va_r = train_test_split(idx_tr_r, test_size=0.2, random_state=42, stratify=y_tr_all[idx_tr_r])
    prep_r = TabularIDSPreprocessor()
    X_tr_r = prep_r.fit_transform(X_tr_df.iloc[idx_tr_r])
    X_va_r = prep_r.transform(X_tr_df.iloc[idx_va_r])
    X_te_r = prep_r.transform(X_tr_df.iloc[idx_te_r])

    m_iid = DNNBiLSTM(X_tr_r.shape[1], 64, 1, 2, original_double_softmax=False)
    m_iid, meta_iid = train_torch_classifier(
        m_iid, X_tr_r, y_tr_all[idx_tr_r], X_va_r, y_tr_all[idx_va_r],
        epochs=cfg["training"]["unsw_epochs"], batch_size=cfg["training"]["batch_size_clean"],
        lr=cfg["training"]["lr_clean"], early_stopping_patience=5, seed=seed,
    )
    res_iid = evaluate_torch_model_full(m_iid, X_te_r, y_tr_all[idx_te_r], output_is_prob=False)
    res_iid.update({
        "dataset": "UNSW_NB15",
        "protocol": "sanitized_iid_random80_20",
        "model": "DLB_Sanitized42_FP32",
        "n_features": int(X_tr_r.shape[1]),
        "quantized": False,
        "train_time_sec": meta_iid["train_time_sec"],
    })
    rows.append(res_iid)
    logger.info("UNSW Sanitized i.i.d.: acc=%.4f macro_f1=%.4f fpr=%.4f", res_iid["accuracy"], res_iid["macro_f1"], res_iid["fpr"])

    # Official Train -> Official Test Split (natural distribution shift!)
    idx_tr_o, idx_va_o = train_test_split(idx_all, test_size=0.2, random_state=42, stratify=y_tr_all)
    prep_o = TabularIDSPreprocessor()
    X_tr_o = prep_o.fit_transform(X_tr_df.iloc[idx_tr_o])
    X_va_o = prep_o.transform(X_tr_df.iloc[idx_va_o])
    X_te_o = prep_o.transform(X_te_df)

    # Full 42 features (clean logits)
    m_off = DNNBiLSTM(X_tr_o.shape[1], 64, 1, 2, original_double_softmax=False)
    m_off, meta_off = train_torch_classifier(
        m_off, X_tr_o, y_tr_all[idx_tr_o], X_va_o, y_tr_all[idx_va_o],
        epochs=cfg["training"]["unsw_epochs"], batch_size=cfg["training"]["batch_size_clean"],
        lr=cfg["training"]["lr_clean"], early_stopping_patience=5, seed=seed,
    )
    res_off = evaluate_torch_model_full(m_off, X_te_o, y_te_off, output_is_prob=False)
    res_off.update({
        "dataset": "UNSW_NB15",
        "protocol": "sanitized_official_train_to_test",
        "model": "DLB_Sanitized42_FP32",
        "n_features": int(X_tr_o.shape[1]),
        "quantized": False,
        "train_time_sec": meta_off["train_time_sec"],
    })
    rows.append(res_off)
    histories["UNSW_Official_DLB_All42"] = meta_off["history"]

    # Leakage-free GA feature selection on official train/val ONLY
    ga_res = run_ga_feature_selection(
        X_tr_o, y_tr_all[idx_tr_o], X_va_o, y_tr_all[idx_va_o],
        feature_names=prep_o.feature_names,
        pop_size=cfg["ga"]["pop_size"],
        n_generations=cfg["ga"]["n_generations"],
        crossover_prob=cfg["ga"]["crossover_prob"],
        mutation_prob=cfg["ga"]["mutation_prob"],
        parsimony_weight=cfg["ga"]["parsimony_weight"],
        seed=seed,
    )
    sel_idx = ga_res.selected_indices
    logger.info("UNSW Sanitized GA selected %d/%d features: %s", len(sel_idx), len(prep_o.feature_names), ga_res.selected_names)

    m_off_ga = DNNBiLSTM(len(sel_idx), 64, 1, 2, original_double_softmax=False)
    m_off_ga, meta_off_ga = train_torch_classifier(
        m_off_ga, X_tr_o[:, sel_idx], y_tr_all[idx_tr_o], X_va_o[:, sel_idx], y_tr_all[idx_va_o],
        epochs=cfg["training"]["unsw_epochs"], batch_size=cfg["training"]["batch_size_clean"],
        lr=cfg["training"]["lr_clean"], early_stopping_patience=5, seed=seed,
    )
    res_off_ga = evaluate_torch_model_full(m_off_ga, X_te_o[:, sel_idx], y_te_off, output_is_prob=False)
    res_off_ga.update({
        "dataset": "UNSW_NB15",
        "protocol": "sanitized_official_train_to_test",
        "model": f"DLB_GA{len(sel_idx)}_FP32",
        "n_features": len(sel_idx),
        "quantized": False,
        "train_time_sec": meta_off_ga["train_time_sec"],
    })
    rows.append(res_off_ga)
    histories["UNSW_Official_DLB_GA"] = meta_off_ga["history"]

    # Dynamic Quantization INT8 (LSTM only = Khan et al.; LSTM+Linear = full INT8)
    m_off_q = quantize_dliid_dynamic(m_off_ga, quantize_linear=False)
    res_off_q = evaluate_torch_model_full(m_off_q, X_te_o[:, sel_idx], y_te_off, output_is_prob=False)
    res_off_q.update({
        "dataset": "UNSW_NB15",
        "protocol": "sanitized_official_train_to_test",
        "model": f"DL_IID_GA{len(sel_idx)}_INT8_LSTM",
        "n_features": len(sel_idx),
        "quantized": True,
        "train_time_sec": meta_off_ga["train_time_sec"],
    })
    rows.append(res_off_q)

    m_off_qfull = quantize_dliid_dynamic(m_off_ga, quantize_linear=True)
    res_off_qfull = evaluate_torch_model_full(m_off_qfull, X_te_o[:, sel_idx], y_te_off, output_is_prob=False)
    res_off_qfull.update({
        "dataset": "UNSW_NB15",
        "protocol": "sanitized_official_train_to_test",
        "model": f"DL_IID_GA{len(sel_idx)}_INT8_Full",
        "n_features": len(sel_idx),
        "quantized": True,
        "train_time_sec": meta_off_ga["train_time_sec"],
    })
    rows.append(res_off_qfull)
    logger.info("UNSW Official Shift DL-IID+GA INT8: acc=%.4f macro_f1=%.4f fpr=%.4f size=%.2f KB (full INT8=%.2f KB)",
                res_off_q["accuracy"], res_off_q["macro_f1"], res_off_q["fpr"],
                res_off_q["model_size_kb"], res_off_qfull["model_size_kb"])

    # (c) UNSW-NB15 10-Class Multiclass on Official Train -> Test (exposes minority attack recall!)
    set_global_seed(seed)
    le_mc = LabelEncoder()
    y_tr_mc = le_mc.fit_transform(tr_df["attack_cat"].astype(str))
    y_te_mc = le_mc.transform(te_df["attack_cat"].astype(str))
    n_classes = len(le_mc.classes_)
    m_mc = DNNBiLSTM(X_tr_o.shape[1], 64, 1, n_classes, original_double_softmax=False)
    m_mc, meta_mc = train_torch_classifier(
        m_mc, X_tr_o, y_tr_mc[idx_tr_o], X_va_o, y_tr_mc[idx_va_o],
        epochs=cfg["training"]["unsw_epochs"], batch_size=cfg["training"]["batch_size_clean"],
        lr=cfg["training"]["lr_clean"], early_stopping_patience=5, seed=seed,
    )
    m_mc_q = quantize_dliid_dynamic(m_mc, quantize_linear=False)
    res_mc = evaluate_torch_model_full(m_mc_q, X_te_o, y_te_mc, output_is_prob=False)
    # Map integer class ids to human-readable attack names
    res_mc["per_class_f1_named"] = {
        str(le_mc.classes_[k]): round(v, 4) for k, v in res_mc.get("per_class_f1", {}).items()
    }
    res_mc["per_class_recall_named"] = {
        str(le_mc.classes_[k]): round(v, 4) for k, v in res_mc.get("per_class_recall", {}).items()
    }
    res_mc.update({
        "dataset": "UNSW_NB15_10Class",
        "protocol": "sanitized_official_train_to_test",
        "model": "DL_IID_All42_INT8_10Class",
        "n_features": int(X_tr_o.shape[1]),
        "quantized": True,
        "train_time_sec": meta_mc["train_time_sec"],
    })
    rows.append(res_mc)
    logger.info("UNSW 10-Class Official Shift: acc=%.4f macro_f1=%.4f weighted_f1=%.4f per_class_f1=%s",
                res_mc["accuracy"], res_mc["macro_f1"], res_mc["weighted_f1"], res_mc["per_class_f1_named"])

    # Save GA feature subset metadata for downstream phases
    save_json(
        {
            "unsw_ga_indices": sel_idx,
            "unsw_ga_names": ga_res.selected_names,
            "unsw_all_features": prep_o.feature_names,
            "unsw_multiclass_classes": le_mc.classes_.tolist(),
            "unsw_multiclass_per_class_f1": res_mc["per_class_f1_named"],
            "unsw_multiclass_per_class_recall": res_mc["per_class_recall_named"],
        },
        root / "results/logs/unsw_baseline_artifacts.json",
    )
    return rows, histories


def run_cicids_reproduction(cfg: dict[str, Any], root: Path, logger: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reproduce CICIDS2017 DDoS (sanitized) and test natural temporal generalization across capture days."""
    seed = int(cfg["seed"])
    set_global_seed(seed)
    rows: list[dict[str, Any]] = []
    histories: dict[str, Any] = {}

    # 1. Sanitized Friday-DDoS (matches Khan et al. dataset subset without IP/FlowID/Timestamp leakage)
    df_ddos = load_cicids2017_day(root / cfg["datasets"]["cicids2017"]["ddos_path"])
    lcol = [c for c in df_ddos.columns if c.lower() == "label"][0]
    y_ddos = (df_ddos[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()
    X_ddos_df = strip_leaky_columns(df_ddos, extra_drop=[lcol])
    assert_no_leakage_columns(X_ddos_df.columns)

    idx = np.arange(len(df_ddos))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=42, stratify=y_ddos)
    idx_tr, idx_va = train_test_split(idx_tr, test_size=0.2, random_state=42, stratify=y_ddos[idx_tr])
    prep = TabularIDSPreprocessor()
    X_tr = prep.fit_transform(X_ddos_df.iloc[idx_tr])
    X_va = prep.transform(X_ddos_df.iloc[idx_va])
    X_te = prep.transform(X_ddos_df.iloc[idx_te])

    m_ddos = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    m_ddos, meta_ddos = train_torch_classifier(
        m_ddos, X_tr, y_ddos[idx_tr], X_va, y_ddos[idx_va],
        epochs=cfg["training"]["cicids_epochs"], batch_size=256, lr=0.001,
        early_stopping_patience=4, seed=seed,
    )
    m_ddos_q = quantize_dliid_dynamic(m_ddos, quantize_linear=False)
    res_ddos = evaluate_torch_model_full(m_ddos_q, X_te, y_ddos[idx_te], output_is_prob=False)
    res_ddos.update({
        "dataset": "CICIDS2017_DDoS",
        "protocol": "sanitized_iid_random80_20",
        "model": "DL_IID_Sanitized_INT8",
        "n_features": int(X_tr.shape[1]),
        "quantized": True,
        "train_time_sec": meta_ddos["train_time_sec"],
    })
    rows.append(res_ddos)
    histories["CICIDS2017_DDoS_DLB"] = meta_ddos["history"]
    logger.info("CICIDS2017 DDoS Sanitized INT8: acc=%.4f macro_f1=%.4f size=%.2f KB",
                res_ddos["accuracy"], res_ddos["macro_f1"], res_ddos["model_size_kb"])

    # 2. Natural Multi-Day Temporal Shift: Train on Tuesday + Wednesday -> Test on Thu-WebAttacks, Fri-DDoS, Fri-PortScan
    df_tue = load_cicids2017_day(root / cfg["datasets"]["cicids2017"]["tuesday_path"])
    df_wed = load_cicids2017_day(root / cfg["datasets"]["cicids2017"]["wednesday_path"])
    df_thu = load_cicids2017_day(root / cfg["datasets"]["cicids2017"]["thursday_web_path"])
    df_ps = load_cicids2017_day(root / cfg["datasets"]["cicids2017"]["friday_portscan_path"])

    # Stride subsample large days deterministically to keep memory/time modest while preserving temporal order
    def cap_df(df: pd.DataFrame, max_n: int) -> pd.DataFrame:
        if len(df) <= max_n:
            return df.reset_index(drop=True)
        step = max(len(df) // max_n, 1)
        return df.iloc[::step].iloc[:max_n].reset_index(drop=True)

    tr_multi = pd.concat([cap_df(df_tue, 60000), cap_df(df_wed, 60000)], ignore_index=True)
    y_tr_m = (tr_multi[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()
    X_tr_m_df = strip_leaky_columns(tr_multi, extra_drop=[lcol])

    idx_m = np.arange(len(tr_multi))
    im_tr, im_va = train_test_split(idx_m, test_size=0.2, random_state=42, stratify=y_tr_m)
    prep_m = TabularIDSPreprocessor()
    X_m_tr = prep_m.fit_transform(X_tr_m_df.iloc[im_tr])
    X_m_va = prep_m.transform(X_tr_m_df.iloc[im_va])

    m_temp = DNNBiLSTM(X_m_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    m_temp, meta_temp = train_torch_classifier(
        m_temp, X_m_tr, y_tr_m[im_tr], X_m_va, y_tr_m[im_va],
        epochs=cfg["training"]["cicids_epochs"], batch_size=256, lr=0.001,
        early_stopping_patience=4, seed=seed,
    )
    m_temp_q = quantize_dliid_dynamic(m_temp, quantize_linear=False)

    # Evaluate on Tue/Wed validation (in-distribution) vs Thu/Fri unseen days (natural temporal drift!)
    for tag, eval_df in [
        ("TueWed_InDist_Val", tr_multi.iloc[im_va]),
        ("Thu_WebAttacks_Shift", cap_df(df_thu, 60000)),
        ("Fri_DDoS_Shift", cap_df(df_ddos, 60000)),
        ("Fri_PortScan_Shift", cap_df(df_ps, 60000)),
    ]:
        y_ev = (eval_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()
        X_ev = prep_m.transform(strip_leaky_columns(eval_df, extra_drop=[lcol]))
        r = evaluate_torch_model_full(m_temp_q, X_ev, y_ev, output_is_prob=False)
        r.update({
            "dataset": "CICIDS2017_Temporal",
            "protocol": f"train_TueWed_eval_{tag}",
            "model": "Static_DL_IID_INT8",
            "n_features": int(X_m_tr.shape[1]),
            "quantized": True,
            "train_time_sec": meta_temp["train_time_sec"],
        })
        rows.append(r)
        logger.info("CICIDS2017 Temporal [%s]: acc=%.4f prec=%.4f rec=%.4f f1=%.4f macro_f1=%.4f",
                    tag, r["accuracy"], r["precision"], r["recall"], r["f1"], r["macro_f1"])

    return rows, histories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    with (root / args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    configure_quantization_engine()
    logger = get_logger("phase3_reproduction", root / "results/logs/phase3_reproduction.log")
    env_meta = get_environment_metadata()
    logger.info("Environment: %s", env_meta)

    all_rows: list[dict[str, Any]] = []
    all_hist: dict[str, Any] = {"environment": env_meta}

    rf_rows, rf_hist = run_rf_reproduction(cfg, root, logger)
    all_rows.extend(rf_rows)
    all_hist.update(rf_hist)

    unsw_rows, unsw_hist = run_unsw_reproduction(cfg, root, logger)
    all_rows.extend(unsw_rows)
    all_hist.update(unsw_hist)

    cic_rows, cic_hist = run_cicids_reproduction(cfg, root, logger)
    all_rows.extend(cic_rows)
    all_hist.update(cic_hist)

    # Flatten tabular summary CSV (excluding nested dict columns)
    flat_rows = []
    for r in all_rows:
        flat = {k: v for k, v in r.items() if not isinstance(v, dict)}
        flat_rows.append(flat)
    df_out = pd.DataFrame(flat_rows)
    out_csv = root / cfg["outputs"]["results_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    save_json(all_hist, root / cfg["outputs"]["histories_json"])
    save_json(all_rows, root / "results/logs/reproduction_full_metrics.json")

    append_execution_log(
        root / "logs/research_execution.log",
        "PHASE3",
        f"Baseline reproduction completed: {len(all_rows)} runs saved to {cfg['outputs']['results_csv']}",
    )
    logger.info("Saved %d reproduction runs to %s", len(all_rows), out_csv)


if __name__ == "__main__":
    main()
