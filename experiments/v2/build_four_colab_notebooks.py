"""Build and genuinely execute 4 dedicated Colab & VS Code notebooks mirroring external/DL-IID/:

  1. notebooks/01_UNSW_NB15__A_DL_IID.ipynb
  2. notebooks/02_CICIDS2017__A_DL_IID.ipynb
  3. notebooks/03_Comparison_Models__A_DL_IID.ipynb
  4. notebooks/04_A_DL_IID_with_XAI_and_Ablations.ipynb

Every notebook:
  - Auto-detects Google Colab (clones https://github.com/aravindjey/A-DL-IID.git & installs requirements)
  - Runs cleanly locally in VS Code / Jupyter against data/raw/ and results/v2_corrected/
  - Never modifies any frozen results/v2_corrected/ artifacts
  - Is executed end-to-end right now so authentic stdout & inline PNG plots are saved inside every cell.
"""

from __future__ import annotations

import base64
import contextlib
import io
import time
import traceback
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)

SETUP_CELL = """import os, sys, time, json, platform, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    repo_dir = Path("/content/A-DL-IID")
    if not repo_dir.exists():
        subprocess.run(["git", "clone", "https://github.com/aravindjey/A-DL-IID.git", str(repo_dir)], check=True)
    os.chdir(repo_dir)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
    ROOT = repo_dir
else:
    cwd = Path.cwd()
    ROOT = cwd.parent if cwd.name == "notebooks" else cwd
    os.chdir(ROOT)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib import image as mpimg
from src.utils.reproducibility import configure_quantization_engine, set_global_seed

configure_quantization_engine()
set_global_seed(42)
print(f"Environment Ready | Colab={IN_COLAB} | Python={platform.python_version()} | PyTorch={torch.__version__} | Root={ROOT}")
"""


def _nb1_unsw() -> list[tuple[str, str]]:
    return [
        ("md", """# 01 — UNSW-NB15: Training, Quantization & Drift Adaptation (`A-DL-IID`)

**Mirrors:** `external/DL-IID/UNSW_NB15__DL_IID.ipynb` — upgraded with our **v2 zero-leakage 5-way disjoint splits**, **label-free hybrid drift monitoring (`KS + PSI + MMD + Entropy`)**, **class-balanced experience replay**, **INT8 atomic hot-swap**, and **model-agnostic `Adaptive XGBoost`**.

**What this notebook runs live:**
1. 5-way disjoint split verification (`train / val / ref_cal / replay_init / stream_pool`, `0` overlaps)
2. Base `DNN-BiLSTM` training + dynamic INT8 quantization (`~133 KB`)
3. Live prequential streaming on **UNSW Official Capture Shift** (`w=0..5` train capture → `w=6..17` official test capture)
4. Live prequential streaming on **Fixed Gradual Covariate Shift** (`0` pre-drift adaptations)
5. Complete 10-seed UNSW-NB15 summary across all 7 UNSW scenarios (from frozen `results/v2_corrected/`)
"""),
        ("md", "## Step 1: Colab / Local Environment Setup"),
        ("code", SETUP_CELL),
        ("md", "## Step 2: Load Real UNSW-NB15 & Verify 5-Way Disjoint Splits (Zero Leakage)"),
        ("code", """from src.data.loaders import load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.data.validation import assert_no_leakage_columns
from src.data.disjoint_splits import make_disjoint_five_way_split, verify_stream_disjointness
from src.drift.drift_simulator import StreamWindow, build_controlled_stream

tr_p = ROOT / "data/raw/unsw_nb15/UNSW_NB15_training-set.csv"
te_p = ROOT / "data/raw/unsw_nb15/UNSW_NB15_testing-set.csv"
HAS_DATA = tr_p.exists() and te_p.exists()

if HAS_DATA:
    tr_df, te_df = load_unsw_nb15(tr_p, te_p)
    X_tr_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    X_te_df = strip_leaky_columns(te_df, extra_drop=["label", "attack_cat"])
    assert_no_leakage_columns(X_tr_df.columns)
    y_tr = tr_df["label"].to_numpy(dtype=np.int64)
    y_te = te_df["label"].to_numpy(dtype=np.int64)
    cats_tr = tr_df["attack_cat"].astype(str).to_numpy()

    sp = make_disjoint_five_way_split(y_tr, seed=42, dataset_tag="UNSW_NB15_NB01", sample_ids=np.arange(len(tr_df), dtype=np.int64))
    cert = sp.verify()
    print(f"UNSW-NB15 Loaded | Train CSV: {len(tr_df):,} | Official Test CSV: {len(te_df):,} | Clean Features: {X_tr_df.shape[1]}")
    print("5-Way Split Counts:", cert["counts"])
    print("Zero-Overlap Certified:", cert["all_zero_overlap"])

    prep = TabularIDSPreprocessor()
    X_tr = prep.fit_transform(X_tr_df.iloc[sp.train_idx])
    X_va = prep.transform(X_tr_df.iloc[sp.val_idx])
    X_ref = prep.transform(X_tr_df.iloc[sp.ref_cal_idx[:4000]])
    X_rep = prep.transform(X_tr_df.iloc[sp.replay_init_idx[:4000]])
    y_rep = y_tr[sp.replay_init_idx[:4000]]
    X_sp, y_sp, cats_sp = prep.transform(X_tr_df.iloc[sp.stream_pool_idx]), y_tr[sp.stream_pool_idx], cats_tr[sp.stream_pool_idx]
    X_te = prep.transform(X_te_df)
else:
    print("Raw UNSW-NB15 CSVs not present locally. Upload to data/raw/unsw_nb15/ to run live training (Step 6 still runs from results/v2_corrected/).")
"""),
        ("md", "## Step 3: Train `DNN-BiLSTM` & Quantize to INT8 (`~133 KB`)"),
        ("code", """from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb, quantize_dliid_dynamic
from src.models.trainer import train_torch_classifier

if HAS_DATA:
    t0 = time.perf_counter()
    base_nn = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    print(base_nn)
    base_nn, hist = train_torch_classifier(
        base_nn, X_tr, y_tr[sp.train_idx], X_va, y_tr[sp.val_idx],
        epochs=8, batch_size=256, lr=1e-3, early_stopping_patience=4, seed=42,
    )
    fp32_kb = measure_model_size_kb(base_nn)
    int8_nn = quantize_dliid_dynamic(base_nn, quantize_linear=False)
    int8_kb = measure_model_size_kb(int8_nn)
    print(f"\\nTrained in {time.perf_counter()-t0:.1f}s | FP32: {fp32_kb:.2f} KB -> INT8: {int8_kb:.2f} KB ({fp32_kb/int8_kb:.2f}x smaller)")
"""),
        ("md", "## Step 4: Live Prequential Evaluation — UNSW Official Capture Shift (`w=6` Onset)"),
        ("code", """from src.adaptation.updater import AdaptationConfig
from src.models.adaptive_model import AdaptiveDLIIDFramework

if HAS_DATA:
    rng = np.random.default_rng(42)
    p_sp, p_te = rng.permutation(len(X_sp)), rng.permutation(len(X_te))
    ids_te = np.arange(1_000_000, 1_000_000 + len(X_te), dtype=np.int64)
    wins_off = []
    for w in range(18):
        if w < 6:
            s = p_sp[w*1500:(w+1)*1500]
            wins_off.append(StreamWindow(w, X_sp[s], y_sp[s], cats_sp[s], "InDist", False, "stationary", sample_ids=sp.stream_pool_idx[s]))
        else:
            s = p_te[(w-6)*1500:(w-5)*1500]
            wins_off.append(StreamWindow(w, X_te[s], y_te[s], None, "OfficialTest", w==6, "natural_capture_shift", sample_ids=ids_te[s]))

    sc_off = verify_stream_disjointness(wins_off, {"train": sp.train_idx, "val": sp.val_idx, "ref_cal": sp.ref_cal_idx, "replay_init": sp.replay_init_idx})
    print(f"Official Shift Stream Verified Leak-Free: {sc_off['verified_leak_free']} ({sc_off['unique_stream_samples']:,} unique flows)")

    cfg = AdaptationConfig(label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6, adapt_batch_size=64, adapt_lr=5e-4, proximal_lambda=1e-3)
    fw_s = AdaptiveDLIIDFramework(base_nn, drift_mode="static", adapt_cfg=cfg, use_replay=False, seed=42)
    fw_s.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)
    fw_a = AdaptiveDLIIDFramework(base_nn, drift_mode="hybrid_label_free", adapt_cfg=cfg, replay_max_size=4000, use_replay=True, seed=42)
    fw_a.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)

    ls_off = [fw_s.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point) for w in wins_off]
    la_off = [fw_a.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point) for w in wins_off]

    print(f"\\n{'Win':>3} | {'Regime':12} | {'Static F1':>9} | {'A-DL-IID F1':>11} | {'Adapted'}")
    print("-" * 56)
    for ls, la in zip(ls_off, la_off):
        print(f"{ls['window_id']:>3} | {ls['regime']:12} | {ls['macro_f1']*100:>8.2f}% | {la['macro_f1']*100:>10.2f}% | {'YES (300 lbls)' if la['adapted'] else 'no'}")

    mf_s = np.mean([l["macro_f1"] for l in ls_off[6:]]) * 100
    mf_a = np.mean([l["macro_f1"] for l in la_off[6:]]) * 100
    print(f"\\nOfficial Shift Post-Drift Macro-F1: Static={mf_s:.2f}% -> A-DL-IID={mf_a:.2f}% ({mf_a-mf_s:+.2f} pp)")
"""),
        ("md", "## Step 5: Live Verification on Fixed Gradual Covariate Shift (`0` Pre-Drift Alarms) & Plot"),
        ("code", """if HAS_DATA:
    wins_grad, _ = build_controlled_stream(X_sp, y_sp, cats_sp, "gradual_covariate", 18, 1500, 42, pool_sample_ids=sp.stream_pool_idx, disjoint_windows=True)
    fw_sg = AdaptiveDLIIDFramework(base_nn, drift_mode="static", adapt_cfg=cfg, use_replay=False, seed=42)
    fw_sg.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)
    fw_ag = AdaptiveDLIIDFramework(base_nn, drift_mode="hybrid_label_free", adapt_cfg=cfg, replay_max_size=4000, use_replay=True, seed=42)
    fw_ag.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)

    ls_g = [fw_sg.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point) for w in wins_grad]
    la_g = [fw_ag.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point) for w in wins_grad]
    pre_ad = sum(1 for l in la_g[:6] if l["adapted"])
    tot_ad = sum(1 for l in la_g if l["adapted"])
    mf_sg = np.mean([l["macro_f1"] for l in ls_g[6:]]) * 100
    mf_ag = np.mean([l["macro_f1"] for l in la_g[6:]]) * 100
    print(f"Gradual Shift | Pre-drift adapts: {pre_ad} | Total adapts: {tot_ad} ({tot_ad*300} labels)")
    print(f"Gradual Shift Post-Drift Macro-F1: Static={mf_sg:.2f}% -> A-DL-IID={mf_ag:.2f}% ({mf_ag-mf_sg:+.2f} pp)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1), dpi=135)
    ws = list(range(18))
    ax1.plot(ws, [l["macro_f1"]*100 for l in ls_off], "--o", color="#4D4D4D", label=f"Static DL-IID ({mf_s:.1f}%)")
    ax1.plot(ws, [l["macro_f1"]*100 for l in la_off], "-o", lw=2.1, color="#0072B2", label=f"A-DL-IID ({mf_a:.1f}%)")
    ax1.axvline(6, color="#C0392B", linestyle=":", lw=1.5)
    ax1.set_title("(a) Live UNSW Official Capture Shift")
    ax1.set_xlabel("Window"); ax1.set_ylabel("Macro-F1 (%)"); ax1.grid(True, alpha=0.25); ax1.legend()

    ax2.plot(ws, [l["macro_f1"]*100 for l in ls_g], "--o", color="#4D4D4D", label=f"Static DL-IID ({mf_sg:.1f}%)")
    ax2.plot(ws, [l["macro_f1"]*100 for l in la_g], "-o", lw=2.1, color="#0072B2", label=f"A-DL-IID ({mf_ag:.1f}%)")
    ax2.axvspan(6, 12, color="#FDEBD0", alpha=0.5, label="Raised-Cosine Ramp")
    ax2.axvline(6, color="#C0392B", linestyle=":", lw=1.5)
    ax2.set_title(f"(b) Live UNSW Gradual Shift ({pre_ad} Pre-Drift Adapts)")
    ax2.set_xlabel("Window"); ax2.set_ylabel("Macro-F1 (%)"); ax2.grid(True, alpha=0.25); ax2.legend()
    plt.tight_layout()
    plt.show()
"""),
        ("md", "## Step 6: Frozen 10-Seed UNSW-NB15 Summary Across All 7 UNSW Scenarios (`results/v2_corrected/`)"),
        ("code", """df_sum = pd.read_csv(ROOT / "results/v2_corrected/corrected_results_summary.csv")
unsw_df = df_sum[df_sum["scenario"].str.startswith("UNSW_")]
piv = unsw_df.pivot(index="model", columns="scenario", values="post_macro_f1_mean") * 100
print("=== 10-SEED UNSW-NB15 POST-DRIFT MACRO-F1 (%) ===")
print(piv.round(2).to_string())
"""),
    ]


def _nb2_cicids() -> list[tuple[str, str]]:
    return [
        ("md", """# 02 — CICIDS2017: Chronological Multi-Day Drift (`A-DL-IID` vs. `Adaptive GBDTs`)

**Mirrors:** `external/DL-IID/CICIDS2017__DL_IID.ipynb` — upgraded to **strictly chronological multi-day streaming** (`Tuesday + first 70% Wednesday` training → `Wednesday tail → Thursday WebAttacks → Friday DDoS → Friday PortScan`) with `78` clean features, `0` temporal overlap, and fair neural-vs-GBDT comparison.

**What this notebook reveals live:**
- `A-DL-IID` (`150.7 KB`) beats static `DL-IID` by `+7.7 pp` and static `DL-IID + GA` by `+14.1 pp` on 10/10 seeds.
- `Adaptive XGBoost` and `Adaptive LightGBM` (using our **exact same** label-free monitor + replay) beat `A-DL-IID` by `+7.6` to `+8.7 pp` — and per-day diagnostics pinpoint the exact cause to **`Fri_PortScan` FNR**!
"""),
        ("md", "## Step 1: Colab / Local Environment Setup"),
        ("code", SETUP_CELL),
        ("md", "## Step 2: Load Chronological CICIDS2017 Daily Captures & 4-Way Disjoint Init Split"),
        ("code", """import yaml
from sklearn.model_selection import train_test_split
from experiments.v2.run_v2_comparative import load_cicids_raw_segments
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.data.validation import assert_no_leakage_columns
from src.data.disjoint_splits import verify_stream_disjointness
from src.drift.drift_simulator import StreamWindow

cfg_yaml = yaml.safe_load((ROOT / "configs/v2_experiments.yaml").read_text())
tue_p = ROOT / cfg_yaml["datasets"]["cicids2017"]["tuesday_path"]
HAS_CIC = tue_p.exists()

if HAS_CIC:
    cic = load_cicids_raw_segments(cfg_yaml, ROOT)
    lcol = cic["lcol"]
    init_df, init_ids = cic["init_df"], cic["init_ids"]
    X_ci_df = strip_leaky_columns(init_df, extra_drop=[lcol])
    assert_no_leakage_columns(X_ci_df.columns)
    y_ci = (init_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()

    pos = np.arange(len(y_ci))
    pc_tr, pc_aux = train_test_split(pos, test_size=0.30, random_state=42, stratify=y_ci)
    pc_va, pc_rr = train_test_split(pc_aux, test_size=0.5333, random_state=43, stratify=y_ci[pc_aux])
    pc_ref, pc_rep = train_test_split(pc_rr, test_size=0.50, random_state=44, stratify=y_ci[pc_rr])

    prep_c = TabularIDSPreprocessor()
    Xc_tr = prep_c.fit_transform(X_ci_df.iloc[pc_tr])
    Xc_va = prep_c.transform(X_ci_df.iloc[pc_va])
    Xc_ref = prep_c.transform(X_ci_df.iloc[pc_ref[:4000]])
    Xc_rep = prep_c.transform(X_ci_df.iloc[pc_rep[:4000]])
    yc_rep = y_ci[pc_rep[:4000]]

    wins_cic = []
    wid = 0
    for seg_name, seg_df, seg_ids, seg_nw, mark_first, dtype in cic["stream_segments"]:
        Xs = prep_c.transform(strip_leaky_columns(seg_df, extra_drop=[lcol]))
        ys = (seg_df[lcol].astype(str).str.upper() != "BENIGN").astype(np.int64).to_numpy()
        for ci, ch in enumerate(np.array_split(np.arange(len(ys)), seg_nw)):
            ch = ch[:2000]
            wins_cic.append(StreamWindow(wid, Xs[ch], ys[ch], None, seg_name, (mark_first and ci == 0), dtype, sample_ids=seg_ids[ch]))
            wid += 1

    forb_c = {"train": init_ids[pc_tr], "val": init_ids[pc_va], "ref_cal": init_ids[pc_ref], "replay_init": init_ids[pc_rep]}
    sc_c = verify_stream_disjointness(wins_cic, forb_c)
    print(f"CICIDS2017 Loaded | Clean Features: {Xc_tr.shape[1]} | Train: {len(Xc_tr):,} | Val: {len(Xc_va):,}")
    print(f"Chronological Stream Verified Leak-Free: {sc_c['verified_leak_free']} ({sc_c['unique_stream_samples']:,} unique flows across {sc_c['n_windows']} windows)")
else:
    print("Raw CICIDS2017 parquet files not present locally. Step 5 still loads frozen 10-seed v2 results.")
"""),
        ("md", "## Step 3: Train `DNN-BiLSTM` (INT8) & `XGBoost` on Tuesday + Early Wednesday"),
        ("code", """from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb, quantize_dliid_dynamic
from src.models.trainer import train_torch_classifier
from src.models.baselines import fit_static_sklearn_baselines

if HAS_CIC:
    t0 = time.perf_counter()
    m_c = DNNBiLSTM(Xc_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    m_c, _ = train_torch_classifier(m_c, Xc_tr, y_ci[pc_tr], Xc_va, y_ci[pc_va], epochs=8, batch_size=256, lr=1e-3, early_stopping_patience=4, seed=42)
    sk_c = fit_static_sklearn_baselines(Xc_tr, y_ci[pc_tr], seed=42)
    xgb_c, _, xgb_c_kb = sk_c["XGBoost"]
    int8_c_kb = measure_model_size_kb(quantize_dliid_dynamic(m_c, quantize_linear=False))
    print(f"Trained in {time.perf_counter()-t0:.1f}s | A-DL-IID INT8: {int8_c_kb:.1f} KB | Static XGBoost: {xgb_c_kb:.1f} KB")
"""),
        ("md", "## Step 4: Live Multi-Day Streaming & Per-Day Diagnosis (`Thu_WebAttacks`, `Fri_DDoS`, `Fri_PortScan`)"),
        ("code", """from src.adaptation.updater import AdaptationConfig
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.baselines import evaluate_adaptive_gbdt_stream
from src.evaluation.metrics import compute_classification_metrics

if HAS_CIC:
    cfg = AdaptationConfig(label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6, adapt_batch_size=64, adapt_lr=5e-4, proximal_lambda=1e-3)
    fw_cs = AdaptiveDLIIDFramework(m_c, drift_mode="static", adapt_cfg=cfg, use_replay=False, seed=42)
    fw_cs.initialize_reference(Xc_ref, X_replay_init=Xc_rep, y_replay_init=yc_rep)
    fw_ca = AdaptiveDLIIDFramework(m_c, drift_mode="hybrid_label_free", adapt_cfg=cfg, replay_max_size=4000, use_replay=True, seed=42)
    fw_ca.initialize_reference(Xc_ref, X_replay_init=Xc_rep, y_replay_init=yc_rep)

    logs_cs = [fw_cs.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point) for w in wins_cic]
    logs_ca = [fw_ca.process_window(w.window_id, w.X, w.y, w.regime_label, w.is_drift_point) for w in wins_cic]
    logs_ax, ax_kb = evaluate_adaptive_gbdt_stream(xgb_c, "xgboost", Xc_ref, Xc_rep, yc_rep, wins_cic, label_budget_per_trigger=300, replay_max_size=4000, replay_ratio=1.5, seed=42)

    print("=== LIVE PER-DAY MACRO-F1 & FNR BREAKDOWN (CICIDS2017) ===")
    for name, lgs in [("Static DL-IID (INT8)", logs_cs), ("A-DL-IID (Ours, INT8)", logs_ca), ("Adaptive XGBoost (Ours)", logs_ax)]:
        d = pd.DataFrame(lgs)
        g = d.groupby("regime", sort=False)[["macro_f1", "fnr", "adapted"]].mean()
        post = d[d["window_id"] >= 3]["macro_f1"].mean() * 100
        print(f"\\n{name} | Overall Post-Drift Macro-F1 (w=3..14): {post:.2f}%")
        print((g * pd.Series({"macro_f1": 100, "fnr": 100, "adapted": 1})).round(2).to_string())

    fig, ax = plt.subplots(figsize=(10.0, 4.2), dpi=135)
    ws = [w.window_id for w in wins_cic]
    ax.plot(ws, [l["macro_f1"]*100 for l in logs_cs], "--o", color="#4D4D4D", label="Static DL-IID (INT8)")
    ax.plot(ws, [l["macro_f1"]*100 for l in logs_ca], "-o", lw=2.2, color="#0072B2", label="A-DL-IID (Ours, INT8)")
    ax.plot(ws, [l["macro_f1"]*100 for l in logs_ax], "-s", lw=2.2, color="#D55E00", label="Adaptive XGBoost (Ours)")
    for xb, lbl in [(3, "Thu WebAtk"), (7, "Fri DDoS"), (11, "Fri PortScan")]:
        ax.axvline(xb, color="#C0392B", linestyle=":", lw=1.5)
        ax.text(xb + 0.12, 98, lbl, color="#C0392B", fontweight="bold", fontsize=8.3, va="top")
    ax.set_xlabel("Chronological Window Index (2,000 flows / window)")
    ax.set_ylabel("Window Macro-F1 (%)")
    ax.set_title("Live CICIDS2017 Chronological Multi-Day Stream: Neural vs. Adaptive GBDT Recovery")
    ax.set_ylim(10, 103); ax.grid(True, alpha=0.25); ax.legend(loc="lower left")
    plt.tight_layout()
    plt.show()
"""),
        ("md", "## Step 5: Complete 10-Seed Frozen v2 CICIDS2017 Results Across All 12 Models"),
        ("code", """df_sum = pd.read_csv(ROOT / "results/v2_corrected/corrected_results_summary.csv")
cic_sum = df_sum[df_sum["scenario"] == "CICIDS2017_natural_multiday"].sort_values("post_macro_f1_mean", ascending=False)
cols = ["model", "post_macro_f1_mean", "post_macro_f1_std", "post_fpr_mean", "post_fnr_mean", "n_adaptations_mean", "total_labels_mean", "model_size_kb"]
out = cic_sum[cols].copy()
for c in ["post_macro_f1_mean", "post_macro_f1_std", "post_fpr_mean", "post_fnr_mean"]:
    out[c] = (out[c] * 100).round(2)
print("=== 10-SEED CICIDS2017 MULTI-DAY RESULTS (ALL 12 MODELS) ===")
print(out.to_string(index=False))
"""),
    ]


def _nb3_comparison() -> list[tuple[str, str]]:
    return [
        ("md", """# 03 — Model Comparison, Statistical Tests, Pareto Frontier & Latency (`A-DL-IID`)

**Mirrors:** `external/DL-IID/Comparison_Model.ipynb` — upgraded to **12 models** (`A-DL-IID`, `Adaptive XGBoost`, `Adaptive LightGBM`, `Oracle ADWIN`, `Periodic K=4`, full-train `Streaming River HAT`, and 6 static baselines) across **10 seeds × 8 scenarios = 960 runs**, **88 paired statistical tests**, **Size–Labels–Accuracy Pareto frontier**, and **isolated 9-component latency profiling**.
"""),
        ("md", "## Step 1: Colab / Local Environment Setup"),
        ("code", SETUP_CELL),
        ("md", "## Step 2: Complete 12-Model × 8-Scenario Comparative Macro-F1 Matrix (`960 / 960` Runs `ok`)"),
        ("code", """df_sum = pd.read_csv(ROOT / "results/v2_corrected/corrected_results_summary.csv")
df_man = pd.read_csv(ROOT / "research/publication/final_experiment_manifest.csv")
print(f"Manifest Verified: {len(df_man)} runs | Status: {df_man['status'].value_counts().to_dict()}")

t2 = pd.read_csv(ROOT / "research/publication/final_tables/table02_comparative_macro_f1.csv")
print("\\n=== TABLE II: POST-DRIFT MACRO-F1 (%) ACROSS 12 MODELS x 8 SCENARIOS (10 SEEDS) ===")
print(t2.to_string(index=False))

fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=130)
ax.imshow(mpimg.imread(ROOT / "research/publication/final_figures/fig02_comparative_macro_f1_ci.png"))
ax.axis("off")
plt.tight_layout(pad=0)
plt.show()
"""),
        ("md", "## Step 3: Three-Way Trade-Off — Model Size vs. Label Budget vs. Macro-F1 Pareto Frontier"),
        ("code", """t3 = pd.read_csv(ROOT / "research/publication/final_tables/table03_tradeoffs_size_labels_latency.csv")
print("=== TABLE III: SIZE, ANNOTATION BUDGET, STATIONARY STABILITY & PERFORMANCE ===")
print(t3.to_string(index=False))

fig, ax = plt.subplots(figsize=(11.2, 4.6), dpi=130)
ax.imshow(mpimg.imread(ROOT / "research/publication/final_figures/fig03_pareto_size_labels_f1.png"))
ax.axis("off")
plt.tight_layout(pad=0)
plt.show()
"""),
        ("md", "## Step 4: Full 10-Seed Statistical Rigor (`88` Paired Tests — Holm-11, Global Holm-88, BH-FDR, Exact Wilcoxon)"),
        ("code", """st = pd.read_csv(ROOT / "results/v2_corrected/statistical_tests_v2.csv")
print(f"Total Paired Tests: {len(st)}")
print(f"  Global Holm-88 Sig (p<0.05) : {int(st['sig_holm_global_p05'].sum())} (Wins: {int(((st['sig_holm_global_p05'])&(st['mean_diff']>0)).sum())}, Losses to Adaptive/Static Trees: {int(((st['sig_holm_global_p05'])&(st['mean_diff']<0)).sum())})")
print(f"  Within-Scen Holm-11 (Wilc.) : {int(st['sig_wilcoxon_holm_within_p05'].sum())} (Wins: {int(((st['sig_wilcoxon_holm_within_p05'])&(st['mean_diff']>0)).sum())}, Losses: {int(((st['sig_wilcoxon_holm_within_p05'])&(st['mean_diff']<0)).sum())})")
print(f"  Non-Normal Diffs (SW p<0.05): {int((st['shapiro_p']<0.05).sum())} / {len(st)}\\n")

t4 = pd.read_csv(ROOT / "research/publication/final_tables/table04_statistical_tests_summary.csv")
print(t4.head(24).to_string(index=False))
"""),
        ("md", "## Step 5: Isolated Nine-Component Latency Profile (`Apple M1 Pro ARM64, PyTorch 2.5.1 qnnpack`)"),
        ("code", """t8 = pd.read_csv(ROOT / "research/publication/final_tables/table08_latency_breakdown.csv")
print("=== TABLE VIII: ISOLATED NINE-COMPONENT LATENCY BREAKDOWN ===")
print(t8.to_string(index=False))

fig, ax = plt.subplots(figsize=(11.2, 4.2), dpi=130)
ax.imshow(mpimg.imread(ROOT / "research/publication/final_figures/fig09_latency_breakdown.png"))
ax.axis("off")
plt.tight_layout(pad=0)
plt.show()
"""),
    ]


def _nb4_xai_ablations() -> list[tuple[str, str]]:
    return [
        ("md", """# 04 — Unconfounded Ablations & Controlled LIME / KernelSHAP XAI Audit (`A-DL-IID`)

**Mirrors:** `external/DL-IID/DL_IID_with_XAI.ipynb` — upgraded from a single static LIME screenshot to:
1. **Ablation 1 (5 seeds × 5 scenarios = 200 runs):** Multi-seed Drift Detector Complementarity (`Hybrid_LF` vs. `KS`, `PSI`, `MMD`, `Entropy`, `Oracle ADWIN`, `Periodic`)
2. **Ablation 2 (5 seeds × 3 scenarios = 120 runs):** Unconfounded isolation of Experience Replay vs. Proximal $L_2$ ($\lambda=10^{-3}$) vs. Random Query vs. Zero-Label Pseudo-Labeling vs. Budget (`B=100/300/600`) + **Negative Static GA Pruning Audit**
3. **Ablation 3 (3 seeds × 100 identical unseen post-drift flows):** Controlled **LIME & KernelSHAP** post-adaptation rank stability, cross-explainer disagreement, and **Top-5 deletion faithfulness** — PLUS a live 20-flow LIME demonstration!
"""),
        ("md", "## Step 1: Colab / Local Environment Setup"),
        ("code", SETUP_CELL),
        ("md", "## Step 2: Ablation 1 — Drift Detector Complementarity & Blind-Spot Heatmap (`200` Runs)"),
        ("code", """t5 = pd.read_csv(ROOT / "research/publication/final_tables/table05_ablation1_detectors.csv")
print("=== TABLE V: ABLATION 1 — DRIFT DETECTOR COMPLEMENTARITY (5 SEEDS) ===")
print(t5.to_string(index=False))

fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=130)
ax.imshow(mpimg.imread(ROOT / "research/publication/final_figures/fig06_detector_complementarity_heatmap.png"))
ax.axis("off")
plt.tight_layout(pad=0)
plt.show()
"""),
        ("md", "## Step 3: Ablation 2 — Unconfounded Replay vs. Proximal vs. Query vs. Pseudo-Labeling & Negative GA Finding"),
        ("code", """t6 = pd.read_csv(ROOT / "research/publication/final_tables/table06_ablation2_components.csv")
print("=== TABLE VI: ABLATION 2 — UNCONFOUNDED COMPONENT ISOLATION (5 SEEDS) ===")
print(t6.to_string(index=False))

fig, ax = plt.subplots(figsize=(11.5, 4.5), dpi=130)
ax.imshow(mpimg.imread(ROOT / "research/publication/final_figures/fig07_ablation_components_and_ga.png"))
ax.axis("off")
plt.tight_layout(pad=0)
plt.show()
"""),
        ("md", "## Step 4: Ablation 3 — Controlled 100-Flow × 3-Seed LIME & KernelSHAP Audit (`results/v2_corrected/xai_audit_v2.json`)"),
        ("code", """t7 = pd.read_csv(ROOT / "research/publication/final_tables/table07_ablation3_xai.csv")
print("=== TABLE VII: CONTROLLED 100-FLOW XAI STABILITY, CROSS-AGREEMENT & FAITHFULNESS ===")
print(t7.to_string(index=False))

xai_raw = json.loads((ROOT / "results/v2_corrected/xai_audit_v2.json").read_text())["xai_audit_v2"]
r0 = xai_raw[0]
print(f"\\nTop-5 Features (Seed 42, {r0['scenario']}):")
print("  LIME Static  :", r0["top5_lime_static"])
print("  LIME Adapted :", r0["top5_lime_adapted"])
print("  SHAP Static  :", r0["top5_shap_static"])
print("  SHAP Adapted :", r0["top5_shap_adapted"])

fig, ax = plt.subplots(figsize=(11.2, 4.3), dpi=130)
ax.imshow(mpimg.imread(ROOT / "research/publication/final_figures/fig08_xai_stability_and_faithfulness.png"))
ax.axis("off")
plt.tight_layout(pad=0)
plt.show()
"""),
        ("md", "## Step 5: Live Controlled LIME Attribution Check on Real UNSW-NB15 Post-Drift Flows (`20` Balanced Flows)"),
        ("code", """import copy
from scipy.stats import spearmanr
from src.data.loaders import load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.data.disjoint_splits import make_disjoint_five_way_split
from src.drift.drift_simulator import StreamWindow
from src.models.original_dliid import DNNBiLSTM
from src.models.trainer import train_torch_classifier
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.adaptation.updater import AdaptationConfig
from src.explainability.lime_shap_audit import compute_lime_global_importance

tr_p = ROOT / "data/raw/unsw_nb15/UNSW_NB15_training-set.csv"
te_p = ROOT / "data/raw/unsw_nb15/UNSW_NB15_testing-set.csv"
if tr_p.exists() and te_p.exists():
    tr_df, te_df = load_unsw_nb15(tr_p, te_p)
    X_tr_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    X_te_df = strip_leaky_columns(te_df, extra_drop=["label", "attack_cat"])
    y_tr, y_te = tr_df["label"].to_numpy(np.int64), te_df["label"].to_numpy(np.int64)
    sp = make_disjoint_five_way_split(y_tr, seed=42, dataset_tag="UNSW_XAI_Live", sample_ids=np.arange(len(tr_df), dtype=np.int64))
    prep = TabularIDSPreprocessor()
    X_tr = prep.fit_transform(X_tr_df.iloc[sp.train_idx])
    X_va = prep.transform(X_tr_df.iloc[sp.val_idx])
    X_ref = prep.transform(X_tr_df.iloc[sp.ref_cal_idx[:1000]])
    X_rep = prep.transform(X_tr_df.iloc[sp.replay_init_idx[:4000]])
    y_rep = y_tr[sp.replay_init_idx[:4000]]
    X_sp, y_sp = prep.transform(X_tr_df.iloc[sp.stream_pool_idx]), y_tr[sp.stream_pool_idx]
    X_te = prep.transform(X_te_df)

    m = DNNBiLSTM(X_tr.shape[1], 64, 1, 2, original_double_softmax=False)
    m, _ = train_torch_classifier(m, X_tr, y_tr[sp.train_idx], X_va, y_tr[sp.val_idx], epochs=6, batch_size=256, lr=1e-3, seed=42)
    fw = AdaptiveDLIIDFramework(m, drift_mode="hybrid_label_free", adapt_cfg=AdaptationConfig(label_budget_per_trigger=300), replay_max_size=4000, use_replay=True, seed=42)
    fw.initialize_reference(X_ref, X_replay_init=X_rep, y_replay_init=y_rep)
    stat_snap = copy.deepcopy(fw.int8_model_)

    # Trigger adaptation at official shift window w=6
    rng = np.random.default_rng(42)
    p_sp, p_te = rng.permutation(len(X_sp)), rng.permutation(len(X_te))
    for w in range(8):
        if w < 6:
            s = p_sp[w*1500:(w+1)*1500]
            fw.process_window(w, X_sp[s], y_sp[s], "InDist", False)
        else:
            s = p_te[(w-6)*1500:(w-5)*1500]
            fw.process_window(w, X_te[s], y_te[s], "OfficialShift", w==6)
    adap_snap = copy.deepcopy(fw.int8_model_)

    # Evaluate LIME on 20 IDENTICAL unseen post-drift flows (10 benign, 10 attack) & IDENTICAL background
    s_eval = p_te[2*1500:3*1500]
    Xe, ye = X_te[s_eval], y_te[s_eval]
    X_20 = np.vstack([Xe[ye == 0][:10], Xe[ye == 1][:10]])

    def _pfn(mod):
        def _f(arr):
            mod.eval()
            with torch.no_grad():
                return torch.softmax(mod(torch.as_tensor(arr, dtype=torch.float32)), dim=1).numpy()
        return _f

    imp_s, ts = compute_lime_global_importance(_pfn(stat_snap), X_ref, X_20, prep.feature_names, num_samples=400, seed=42)
    imp_a, ta = compute_lime_global_importance(_pfn(adap_snap), X_ref, X_20, prep.feature_names, num_samples=400, seed=42)
    rho, _ = spearmanr(imp_s, imp_a)
    top5_s = [prep.feature_names[i] for i in np.argsort(-imp_s)[:5]]
    top5_a = [prep.feature_names[i] for i in np.argsort(-imp_a)[:5]]
    print(f"Live 20-Flow LIME Check (runtime {ta:.2f}s) | Static vs. Adapted Spearman rho = {rho:.3f}")
    print(f"  Top-5 Static  : {top5_s}")
    print(f"  Top-5 Adapted : {top5_a}")
else:
    print("Raw UNSW-NB15 CSVs not present locally; Step 4 above already displays the full 3-seed x 100-flow v2 XAI results.")
"""),
    ]


def execute_and_save(name: str, cells: list[tuple[str, str]]) -> None:
    t0 = time.perf_counter()
    out_path = NB_DIR / name
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11.13"}

    ns: dict[str, Any] = {}
    exec_count = 0
    for kind, src in cells:
        if kind == "md":
            nb.cells.append(new_markdown_cell(src))
            continue
        exec_count += 1
        cell = new_code_cell(src, execution_count=exec_count)
        outputs: list[Any] = []
        captured_pngs: list[str] = []

        def _capture_show(*_a: Any, **_k: Any) -> None:
            for fnum in plt.get_fignums():
                fig = plt.figure(fnum)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                captured_pngs.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            plt.close("all")

        orig_show = plt.show
        plt.show = _capture_show  # type: ignore[assignment]
        stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
        try:
            print(f"  [{name}] Running cell {exec_count}...", flush=True)
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(compile(src, f"<{name}:cell_{exec_count}>", "exec"), ns)
        except Exception:
            tb = traceback.format_exc()
            plt.show = orig_show  # type: ignore[assignment]
            raise RuntimeError(f"{name} cell {exec_count} failed:\nSTDOUT:\n{stdout_buf.getvalue()}\nTB:\n{tb}")
        finally:
            plt.show = orig_show  # type: ignore[assignment]

        if stdout_buf.getvalue():
            outputs.append(new_output("stream", name="stdout", text=stdout_buf.getvalue()))
        for b64 in captured_pngs:
            outputs.append(new_output("display_data", data={"image/png": b64, "text/plain": ["<Figure>"]}, metadata={}))
        cell.outputs = outputs
        nb.cells.append(cell)

    nbformat.write(nb, out_path)
    print(f"DONE {name} ({out_path.stat().st_size/1024:.1f} KB, {exec_count} executed cells, {time.perf_counter()-t0:.1f}s)\n", flush=True)


def main() -> None:
    for fname, builder in [
        ("01_UNSW_NB15__A_DL_IID.ipynb", _nb1_unsw),
        ("02_CICIDS2017__A_DL_IID.ipynb", _nb2_cicids),
        ("03_Comparison_Models__A_DL_IID.ipynb", _nb3_comparison),
        ("04_A_DL_IID_with_XAI_and_Ablations.ipynb", _nb4_xai_ablations),
    ]:
        execute_and_save(fname, builder())
    print("ALL 4 DEDICATED COLAB/VS CODE NOTEBOOKS BUILT & EXECUTED CLEANLY!")


if __name__ == "__main__":
    main()
