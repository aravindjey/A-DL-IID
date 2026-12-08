"""Phase 9 Publication-Quality Figure Generator (15 Required Figures).

Generates all 15 required figures strictly from real logged experiment artifacts
(ZERO fabricated data) at 300 DPI in `results/figures/`:
  01. fig01_original_architecture.png
  02. fig02_proposed_architecture.png
  03. fig03_dataset_distribution.png
  04. fig04_class_distribution.png
  05. fig05_training_validation_curves.png
  06. fig06_accuracy_comparison.png
  07. fig07_f1_comparison.png
  08. fig08_confusion_matrices.png
  09. fig09_drift_detection_timeline.png
  10. fig10_performance_degradation_under_drift.png
  11. fig11_adaptation_recovery_curves.png
  12. fig12_feature_importance_xai_drift.png
  13. fig13_model_size_comparison.png
  14. fig14_inference_latency_comparison.png
  15. fig15_ablation_study_results.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.loaders import load_cicids2017_day, load_unsw_nb15

# Publication styling (IEEE-ready clean typography & colorblind-safe palette)
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
})

PALETTE = {
    "primary": "#1f4e79",
    "accent": "#c0392b",
    "teal": "#16a085",
    "amber": "#d68910",
    "purple": "#7d3c98",
    "slate": "#5d6d7e",
    "light_bg": "#f4f6f7",
}


def _draw_box(ax: Any, x: float, y: float, w: float, h: float, text: str, facecolor: str, edgecolor: str = "#2c3e50", fontsize: float = 8.4, textcolor: str = "#111111") -> None:
    box = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.35,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=textcolor, fontweight="bold")


def _draw_arrow(ax: Any, x1: float, y1: float, x2: float, y2: float, label: str = "", color: str = "#2c3e50") -> None:
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.5, color=color),
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.025, label, ha="center", va="bottom", fontsize=7.8, color=color, style="italic")


def fig01_original_architecture(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Figure 1: Original Static DL-IID Architecture (Khan et al., IEEE Access 2025)", pad=10)

    boxes = [
        (0.02, 0.34, 0.14, 0.34, "Offline Traffic\nInput x\n(d features)", "#d6eaf8"),
        (0.20, 0.34, 0.14, 0.34, "Static GA\nFeature Mask\n(Frozen Offline)", "#fdebd0"),
        (0.38, 0.34, 0.15, 0.34, "DNN Layers\nFC(d->128) ReLU\nFC(128->64) ReLU", "#d5f5e3"),
        (0.57, 0.34, 0.16, 0.34, "Unsqueeze(1)\n+ BiLSTM(64x2)\n(INT8 Dynamic)", "#e8daef"),
        (0.77, 0.34, 0.20, 0.34, "FC(128->C)\nStatic Decision\n+ Post-Hoc LIME\n(~108-132 KB)", "#fadbd8"),
    ]
    for b in boxes:
        _draw_box(ax, *b)
    _draw_arrow(ax, 0.16, 0.51, 0.20, 0.51)
    _draw_arrow(ax, 0.34, 0.51, 0.38, 0.51)
    _draw_arrow(ax, 0.53, 0.51, 0.57, 0.51)
    _draw_arrow(ax, 0.73, 0.51, 0.77, 0.51)

    ax.text(0.50, 0.12, "Frozen Post-Deployment: No Drift Monitor, No Online Replay, Static Feature Mask, Static Single-Sample LIME",
            ha="center", va="center", fontsize=9.2, color="#922b21",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdedec", edgecolor="#c0392b", lw=1.0))
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_original_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig02_proposed_architecture(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Figure 2: Proposed Adaptive Lightweight Framework (A-DL-IID)", pad=10)

    # Top: Edge Inference Fast Path
    ax.add_patch(mpatches.FancyBboxPatch((0.02, 0.63), 0.96, 0.30, boxstyle="round,pad=0.01", facecolor="#eef5fb", edgecolor="#1f4e79", lw=1.2, ls="--"))
    ax.text(0.035, 0.90, "Edge Inference Fast Path (Deployed INT8 Model: ~115-135 KB, Sub-ms CPU Inference)", fontsize=9, color="#1f4e79", fontweight="bold")
    _draw_box(ax, 0.04, 0.68, 0.18, 0.17, "Live IoT Traffic\nWindow W_t\n(Leak-Free Scaled)", "#d6eaf8")
    _draw_box(ax, 0.28, 0.68, 0.25, 0.17, "Deployed INT8 DL-IID\nDNN(128->64) + BiLSTM(64x2)\nDynamic Quantized Weights", "#aed6f1")
    _draw_box(ax, 0.59, 0.68, 0.17, 0.17, "Intrusion Alerts\ny_hat_t, p_t(y|x)\n& Embeddings z_t", "#d5f5e3")
    _draw_box(ax, 0.80, 0.68, 0.16, 0.17, "XAI Audit Module\nLIME & SHAP\nAttribution Drift", "#fcf3cf")
    _draw_arrow(ax, 0.22, 0.765, 0.28, 0.765)
    _draw_arrow(ax, 0.53, 0.765, 0.59, 0.765)
    _draw_arrow(ax, 0.76, 0.765, 0.80, 0.765)

    # Middle: Label-Free Drift Monitor
    ax.add_patch(mpatches.FancyBboxPatch((0.02, 0.34), 0.96, 0.23, boxstyle="round,pad=0.01", facecolor="#fef9e7", edgecolor="#b7950b", lw=1.2, ls="--"))
    ax.text(0.035, 0.54, "Label-Free Multi-Signal Drift Monitor (Zero Ground-Truth Labels Required During Detection)", fontsize=9, color="#7d6608", fontweight="bold")
    _draw_box(ax, 0.05, 0.38, 0.22, 0.13, "Feature-Space Shift\nTop-k KS & Top-k PSI\nvs Reference W_ref", "#fdebd0")
    _draw_box(ax, 0.31, 0.38, 0.22, 0.13, "Representation Shift\n128-d BiLSTM RBF-MMD^2\nvs Reference Z_ref", "#fdebd0")
    _draw_box(ax, 0.57, 0.38, 0.19, 0.13, "Uncertainty Shift\nNormalized Entropy z_H\nvs Baseline mu_H", "#fdebd0")
    _draw_box(ax, 0.80, 0.38, 0.16, 0.13, "Composite Gate\nS(W_t) >= 1.0\n+ Cooldown", "#f5b7b1")
    _draw_arrow(ax, 0.13, 0.68, 0.13, 0.51, "X_t")
    _draw_arrow(ax, 0.65, 0.68, 0.42, 0.51, "z_t")
    _draw_arrow(ax, 0.68, 0.68, 0.665, 0.51, "p_t")
    _draw_arrow(ax, 0.27, 0.445, 0.31, 0.445)
    _draw_arrow(ax, 0.53, 0.445, 0.57, 0.445)
    _draw_arrow(ax, 0.76, 0.445, 0.80, 0.445)

    # Bottom: Selective Replay & Atomic Re-Quantization
    ax.add_patch(mpatches.FancyBboxPatch((0.02, 0.04), 0.96, 0.24, boxstyle="round,pad=0.01", facecolor="#eafaf1", edgecolor="#1e8449", lw=1.2, ls="--"))
    ax.text(0.035, 0.25, "Selective Replay Adaptation Engine (Activated Strictly Upon Drift Alarm)", fontsize=9, color="#196f3d", fontweight="bold")
    _draw_box(ax, 0.74, 0.08, 0.22, 0.14, "Uncertainty-Stratified\nBudgeted Query (<= B_L)\n60% High-H + 40% Rand", "#d4efdf")
    _draw_box(ax, 0.48, 0.08, 0.22, 0.14, "Class-Balanced Reservoir\nReplay Buffer M (<= 4000)\nProtects Minority Attacks", "#d4efdf")
    _draw_box(ax, 0.23, 0.08, 0.21, 0.14, "FP32 Shadow Fine-Tune\nClass-Weighted CE +\nProximal L2 Anchor", "#a9dfbf")
    _draw_box(ax, 0.04, 0.08, 0.16, 0.14, "Atomic INT8\nRe-Quantization\n(< 10 ms Swap)", "#7dcea0")

    _draw_arrow(ax, 0.88, 0.38, 0.88, 0.22, "Alarm!", color="#c0392b")
    _draw_arrow(ax, 0.74, 0.15, 0.70, 0.15)
    _draw_arrow(ax, 0.48, 0.15, 0.44, 0.15)
    _draw_arrow(ax, 0.23, 0.15, 0.20, 0.15)
    # Route atomic swap cleanly via orthogonal path outside all boxes
    ax.plot([0.04, 0.008, 0.008, 0.405], [0.15, 0.15, 0.96, 0.96], color="#196f3d", lw=1.8, clip_on=False)
    ax.annotate("", xy=(0.405, 0.855), xytext=(0.405, 0.96),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=1.8, color="#196f3d"))
    ax.text(0.008, 0.56, "Atomic\nINT8\nSwap", fontsize=7.6, color="#196f3d", fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#eafaf1", edgecolor="#196f3d", lw=0.85))

    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_proposed_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig03_and_fig04_dataset_distributions(root: Path, fig_dir: Path) -> None:
    tr_df, te_df = load_unsw_nb15(
        root / "data/raw/unsw_nb15/UNSW_NB15_training-set.csv",
        root / "data/raw/unsw_nb15/UNSW_NB15_testing-set.csv",
    )
    # Fig 3: Dataset feature distribution shift (UNSW official train vs test on 4 key network features)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    key_feats = [("sttl", "Source TTL (sttl)"), ("smean", "Mean Source Packet Size (smean)"),
                 ("ct_srv_dst", "Connections to Same Service/Dst (ct_srv_dst)"), ("rate", "Flow Packet Rate (log10(1+rate))")]
    for ax, (col, title) in zip(axes.ravel(), key_feats):
        v_tr = tr_df[col].to_numpy(dtype=np.float64)
        v_te = te_df[col].to_numpy(dtype=np.float64)
        if col == "rate":
            v_tr = np.log10(1.0 + np.clip(v_tr, 0, None))
            v_te = np.log10(1.0 + np.clip(v_te, 0, None))
        else:
            cap = np.percentile(np.concatenate([v_tr, v_te]), 99)
            v_tr, v_te = np.clip(v_tr, None, cap), np.clip(v_te, None, cap)
        ax.hist(v_tr, bins=35, density=True, alpha=0.55, label="Official Train (N=175,341)", color=PALETTE["primary"])
        ax.hist(v_te, bins=35, density=True, alpha=0.55, label="Official Test (N=82,332)", color=PALETTE["accent"])
        ax.set_title(title)
        ax.set_ylabel("Density")
        ax.legend()
    fig.suptitle("Figure 3: Natural Feature Distribution Shift Between UNSW-NB15 Official Train and Test Partitions", y=1.01, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_dataset_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Class Distribution (UNSW-NB15 10 classes + CICIDS2017 multi-day attack prevalence)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    tr_cnt = tr_df["attack_cat"].value_counts()
    te_cnt = te_df["attack_cat"].value_counts().reindex(tr_cnt.index, fill_value=0)
    x = np.arange(len(tr_cnt))
    w = 0.38
    ax1.bar(x - w / 2, tr_cnt.values, width=w, label="Train (175,341)", color=PALETTE["primary"])
    ax1.bar(x + w / 2, te_cnt.values, width=w, label="Test (82,332)", color=PALETTE["teal"])
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tr_cnt.index, rotation=38, ha="right")
    ax1.set_ylabel("Sample Count (log scale)")
    ax1.set_title("(a) UNSW-NB15 Multi-Class Imbalance (10 Classes)")
    ax1.legend()

    day_files = [
        ("Tue\nBruteForce", "Tuesday-WorkingHours.pcap_ISCX.csv.parquet"),
        ("Wed\nDoS/Heartbleed", "Wednesday-workingHours.pcap_ISCX.csv.parquet"),
        ("Thu\nWebAttacks", "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv.parquet"),
        ("Fri\nDDoS", "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet"),
        ("Fri\nPortScan", "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet"),
    ]
    ben_pcts, atk_pcts, labels = [], [], []
    for lbl, fname in day_files:
        df_d = load_cicids2017_day(root / "data/raw/cicids2017" / fname)
        lcol = [c for c in df_d.columns if c.lower() == "label"][0]
        is_atk = (df_d[lcol].astype(str).str.upper() != "BENIGN").mean() * 100.0
        atk_pcts.append(is_atk)
        ben_pcts.append(100.0 - is_atk)
        labels.append(lbl)
    xd = np.arange(len(labels))
    ax2.bar(xd, ben_pcts, label="Benign (%)", color=PALETTE["teal"])
    ax2.bar(xd, atk_pcts, bottom=ben_pcts, label="Attack (%)", color=PALETTE["accent"])
    ax2.set_xticks(xd)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Traffic Composition (%)")
    ax2.set_title("(b) CICIDS2017 Natural Multi-Day Prior & Attack Shift")
    ax2.legend(loc="upper right")
    fig.suptitle("Figure 4: Class Imbalance and Natural Attack Distribution Across Benchmark Datasets", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_class_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig05_training_curves(root: Path, fig_dir: Path) -> None:
    hist = json.loads((root / "results/logs/reproduction_histories.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for key, label, color in [
        ("UNSW_Official_DLB_All42", "UNSW-NB15 All-42 (Clean Logits)", PALETTE["primary"]),
        ("UNSW_Official_DLB_GA", "UNSW-NB15 GA-Selected (Clean Logits)", PALETTE["teal"]),
        ("CICIDS2017_DDoS_DLB", "CICIDS2017 DDoS (Clean Logits)", PALETTE["amber"]),
        ("RF_DLB_All7", "RF Fingerprinting (Original Double-Softmax)", PALETTE["accent"]),
    ]:
        if key not in hist:
            continue
        h = hist[key]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], label=f"{label} (Train)", color=color, lw=1.8)
        axes[0].plot(ep, h["val_loss"], ls="--", color=color, lw=1.4, alpha=0.8)
        axes[1].plot(ep, np.array(h["val_acc"]) * 100.0, label=f"{label} (Val)", color=color, lw=1.8)

    axes[0].set_title("(a) Training (solid) & Validation (dashed) Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=7.5)
    axes[1].set_title("(b) Validation Accuracy Across Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].legend(fontsize=7.5)
    fig.suptitle("Figure 5: Training and Validation Convergence Curves (Phase 3 Baseline Reproduction)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_training_validation_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig06_and_fig07_comparisons(root: Path, fig_dir: Path) -> None:
    df = pd.read_csv(root / "results/tables/comparative_summary.csv")
    scenarios = [
        ("UNSW_natural_official_shift", "UNSW\nOfficial Shift"),
        ("UNSW_sudden_covariate", "UNSW\nSudden Drift"),
        ("UNSW_gradual_covariate", "UNSW\nGradual Drift"),
        ("UNSW_recurring_regime", "UNSW\nRecurring"),
        ("UNSW_unseen_attack_emergence", "UNSW\nUnseen Attacks"),
        ("CICIDS2017_natural_multiday", "CICIDS2017\nMulti-Day"),
    ]
    models = [
        ("Static_DL_IID_INT8", "Static DL-IID (INT8)", PALETTE["slate"]),
        ("Static_XGBoost", "Static XGBoost", PALETTE["amber"]),
        ("Streaming_River_HAT", "River HAT (Streaming)", PALETTE["purple"]),
        ("Periodic_Retrain_DL_IID", "Periodic Retrain DL-IID", PALETTE["teal"]),
        ("Oracle_ADWIN_DL_IID", "Oracle ADWIN DL-IID", "#2e86c1"),
        ("A_DL_IID_Proposed", "A-DL-IID (Proposed)", PALETTE["accent"]),
    ]

    for metric_col, err_col, ylabel, title, fname in [
        ("post_acc_mean", "post_acc_std", "Post-Drift Accuracy (%)", "Figure 6: Post-Drift Detection Accuracy Comparison Across 6 Non-Stationary Scenarios (5 Seeds)", "fig06_accuracy_comparison.png"),
        ("post_macro_f1_mean", "post_macro_f1_std", "Post-Drift Macro-F1 (%)", "Figure 7: Post-Drift Macro-F1 Comparison Across 6 Non-Stationary Scenarios (5 Seeds)", "fig07_f1_comparison.png"),
    ]:
        fig, ax = plt.subplots(figsize=(12.5, 5.0))
        x = np.arange(len(scenarios))
        bw = 0.13
        for mi, (m_key, m_lbl, col) in enumerate(models):
            vals, errs = [], []
            for sc_key, _ in scenarios:
                row = df[(df["scenario"] == sc_key) & (df["model"] == m_key)]
                vals.append(float(row[metric_col].iloc[0]) * 100.0 if len(row) else 0.0)
                errs.append(float(row[err_col].iloc[0]) * 100.0 if len(row) else 0.0)
            offset = (mi - (len(models) - 1) / 2) * bw
            ax.bar(x + offset, vals, width=bw, yerr=errs, capsize=2.5, label=m_lbl, color=col, edgecolor="#222222", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([s[1] for s in scenarios])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 108)
        ax.set_title(title)
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        fig.tight_layout()
        fig.savefig(fig_dir / fname, bbox_inches="tight")
        plt.close(fig)


def fig08_confusion_matrices(root: Path, fig_dir: Path) -> None:
    data = json.loads((root / "results/logs/phase7_comparative_results.json").read_text())
    traj = data["seed42_trajectories"]

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.0))
    panels = [
        ("UNSW_sudden_covariate", "Static_DL_IID_INT8", "(a) UNSW Sudden Drift: Static DL-IID"),
        ("UNSW_sudden_covariate", "A_DL_IID_Proposed", "(b) UNSW Sudden Drift: A-DL-IID (Proposed)"),
        ("CICIDS2017_natural_multiday", "Static_DL_IID_INT8", "(c) CICIDS2017 Multi-Day: Static DL-IID"),
        ("CICIDS2017_natural_multiday", "A_DL_IID_Proposed", "(d) CICIDS2017 Multi-Day: A-DL-IID (Proposed)"),
    ]
    for ax, (sc, m, title) in zip(axes.ravel(), panels):
        wins = traj[sc][m]
        # Aggregate confusion matrix over post-drift windows
        t0 = next((w["window_id"] for w in wins if w.get("is_true_drift_point")), len(wins) // 3)
        post = [w for w in wins if w["window_id"] >= t0]
        tn = sum(w.get("tn", 0) for w in post)
        fp = sum(w.get("fp", 0) for w in post)
        fn = sum(w.get("fn", 0) for w in post)
        tp = sum(w.get("tp", 0) for w in post)
        cm = np.array([[tn, fp], [fn, tp]], dtype=np.float64)
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        annot = np.array([[f"{int(cm[i,j]):,}\n({cm_pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)])
        sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                    xticklabels=["Pred Benign", "Pred Attack"], yticklabels=["True Benign", "True Attack"], ax=ax)
        ax.set_title(title)
    fig.suptitle("Figure 8: Aggregated Post-Drift Confusion Matrices (Seed 42)", y=1.01, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig08_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def fig09_drift_timeline(root: Path, fig_dir: Path) -> None:
    p4 = json.loads((root / "results/logs/phase4_drift_degradation.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 6.8), sharex=False)
    for ax, sc, title in [
        (axes[0], "UNSW_sudden_covariate", "(a) UNSW-NB15 Sudden Covariate Shift: Label-Free Drift Signals & Alarms"),
        (axes[1], "CICIDS2017_natural_multiday", "(b) CICIDS2017 Chronological Multi-Day Stream: Natural Drift Signals & Alarms"),
    ]:
        wlogs = p4["window_logs"][sc]
        x = [w["window_id"] for w in wlogs]
        comp = [w["composite_score"] for w in wlogs]
        ks = [w["ks_mean_topk"] for w in wlogs]
        mmd = [w["mmd2"] for w in wlogs]
        ax.plot(x, comp, marker="o", lw=2.0, color=PALETTE["accent"], label="Composite Drift Score S(W_t)")
        ax.axhline(1.0, color=PALETTE["accent"], ls="--", lw=1.2, label="Trigger Threshold (S = 1.0)")
        ax2 = ax.twinx()
        ax2.plot(x, ks, marker="s", lw=1.4, ls="-.", color=PALETTE["primary"], alpha=0.85, label="Top-5 KS Statistic")
        ax2.plot(x, mmd, marker="^", lw=1.4, ls=":", color=PALETTE["teal"], alpha=0.9, label="BiLSTM Rep. MMD^2")
        for w in wlogs:
            if w["is_true_drift_point"]:
                ax.axvline(w["window_id"], color="#2c3e50", ls=":", lw=1.6)
            if w["alarm_hybrid"]:
                ax.scatter([w["window_id"]], [w["composite_score"]], s=95, facecolors="none", edgecolors="#c0392b", linewidths=2.0, zorder=5)
        ax.set_ylabel("Composite Score S(W_t)")
        ax2.set_ylabel("KS / MMD^2 Magnitude")
        ax.set_xlabel("Chronological Window Index")
        ax.set_title(title)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=2)
    fig.suptitle("Figure 9: Label-Free Multi-Signal Drift Detection Timeline (Circles = Hybrid Alarms, Dotted Lines = True Shift Onsets)", y=1.01, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig09_drift_detection_timeline.png", bbox_inches="tight")
    plt.close(fig)


def fig10_degradation_under_drift(root: Path, fig_dir: Path) -> None:
    df = pd.read_csv(root / "research/drift/drift_degradation_summary.csv")
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    x = np.arange(len(df))
    w = 0.27
    ax.bar(x - w, df["pre_drift_macro_f1"] * 100.0, width=w, label="Pre-Drift Macro-F1 (%)", color=PALETTE["primary"])
    ax.bar(x, df["post_drift_macro_f1"] * 100.0, width=w, label="Post-Drift Mean Macro-F1 (%)", color=PALETTE["amber"])
    ax.bar(x + w, df["min_macro_f1"] * 100.0, width=w, label="Worst-Window Macro-F1 (%)", color=PALETTE["accent"])
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("UNSW_", "UNSW\n").replace("CICIDS2017_", "CICIDS\n").replace("_", " ") for s in df["scenario"]], fontsize=8.3)
    ax.set_ylabel("Macro-F1 Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Figure 10: Static DL-IID (INT8) Performance Degradation Across Stationary, Natural, and Controlled Drift Scenarios")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_performance_degradation_under_drift.png", bbox_inches="tight")
    plt.close(fig)


def fig11_recovery_curves(root: Path, fig_dir: Path) -> None:
    data = json.loads((root / "results/logs/phase7_comparative_results.json").read_text())
    traj = data["seed42_trajectories"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    panels = [
        ("UNSW_sudden_covariate", "(a) UNSW-NB15 Sudden Covariate Shift"),
        ("UNSW_recurring_regime", "(b) UNSW-NB15 Recurring Regime (A->B->A->B)"),
        ("UNSW_unseen_attack_emergence", "(c) UNSW-NB15 Unseen Attack Emergence (Real Concept Drift)"),
        ("CICIDS2017_natural_multiday", "(d) CICIDS2017 Chronological Multi-Day Shift"),
    ]
    styles = [
        ("Static_DL_IID_INT8", "Static DL-IID (INT8)", PALETTE["slate"], "--", "o"),
        ("Streaming_River_HAT", "River HAT (Streaming)", PALETTE["purple"], ":", "^"),
        ("Periodic_Retrain_DL_IID", "Periodic Retrain DL-IID", PALETTE["teal"], "-.", "s"),
        ("Oracle_ADWIN_DL_IID", "Oracle ADWIN DL-IID", "#2e86c1", "-", "d"),
        ("A_DL_IID_Proposed", "A-DL-IID (Proposed)", PALETTE["accent"], "-", "o"),
    ]
    for ax, (sc, title) in zip(axes.ravel(), panels):
        for m_key, m_lbl, col, ls, mk in styles:
            if m_key not in traj[sc]:
                continue
            wlogs = traj[sc][m_key]
            xs = [w["window_id"] for w in wlogs]
            ys = [w["macro_f1"] * 100.0 for w in wlogs]
            lw = 2.4 if m_key == "A_DL_IID_Proposed" else 1.5
            ax.plot(xs, ys, label=m_lbl, color=col, ls=ls, marker=mk, markersize=4.5, lw=lw)
        for w in traj[sc]["A_DL_IID_Proposed"]:
            if w.get("is_true_drift_point"):
                ax.axvline(w["window_id"], color="#2c3e50", ls=":", lw=1.3, alpha=0.8)
            if w.get("adapted"):
                ax.scatter([w["window_id"]], [w["macro_f1"] * 100.0], s=75, facecolors="none", edgecolors=PALETTE["accent"], linewidths=1.8, zorder=6)
        ax.set_title(title)
        ax.set_xlabel("Stream Window")
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_ylim(25, 103)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Figure 11: Prequential Adaptation & Recovery Curves Under Non-Stationary Traffic (Circles = A-DL-IID Adaptation Triggers)", y=1.01, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(fig_dir / "fig11_adaptation_recovery_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig12_xai_feature_importance(root: Path, fig_dir: Path) -> None:
    ab = json.loads((root / "results/logs/phase7_ablation_xai.json").read_text())
    xai = ab["xai_audit"]
    feats = xai["feature_names"]
    lime_pre = np.array(xai["lime_pre_importance"])
    lime_post = np.array(xai["lime_post_adapt_importance"])
    shap_pre = np.array(xai["shap_pre_importance"])
    shap_post = np.array(xai["shap_post_adapt_importance"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    # Top 12 features by post-adaptation SHAP / LIME
    top_l = np.argsort(-(lime_pre + lime_post))[:12][::-1]
    y = np.arange(len(top_l))
    h = 0.36
    ax1.barh(y - h / 2, lime_pre[top_l], height=h, label="Pre-Drift Static DL-IID", color=PALETTE["primary"])
    ax1.barh(y + h / 2, lime_post[top_l], height=h, label="Post-Adaptation A-DL-IID", color=PALETTE["accent"])
    ax1.set_yticks(y)
    ax1.set_yticklabels([feats[i] for i in top_l])
    ax1.set_xlabel("Mean |LIME Weight|")
    ax1.set_title(f"(a) LIME Attribution Shift (Spearman rho={xai['lime_pre_vs_post_adapt']['spearman_rho']:.2f})")
    ax1.legend()

    top_s = np.argsort(-(shap_pre + shap_post))[:12][::-1]
    ax2.barh(y - h / 2, shap_pre[top_s], height=h, label="Pre-Drift Static DL-IID", color=PALETTE["primary"])
    ax2.barh(y + h / 2, shap_post[top_s], height=h, label="Post-Adaptation A-DL-IID", color=PALETTE["teal"])
    ax2.set_yticks(y)
    ax2.set_yticklabels([feats[i] for i in top_s])
    ax2.set_xlabel("Mean |SHAP Value|")
    ax2.set_title(f"(b) KernelSHAP Attribution Shift (Spearman rho={xai['shap_pre_vs_post_adapt']['spearman_rho']:.2f})")
    ax2.legend()

    fig.suptitle("Figure 12: Pre-Drift vs. Post-Adaptation Feature Importance Shift (LIME and KernelSHAP on UNSW-NB15)", y=1.01, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig12_feature_importance_xai_drift.png", bbox_inches="tight")
    plt.close(fig)


def fig13_and_fig14_efficiency(root: Path, fig_dir: Path) -> None:
    df = pd.read_csv(root / "results/tables/comparative_summary.csv")
    sub = df[df["scenario"] == "UNSW_sudden_covariate"].copy()
    ab = pd.read_csv(root / "results/tables/ablation_results.csv")
    q_sub = ab[ab["ablation"] == "4_quantization"].groupby("variant")[["model_size_kb", "infer_ms_per_sample"]].mean().reset_index()

    # Build clean model footprint table
    size_rows = [
        ("A-DL-IID (INT8 Full)", float(q_sub[q_sub["variant"] == "INT8_Full_LSTM_Linear"]["model_size_kb"].iloc[0]), PALETTE["teal"]),
        ("A-DL-IID (INT8 LSTM)", float(sub[sub["model"] == "A_DL_IID_Proposed"]["model_size_kb"].iloc[0]), PALETTE["accent"]),
        ("Static DL-IID+GA (INT8)", float(sub[sub["model"] == "Static_DL_IID_GA_INT8"]["model_size_kb"].iloc[0]), PALETTE["primary"]),
        ("Static MLP (FP32)", float(sub[sub["model"] == "Static_MLP"]["model_size_kb"].iloc[0]), PALETTE["slate"]),
        ("DLB Shadow (FP32)", float(q_sub[q_sub["variant"] == "FP32_Shadow"]["model_size_kb"].iloc[0]), "#2e86c1"),
        ("LightGBM", float(sub[sub["model"] == "Static_LightGBM"]["model_size_kb"].iloc[0]), PALETTE["amber"]),
        ("XGBoost", float(sub[sub["model"] == "Static_XGBoost"]["model_size_kb"].iloc[0]), "#ca6f1e"),
        ("River HAT", float(sub[sub["model"] == "Streaming_River_HAT"]["model_size_kb"].iloc[0]), PALETTE["purple"]),
        ("Random Forest", float(sub[sub["model"] == "Static_RandomForest"]["model_size_kb"].iloc[0]), "#7f8c8d"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    names = [r[0] for r in size_rows]
    vals = [r[1] for r in size_rows]
    cols = [r[2] for r in size_rows]
    bars = ax.barh(names[::-1], vals[::-1], color=cols[::-1], edgecolor="#222222", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Serialized Model Size (KB, log scale)")
    ax.set_title("Figure 13: Serialized Model Storage Footprint Comparison (UNSW-NB15)")
    for b, v in zip(bars, vals[::-1]):
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2, f"{v:.1f} KB", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(right=max(vals) * 3.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig13_model_size_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 14: Inference Latency Comparison (ms/sample)
    lat_rows = [
        ("A-DL-IID (INT8 Full)", float(q_sub[q_sub["variant"] == "INT8_Full_LSTM_Linear"]["infer_ms_per_sample"].iloc[0]), PALETTE["teal"]),
        ("A-DL-IID (INT8 LSTM)", float(sub[sub["model"] == "A_DL_IID_Proposed"]["infer_ms_per_sample"].iloc[0]), PALETTE["accent"]),
        ("DLB Shadow (FP32)", float(q_sub[q_sub["variant"] == "FP32_Shadow"]["infer_ms_per_sample"].iloc[0]), "#2e86c1"),
        ("Static MLP (FP32)", float(sub[sub["model"] == "Static_MLP"]["infer_ms_per_sample"].iloc[0]), PALETTE["slate"]),
        ("XGBoost", float(sub[sub["model"] == "Static_XGBoost"]["infer_ms_per_sample"].iloc[0]), "#ca6f1e"),
        ("LightGBM", float(sub[sub["model"] == "Static_LightGBM"]["infer_ms_per_sample"].iloc[0]), PALETTE["amber"]),
        ("Random Forest", float(sub[sub["model"] == "Static_RandomForest"]["infer_ms_per_sample"].iloc[0]), "#7f8c8d"),
        ("River HAT (1-by-1)", float(sub[sub["model"] == "Streaming_River_HAT"]["infer_ms_per_sample"].iloc[0]), PALETTE["purple"]),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    lnames = [r[0] for r in lat_rows]
    lvals = [r[1] for r in lat_rows]
    lcols = [r[2] for r in lat_rows]
    bars = ax.barh(lnames[::-1], lvals[::-1], color=lcols[::-1], edgecolor="#222222", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("CPU Inference Latency (ms / sample, log scale)")
    ax.set_title("Figure 14: Edge CPU Inference Latency Comparison (Apple M1 Pro)")
    for b, v in zip(bars, lvals[::-1]):
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2, f"{v:.4f} ms", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(right=max(lvals) * 4.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig14_inference_latency_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig15_ablation_results(root: Path, fig_dir: Path) -> None:
    ab = pd.read_csv(root / "results/tables/ablation_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))

    # Panel A: Drift Detector Ablation on Sudden Covariate Shift
    a1 = ab[(ab["ablation"] == "1_drift_detector") & (ab["scenario"] == "sudden_covariate")].groupby("variant")["post_drift_macro_f1"].agg(["mean", "std"]).sort_values("mean")
    axes[0].barh(a1.index, a1["mean"] * 100.0, xerr=a1["std"] * 100.0, capsize=2.5, color=PALETTE["primary"])
    axes[0].set_xlabel("Post-Drift Macro-F1 (%)")
    axes[0].set_title("(a) Drift Detector Ablation\n(Sudden Shift)")
    axes[0].set_xlim(50, 100)

    # Panel B: Adaptation & Replay Ablation on Recurring Regime
    a2 = ab[(ab["ablation"] == "2_adaptation_replay") & (ab["scenario"] == "recurring_regime")].groupby("variant")["post_drift_macro_f1"].agg(["mean", "std"]).sort_values("mean")
    axes[1].barh(a2.index, a2["mean"] * 100.0, xerr=a2["std"] * 100.0, capsize=2.5, color=PALETTE["teal"])
    axes[1].set_xlabel("Post-Drift Macro-F1 (%)")
    axes[1].set_title("(b) Replay, Query & Budget Ablation\n(Recurring Regime)")
    axes[1].set_xlim(50, 100)

    # Panel C: Feature Selection (All-42 vs GA-Pruned) Static vs Adaptive
    a3 = ab[(ab["ablation"] == "3_feature_selection") & (ab["scenario"] == "sudden_covariate")].groupby("variant")["post_drift_macro_f1"].agg(["mean", "std"]).sort_values("mean")
    axes[2].barh(a3.index, a3["mean"] * 100.0, xerr=a3["std"] * 100.0, capsize=2.5, color=PALETTE["accent"])
    axes[2].set_xlabel("Post-Drift Macro-F1 (%)")
    axes[2].set_title("(c) GA Pruning vs Full Features\n(Static vs Adaptive)")
    axes[2].set_xlim(50, 100)

    fig.suptitle("Figure 15: Multi-Dimensional Ablation Study Results (3-Seed Mean +/- Std)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig15_ablation_study_results.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fig_dir = root / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig01_original_architecture(fig_dir)
    fig02_proposed_architecture(fig_dir)
    fig03_and_fig04_dataset_distributions(root, fig_dir)
    fig05_training_curves(root, fig_dir)
    fig06_and_fig07_comparisons(root, fig_dir)
    fig08_confusion_matrices(root, fig_dir)
    fig09_drift_timeline(root, fig_dir)
    fig10_degradation_under_drift(root, fig_dir)
    fig11_recovery_curves(root, fig_dir)
    fig12_xai_feature_importance(root, fig_dir)
    fig13_and_fig14_efficiency(root, fig_dir)
    fig15_ablation_results(root, fig_dir)

    created = sorted(p.name for p in fig_dir.glob("fig*.png"))
    print(f"Generated {len(created)} publication figures in {fig_dir}:")
    for name in created:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
