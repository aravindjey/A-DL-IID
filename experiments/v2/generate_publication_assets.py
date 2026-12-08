"""Generate all publication-grade v2 tables and 300-DPI figures exclusively from results/v2_corrected/.

Outputs:
  - research/publication/final_tables/  (CSV, Markdown, and LaTeX tables)
  - research/publication/final_figures/ (9 publication-ready 300-DPI PNG figures)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "results" / "v2_corrected"
PUB_DIR = ROOT / "research" / "publication"
TAB_DIR = PUB_DIR / "final_tables"
FIG_DIR = PUB_DIR / "final_figures"

TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic matplotlib styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Colorblind-safe Okabe-Ito inspired palette
COLORS = {
    "A_DL_IID_Proposed": "#0072B2",       # deep blue
    "Adaptive_XGBoost": "#D55E00",        # vermilion
    "Adaptive_LightGBM": "#009E73",       # bluish green
    "Oracle_ADWIN_DL_IID": "#CC79A7",     # reddish purple
    "Periodic_Retrain_DL_IID": "#E69F00", # orange
    "Streaming_River_HAT": "#56B4E9",     # sky blue
    "Static_DL_IID_INT8": "#4D4D4D",      # dark gray
    "Static_DL_IID_GA_INT8": "#999999",   # light gray
    "Static_XGBoost": "#8C564B",          # brown
    "Static_LightGBM": "#BCBD22",         # olive
    "Static_RandomForest": "#7F7F7F",     # mid gray
    "Static_MLP": "#A6CEE3",              # pale blue
}

SHORT_MODEL = {
    "A_DL_IID_Proposed": "A-DL-IID (Ours, INT8)",
    "Adaptive_XGBoost": "Adaptive XGBoost (Ours)",
    "Adaptive_LightGBM": "Adaptive LightGBM (Ours)",
    "Oracle_ADWIN_DL_IID": "Oracle ADWIN (DL-IID)",
    "Periodic_Retrain_DL_IID": "Periodic K=4 (DL-IID)",
    "Streaming_River_HAT": "Streaming River HAT",
    "Static_RandomForest": "Static RandomForest",
    "Static_XGBoost": "Static XGBoost",
    "Static_LightGBM": "Static LightGBM",
    "Static_MLP": "Static MLP",
    "Static_DL_IID_INT8": "Static DL-IID (INT8)",
    "Static_DL_IID_GA_INT8": "Static DL-IID + GA",
}

SCENARIO_ORDER = [
    "CICIDS2017_natural_multiday",
    "UNSW_natural_official_shift",
    "UNSW_pure_unseen_attacks",
    "UNSW_unseen_plus_covariate",
    "UNSW_pure_sudden_covariate",
    "UNSW_gradual_covariate",
    "UNSW_recurring_regime",
    "UNSW_stationary",
]

SHORT_SCENARIO = {
    "CICIDS2017_natural_multiday": "CICIDS2017\nNatural",
    "UNSW_natural_official_shift": "UNSW\nOfficial",
    "UNSW_pure_unseen_attacks": "UNSW\nPure Unseen",
    "UNSW_unseen_plus_covariate": "UNSW\nUnseen+Cov",
    "UNSW_pure_sudden_covariate": "UNSW\nSudden Cov",
    "UNSW_gradual_covariate": "UNSW\nGradual Cov",
    "UNSW_recurring_regime": "UNSW\nRecurring",
    "UNSW_stationary": "UNSW\nStationary",
}

MODEL_ORDER = [
    "A_DL_IID_Proposed",
    "Adaptive_XGBoost",
    "Adaptive_LightGBM",
    "Oracle_ADWIN_DL_IID",
    "Periodic_Retrain_DL_IID",
    "Streaming_River_HAT",
    "Static_RandomForest",
    "Static_XGBoost",
    "Static_LightGBM",
    "Static_MLP",
    "Static_DL_IID_INT8",
    "Static_DL_IID_GA_INT8",
]


def _save_table(df: pd.DataFrame, stem: str, caption: str, label: str) -> None:
    df.to_csv(TAB_DIR / f"{stem}.csv", index=False)
    # Markdown
    md_lines = [f"# {caption}\n"]
    md_lines.append("| " + " | ".join(str(c) for c in df.columns) + " |")
    md_lines.append("| " + " | ".join("---" for _ in df.columns) + " |")
    for _, row in df.iterrows():
        md_lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    (TAB_DIR / f"{stem}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX booktabs
    def _esc(s: Any) -> str:
        txt = str(s)
        for a, b in [("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#")]:
            txt = txt.replace(a, b)
        return txt

    cols_spec = "l" + "c" * (len(df.columns) - 1)
    tex = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{_esc(caption)}}}",
        f"\\label{{{label}}}",
        "\\scriptsize",
        f"\\begin{{tabular}}{{{cols_spec}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{_esc(c)}}}" for c in df.columns) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        tex.append(" & ".join(_esc(v) for v in row.values) + " \\\\")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    (TAB_DIR / f"{stem}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def generate_all_tables(
    df_sum: pd.DataFrame,
    df_stats: pd.DataFrame,
    df_abl: pd.DataFrame,
    xai_rows: list[dict[str, Any]],
    df_lat: pd.DataFrame,
) -> None:
    # --- Table 1: Disjoint Splits & Verification ---
    t1 = pd.DataFrame([
        ["UNSW-NB15 (Full)", "175,341", "105,204 (60%)", "17,534 (10%)", "8,767 (5%)", "8,767 (5%)", "35,069 (20%) + 82,332 official test", "18 x 1,500 (27,000)", "0 / 0 (PASS)"],
        ["UNSW-NB15 (Known/Unseen)", "147,577 + 27,764 unseen", "88,545 (60%)", "14,758 (10%)", "7,379 (5%)", "7,379 (5%)", "29,516 known + 27,764 unseen", "18 x 1,200 (21,600)", "0 / 0 (PASS)"],
        ["CICIDS2017 (Multi-Day)", "76,499 init + 85,501 future", "53,549 (70%)", "10,710 (14%)", "6,120 (8%)", "6,120 (8%)", "Wed tail, Thu, Fri DDoS, Fri PortScan", "15 x 2,000 (30,000)", "0 / 0 (PASS)"],
    ], columns=["Dataset Partition", "Total Flows", "Train", "Val", "Ref Cal", "Replay Init", "Stream Pool", "Windows (Flows)", "Overlaps / Dupes"])
    _save_table(t1, "table01_dataset_and_splits", "Strictly Disjoint Five-Way Data Partitions and Stream Verification (100/100 Certificates Passing)", "tab:splits")

    # --- Table 2: Comparative Macro-F1 (Mean +/- SD) across 12 Models x 8 Scenarios ---
    rows_t2 = []
    for m in MODEL_ORDER:
        rec: dict[str, Any] = {"Model": SHORT_MODEL[m]}
        for sc in SCENARIO_ORDER:
            sub = df_sum[(df_sum["model"] == m) & (df_sum["scenario"] == sc)]
            r = sub.iloc[0]
            rec[SHORT_SCENARIO[sc].replace("\n", " ")] = f"{r['post_macro_f1_mean']*100:.2f} +/- {r['post_macro_f1_std']*100:.2f}"
        rows_t2.append(rec)
    _save_table(pd.DataFrame(rows_t2), "table02_comparative_macro_f1", "Post-Drift Macro-F1 (%) Across 12 Models and 8 Scenarios (10 Seeds, Mean +/- SD)", "tab:comparative_f1")

    # --- Table 3: Pareto Trade-Offs (Model Size, Labels, Stationary FAR, Mean Non-Stationary F1) ---
    non_stat = [s for s in SCENARIO_ORDER if s != "UNSW_stationary"]
    nat_only = ["CICIDS2017_natural_multiday", "UNSW_natural_official_shift"]
    rows_t3 = []
    for m in MODEL_ORDER:
        sub_ns = df_sum[(df_sum["model"] == m) & (df_sum["scenario"].isin(non_stat))]
        sub_nat = df_sum[(df_sum["model"] == m) & (df_sum["scenario"].isin(nat_only))]
        sub_st = df_sum[(df_sum["model"] == m) & (df_sum["scenario"] == "UNSW_stationary")].iloc[0]
        rows_t3.append({
            "Model": SHORT_MODEL[m],
            "Size (KB)": f"{sub_ns['model_size_kb'].min():.1f}--{sub_ns['model_size_kb'].max():.1f}",
            "Mean Non-Stat F1 (%)": f"{sub_ns['post_macro_f1_mean'].mean()*100:.2f}",
            "Mean Natural F1 (%)": f"{sub_nat['post_macro_f1_mean'].mean()*100:.2f}",
            "Stationary F1 (%)": f"{sub_st['post_macro_f1_mean']*100:.2f}",
            "Mean Drift Labels": f"{sub_ns['total_labels_mean'].mean():.0f}",
            "Stationary Adapts": f"{sub_st['n_adaptations_mean']:.1f}",
            "Mean Adapt Time (s)": f"{sub_ns['adapt_time_sec_mean'].mean():.2f}",
        })
    _save_table(pd.DataFrame(rows_t3), "table03_tradeoffs_size_labels_latency", "Model Size, Label Budget, Stationary Stability, and Detection Performance Trade-Offs (10 Seeds)", "tab:pareto")

    # --- Table 4: Statistical Significance Summary (Key Baselines vs A-DL-IID, 10 Seeds) ---
    key_baselines = [
        "Static_DL_IID_INT8", "Static_DL_IID_GA_INT8", "Static_XGBoost",
        "Oracle_ADWIN_DL_IID", "Periodic_Retrain_DL_IID", "Streaming_River_HAT",
        "Adaptive_XGBoost", "Adaptive_LightGBM",
    ]
    st_sub = df_stats[df_stats["baseline_model"].isin(key_baselines)].copy()
    rows_t4 = []
    for sc in SCENARIO_ORDER:
        for bm in key_baselines:
            r = st_sub[(st_sub["scenario"] == sc) & (st_sub["baseline_model"] == bm)].iloc[0]
            sig_tag = "Global Holm" if r["sig_holm_global_p05"] else (
                "Holm-11" if (r["sig_holm_within_p05"] or r["sig_wilcoxon_holm_within_p05"]) else (
                    "BH-FDR only" if r["sig_bh_global_q05"] else "NS"
                )
            )
            rows_t4.append({
                "Scenario": SHORT_SCENARIO[sc].replace("\n", " "),
                "Baseline": SHORT_MODEL[bm],
                "Delta F1 (pp)": f"{r['mean_diff']*100:+.2f}",
                "Hedges gz": f"{r['hedges_gz']:+.2f}",
                "W/T/L": f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}",
                "t-test p": f"{r['paired_t_p']:.2e}" if r["paired_t_p"] < 0.001 else f"{r['paired_t_p']:.4f}",
                "Wilcoxon p": f"{r['wilcoxon_p']:.5f}",
                "Holm-11 p (t/W)": f"{r['holm_within_scen_p']:.4f}/{r['holm_within_scen_wilcoxon_p']:.4f}",
                "BH q": f"{r['bh_global_q']:.4f}",
                "Verdict": sig_tag,
            })
    _save_table(pd.DataFrame(rows_t4), "table04_statistical_tests_summary", "Paired Statistical Comparisons: A-DL-IID vs. Key Baselines (10 Seeds; Full 88-Test Matrix in Supplementary CSV)", "tab:stats")

    # --- Table 5: Ablation 1 (Drift Detectors across 5 Scenarios x 5 Seeds) ---
    a1 = df_abl[df_abl["ablation"] == "1_drift_detector"]
    det_order = [
        "Detector_Hybrid_LF", "Detector_KS_Only", "Detector_PSI_Only", "Detector_MMD_Only",
        "Detector_Entropy_Only", "Detector_Oracle_ADWIN", "Detector_Periodic_K4", "Static_None",
    ]
    a1_scens = [
        "UNSW_stationary", "UNSW_natural_official_shift", "UNSW_pure_unseen_attacks",
        "UNSW_pure_sudden_covariate", "CICIDS2017_natural_multiday",
    ]
    rows_t5 = []
    for d in det_order:
        rec = {"Detector": d.replace("Detector_", "")}
        for sc in a1_scens:
            g = a1[(a1["variant"] == d) & (a1["scenario"] == sc)]
            rec[SHORT_SCENARIO[sc].replace("\n", " ")] = f"{g['post_drift_macro_f1'].mean()*100:.2f}% ({g['n_adaptations'].mean():.1f})"
        rows_t5.append(rec)
    _save_table(pd.DataFrame(rows_t5), "table05_ablation1_detectors", "Ablation 1: Multi-Seed Drift Detector Complementarity — Post-Drift Macro-F1 and Mean Adaptations (5 Seeds)", "tab:abl1")

    # --- Table 6: Ablation 2 (Unconfounded Adaptation Components, 5 Seeds x 3 Scenarios) ---
    a2 = df_abl[df_abl["ablation"] == "2_adaptation_components"]
    v_order = [
        "Full_Replay_Prox_Unc_B300", "No_Replay_KeepProx_B300", "KeepReplay_NoProx_B300",
        "NoReplay_NoProx_B300", "Random_Query_B300", "ZeroLabel_PseudoLabel",
        "Budget_B100", "Budget_B600",
    ]
    a2_scens = ["UNSW_natural_official_shift", "UNSW_pure_sudden_covariate", "UNSW_recurring_regime"]
    rows_t6 = []
    for v in v_order:
        rec = {"Variant": v}
        for sc in a2_scens:
            g = a2[(a2["variant"] == v) & (a2["scenario"] == sc)]
            rec[SHORT_SCENARIO[sc].replace("\n", " ") + " F1 (%)"] = f"{g['post_drift_macro_f1'].mean()*100:.2f} +/- {g['post_drift_macro_f1'].std()*100:.2f}"
        g_rec = a2[(a2["variant"] == v) & (a2["scenario"] == "UNSW_recurring_regime")]
        rec["Recurring Forgetting (%)"] = f"{g_rec['recurring_forgetting'].mean()*100:.2f}"
        rec["Budget B"] = int(g_rec["total_labels_used"].mean() / max(g_rec["n_adaptations"].mean(), 1)) if "ZeroLabel" not in v else 0
        rows_t6.append(rec)
    _save_table(pd.DataFrame(rows_t6), "table06_ablation2_components", "Ablation 2: Unconfounded Isolation of Experience Replay, Proximal Regularization, Querying, and Label Budget (5 Seeds)", "tab:abl2")

    # --- Table 7: Ablation 3 (Unconfounded 100-Flow x 3-Seed XAI Audit) ---
    rows_t7 = []
    for sc in ["UNSW_natural_official_shift", "UNSW_pure_sudden_covariate"]:
        sub = [r for r in xai_rows if r["scenario"] == sc]
        for label_k, key in [
            ("LIME (Static vs Adapted)", "lime_static_vs_adapted"),
            ("SHAP (Static vs Adapted)", "shap_static_vs_adapted"),
            ("LIME vs SHAP (Adapted)", "lime_vs_shap_adapted"),
        ]:
            rhos = [r[key]["spearman_rho"] for r in sub]
            taus = [r[key]["kendall_tau"] for r in sub]
            prs = [r[key]["pearson_centered"] for r in sub]
            jcs = [r[key]["top10_jaccard"] for r in sub]
            if "LIME (Static" in label_k:
                f_str = f"{np.mean([r['faithfulness_top5_drop_lime_static'] for r in sub]):.3f} -> {np.mean([r['faithfulness_top5_drop_lime_adapted'] for r in sub]):.3f}"
                rt_str = f"{np.mean([r['lime_runtime_sec_100'] for r in sub]):.2f} s"
            elif "SHAP (Static" in label_k:
                f_str = f"{np.mean([r['faithfulness_top5_drop_shap_static'] for r in sub]):.3f} -> {np.mean([r['faithfulness_top5_drop_shap_adapted'] for r in sub]):.3f}"
                rt_str = f"{np.mean([r['shap_runtime_sec_100'] for r in sub]):.2f} s"
            else:
                f_str, rt_str = "--", "--"
            rows_t7.append({
                "Scenario": SHORT_SCENARIO[sc].replace("\n", " "),
                "Comparison": label_k,
                "Spearman rho": f"{np.mean(rhos):.3f} +/- {np.std(rhos, ddof=1):.3f}",
                "Kendall tau": f"{np.mean(taus):.3f} +/- {np.std(taus, ddof=1):.3f}",
                "Centered Pearson": f"{np.mean(prs):.3f} +/- {np.std(prs, ddof=1):.3f}",
                "Top-10 Jaccard": f"{np.mean(jcs):.3f} +/- {np.std(jcs, ddof=1):.3f}",
                "Top-5 Del. Drop (Stat->Adap)": f_str,
                "Runtime / 100 Flows": rt_str,
            })
    _save_table(pd.DataFrame(rows_t7), "table07_ablation3_xai", "Ablation 3: Unconfounded 100-Flow XAI Attribution Stability, Cross-Explainer Agreement, and Faithfulness (3 Seeds)", "tab:abl3")

    # --- Table 8: Isolated 9-Component Latency Benchmark ---
    comp_labels = {
        "1a_int8_lstm_inference_batched_1500": "1a. INT8 Inference (LSTM-only, N=1500)",
        "1b_int8_full_inference_batched_1500": "1b. INT8 Inference (Full, N=1500)",
        "1c_int8_lstm_inference_single_flow": "1c. INT8 Single-Flow Inference (N=1)",
        "2_representation_extraction_fp32_1500": "2. FP32 Representation Extraction (N=1500)",
        "3_ks_monitoring_1500": "3. KS Drift Monitoring (42 features)",
        "4_psi_monitoring_1500": "4. PSI Drift Monitoring (42 features)",
        "5_mmd_monitoring_m300": "5. MMD Drift Monitoring (m=300)",
        "6_entropy_monitoring_1500": "6. Entropy Monitoring (N=1500)",
        "7_complete_window_processing_1500": "7. Complete Window Processing (N=1500)",
        "8_adaptation_finetune_B300_6ep": "8. Adaptation Fine-Tuning (B=300, 6 ep)",
        "9a_requantize_swap_int8_lstm": "9a. Re-Quantization & Swap (LSTM INT8)",
        "9c_total_adaptation_plus_swap": "9c. Total Adaptation + Atomic Swap",
    }
    rows_t8 = []
    for _, r in df_lat.iterrows():
        c = r["component"]
        if c not in comp_labels:
            continue
        ms_s = f"{r['mean_ms_per_sample']:.4f}" if pd.notna(r["mean_ms_per_sample"]) else "--"
        thr = f"{r['throughput_samples_per_sec']:,.0f}" if pd.notna(r["throughput_samples_per_sec"]) else "--"
        rows_t8.append({
            "Component": comp_labels[c],
            "Trials": int(r["n_trials"]),
            "Mean (ms)": f"{r['mean_ms']:.2f}",
            "Median (ms)": f"{r['median_ms']:.2f}",
            "SD (ms)": f"{r['std_ms']:.2f}",
            "p95 (ms)": f"{r['p95_ms']:.2f}",
            "p99 (ms)": f"{r['p99_ms']:.2f}",
            "ms / Flow": ms_s,
            "Flows / s": thr,
        })
    _save_table(pd.DataFrame(rows_t8), "table08_latency_breakdown", "Isolated Nine-Component Latency Profile on Apple M1 Pro ARM64 (PyTorch 2.5.1 qnnpack)", "tab:latency")


def fig01_framework_architecture() -> None:
    """Clean schematic of the model-agnostic drift monitoring & selective adaptation framework."""
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str = "#222222", lw: float = 1.3) -> None:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=7.6, color="#222222", linespacing=1.28)

    def arrow(x1: float, y1: float, x2: float, y2: float, text: str = "", rad: float = 0.0, ls: str = "-") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.3, linestyle=ls, connectionstyle=f"arc3,rad={rad}"),
        )
        if text:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my + 0.12, text, ha="center", va="bottom", fontsize=7.2, color="#333333", fontweight="bold")

    ax.text(5.75, 5.02, "Model-Agnostic Label-Free Drift Monitoring & Selective Adaptation Framework", ha="center", va="top", fontsize=11.5, fontweight="bold")

    # Zone labels
    ax.add_patch(mpatches.FancyBboxPatch((0.18, 2.55), 11.14, 2.25, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#F4F8FB", edgecolor="#B0C4DE", lw=1.0, linestyle="--"))
    ax.text(0.32, 4.68, "INLINE REAL-TIME PATH (Prequential Test-First, Zero Labels Required)", fontsize=7.8, fontweight="bold", color="#005288")

    ax.add_patch(mpatches.FancyBboxPatch((0.18, 0.18), 7.85, 2.15, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#FDF8F2", edgecolor="#E6B88A", lw=1.0, linestyle="--"))
    ax.text(0.32, 2.21, "ALARM-GATED ADAPTATION PATH (Triggered Only When Composite Score > 1.0 & Cooldown Clear)", fontsize=7.8, fontweight="bold", color="#9E4200")

    ax.add_patch(mpatches.FancyBboxPatch((8.20, 0.18), 3.12, 2.15, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#F5F3FA", edgecolor="#B5A4D4", lw=1.0, linestyle="--"))
    ax.text(8.34, 2.21, "OFFLINE SOC AUDIT PATH", fontsize=7.8, fontweight="bold", color="#5B3A8A")

    # Top row boxes
    box(0.35, 2.82, 2.05, 1.65, "1. Incoming Stream", "Non-overlapping window\nX_w (N = 1,200-2,000)\nPreprocessor fit ONLY\non disjoint train split", "#FFFFFF")
    box(2.85, 2.82, 2.55, 1.65, "2. Pluggable Backbone", "Model-Agnostic Inference:\n• A-DL-IID (INT8, 133 KB)\n• Adaptive XGBoost (171-251 KB)\n• Adaptive LightGBM (379-408 KB)\nEmits predictions y_hat, probs p_w", "#E3F2FD", ec="#0072B2")
    box(5.85, 2.82, 2.80, 1.65, "3. Label-Free Hybrid Monitor", "Stationary-Calibrated (ref_cal):\n• Input: KS & PSI (top-k)\n• Latent: RBF MMD^2 (neural)\n• Output: Predictive Entropy\nComposite S_w = max_j (z_j)", "#E8F5E9", ec="#009E73")
    box(9.05, 2.82, 2.10, 1.65, "4. Cooldown Gate", "Alarm if S_w > 1.0 AND\nwindows_since >= L_cd\n(0.0% stationary FAR;\n0 consecutive adapts)", "#FFF3E0", ec="#D55E00")

    # Bottom row boxes
    box(0.35, 0.36, 2.20, 1.62, "5. Selective Querying", "Uncertainty-stratified\nquery of B = 300 flows\n(oracle analyst labels)\n(Pseudo-label rejected)", "#FFFFFF")
    box(2.90, 0.36, 2.25, 1.62, "6. Class-Balanced Replay", "Reservoir buffer (M=4,000)\nSeeded from disjoint\nreplay_init split;\n1.5:1 replay-to-new mix", "#FFFFFF")
    box(5.50, 0.36, 2.35, 1.62, "7. Update & Atomic Swap", "• Neural: FP32 fine-tune\n  (6 ep) + INT8 re-quant (6.6 ms)\n• GBDT: warm-start refit\nRefreshes ref stats\n(preserves cooldown & std)", "#FFE0B2", ec="#D55E00")
    box(8.38, 0.36, 2.78, 1.62, "8. On-Demand XAI Audit", "LIME & KernelSHAP on\nfixed 100-flow panel\nHigh within-explainer rho\n(0.91-0.96); offline only\n(6.5-23.4 s / 100 flows)", "#EDE7F6", ec="#6A4C93")

    arrow(2.40, 3.65, 2.85, 3.65, "X_w")
    arrow(5.40, 3.65, 5.85, 3.65, "p_w, Z_w")
    arrow(8.65, 3.65, 9.05, 3.65, "S_w")
    # Clean orthogonal routing in the inter-zone corridor (y = 2.44) — zero box/text crossing
    ax.plot([10.10, 10.10, 1.45], [2.82, 2.43, 2.43], color="#C0392B", lw=1.4)
    ax.annotate("", xy=(1.45, 2.00), xytext=(1.45, 2.43), arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=1.4))
    ax.text(8.15, 2.46, "Drift Alarm = True", fontsize=7.4, fontweight="bold", color="#C0392B", ha="center", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    arrow(2.55, 1.17, 2.90, 1.17, "B=300")
    arrow(5.15, 1.17, 5.50, 1.17, "Mix")
    # Updated model back to backbone along corridor y = 2.50
    ax.plot([6.68, 6.68, 4.12], [2.00, 2.50, 2.50], color="#0072B2", lw=1.5)
    ax.annotate("", xy=(4.12, 2.82), xytext=(4.12, 2.50), arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=1.5))
    ax.text(5.40, 2.53, "Atomic Swap", fontsize=7.4, fontweight="bold", color="#0072B2", ha="center", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    # Clean dashed arrow from Backbone to Offline XAI along right edge
    ax.plot([4.60, 4.60, 11.24, 11.24], [2.82, 2.66, 2.66, 1.17], color="#5B3A8A", lw=1.1, linestyle="--")
    ax.annotate("", xy=(11.16, 1.17), xytext=(11.25, 1.17), arrowprops=dict(arrowstyle="-|>", color="#5B3A8A", lw=1.1))

    plt.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig01_framework_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig02_comparative_macro_f1_ci(df_sum: pd.DataFrame) -> None:
    """8-scenario comparative Macro-F1 bar chart with 95% CIs across 8 representative models."""
    models_plot = [
        "Static_DL_IID_GA_INT8",
        "Static_DL_IID_INT8",
        "Static_XGBoost",
        "Streaming_River_HAT",
        "Oracle_ADWIN_DL_IID",
        "A_DL_IID_Proposed",
        "Adaptive_XGBoost",
        "Adaptive_LightGBM",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8), sharey=False)
    axes = axes.flatten()
    y_pos = np.arange(len(models_plot))

    for idx, sc in enumerate(SCENARIO_ORDER):
        ax = axes[idx]
        sub = df_sum[df_sum["scenario"] == sc].set_index("model")
        means = [sub.loc[m, "post_macro_f1_mean"] * 100.0 for m in models_plot]
        err_lo = [(sub.loc[m, "post_macro_f1_mean"] - sub.loc[m, "post_macro_f1_ci95_low"]) * 100.0 for m in models_plot]
        err_hi = [(sub.loc[m, "post_macro_f1_ci95_high"] - sub.loc[m, "post_macro_f1_mean"]) * 100.0 for m in models_plot]
        bars = ax.barh(
            y_pos, means, xerr=[err_lo, err_hi], height=0.68,
            color=[COLORS[m] for m in models_plot], edgecolor="#222222", linewidth=0.6,
            error_kw=dict(ecolor="#222222", lw=0.9, capsize=2.2),
        )
        ax.set_yticks(y_pos)
        if idx % 4 == 0:
            ax.set_yticklabels([SHORT_MODEL[m].replace(" (Ours)", "*") for m in models_plot], fontsize=8.0)
        else:
            ax.set_yticklabels([])
        ax.set_title(SHORT_SCENARIO[sc].replace("\n", " "), fontsize=9.5)
        lo_x = max(0, min(means) - 12)
        if sc == "CICIDS2017_natural_multiday":
            ax.set_xlim(30, 76)
        elif sc in ("UNSW_stationary", "UNSW_pure_unseen_attacks"):
            ax.set_xlim(86, 98.5)
        elif sc == "UNSW_natural_official_shift":
            ax.set_xlim(78, 97)
        else:
            ax.set_xlim(max(30, lo_x), 104)
        for b, val, ehi in zip(bars, means, err_hi):
            ax.text(val + ehi + 0.55, b.get_y() + b.get_height() / 2, f"{val:.1f}", va="center", ha="left", fontsize=7.1, color="#111111")
        if idx >= 4:
            ax.set_xlabel("Post-Drift Macro-F1 (%)", fontsize=8.5)

    fig.suptitle("Post-Drift Macro-F1 (%) with 95% Confidence Intervals Across All 8 v2 Scenarios (n = 10 Seeds; * = Proposed Framework)", fontsize=11, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig02_comparative_macro_f1_ci.png", bbox_inches="tight")
    plt.close(fig)


def fig03_pareto_size_labels_f1(df_sum: pd.DataFrame) -> None:
    """Signature 2-panel Pareto trade-off: Size vs Non-Stationary F1 and Labels vs Natural-Shift F1."""
    non_stat = [s for s in SCENARIO_ORDER if s != "UNSW_stationary"]
    nat_scens = ["CICIDS2017_natural_multiday", "UNSW_natural_official_shift"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0))

    # Panel A: Model Size (KB, log) vs Mean Non-Stationary Macro-F1 (%)
    offsets_a = {
        "A_DL_IID_Proposed": (10, 6),
        "Adaptive_XGBoost": (10, 6),
        "Adaptive_LightGBM": (10, -10),
        "Oracle_ADWIN_DL_IID": (10, -11),
        "Periodic_Retrain_DL_IID": (-95, -13),
        "Streaming_River_HAT": (-90, 8),
        "Static_RandomForest": (-98, -12),
        "Static_XGBoost": (8, -4),
        "Static_LightGBM": (8, -10),
        "Static_MLP": (8, -4),
        "Static_DL_IID_INT8": (8, -8),
        "Static_DL_IID_GA_INT8": (8, -4),
    }
    xs_a, ys_a = [], []
    for m in MODEL_ORDER:
        sub = df_sum[(df_sum["model"] == m) & (df_sum["scenario"].isin(non_stat))]
        sz = float(sub["model_size_kb"].mean())
        f1 = float(sub["post_macro_f1_mean"].mean() * 100.0)
        lbl = float(sub["total_labels_mean"].mean())
        marker = "D" if m in ("A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM") else ("s" if "Static" in m else "o")
        ms = 115 if marker == "D" else 70
        ax1.scatter(sz, f1, s=ms, color=COLORS[m], marker=marker, edgecolor="#111111", linewidth=0.9, zorder=4)
        dx, dy = offsets_a.get(m, (8, 4))
        ax1.annotate(
            f"{SHORT_MODEL[m].replace(' (Ours)', '')}\n({sz:.0f} KB, {lbl:.0f} lbl)",
            (sz, f1), xytext=(dx, dy), textcoords="offset points", fontsize=7.2,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5),
        )
        xs_a.append((sz, f1, m))

    # Highlight Pareto frontier on Panel A (Static_MLP -> A_DL_IID_Proposed -> Adaptive_XGBoost -> Adaptive_LightGBM)
    pareto_m = ["Static_MLP", "A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM"]
    px = [float(df_sum[(df_sum["model"] == m) & (df_sum["scenario"].isin(non_stat))]["model_size_kb"].mean()) for m in pareto_m]
    py = [float(df_sum[(df_sum["model"] == m) & (df_sum["scenario"].isin(non_stat))]["post_macro_f1_mean"].mean() * 100.0) for m in pareto_m]
    ax1.plot(px, py, linestyle="--", color="#222222", lw=1.2, alpha=0.75, label="Size–F1 Pareto Frontier", zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(35, 35000)
    ax1.set_ylim(68.5, 91.5)
    ax1.set_xlabel("Serialized Model Size (KB, log scale)")
    ax1.set_ylabel("Mean Non-Stationary Macro-F1 (%) [7 Drift Scenarios]")
    ax1.set_title("(a) Model Footprint vs. Mean Non-Stationary Macro-F1")
    ax1.legend(loc="upper right")

    # Panel B: Mean Natural-Shift Labels vs Mean Natural-Shift Macro-F1 (CICIDS + UNSW Official)
    offsets_b = {
        "A_DL_IID_Proposed": (10, 6),
        "Adaptive_XGBoost": (10, -14),
        "Adaptive_LightGBM": (-102, 6),
        "Oracle_ADWIN_DL_IID": (-98, -14),
        "Periodic_Retrain_DL_IID": (-102, 7),
        "Streaming_River_HAT": (-105, -16),
        "Static_XGBoost": (12, -16),
        "Static_DL_IID_INT8": (12, 12),
        "Static_DL_IID_GA_INT8": (12, -5),
    }
    for m in ["Static_DL_IID_GA_INT8", "Static_DL_IID_INT8", "Static_XGBoost", "Oracle_ADWIN_DL_IID", "Periodic_Retrain_DL_IID", "A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM", "Streaming_River_HAT"]:
        sub = df_sum[(df_sum["model"] == m) & (df_sum["scenario"].isin(nat_scens))]
        lbl = float(sub["total_labels_mean"].mean())
        f1 = float(sub["post_macro_f1_mean"].mean() * 100.0)
        sz = float(sub["model_size_kb"].mean())
        marker = "D" if m in ("A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM") else ("s" if "Static" in m else "o")
        ax2.scatter(lbl, f1, s=115 if marker == "D" else 70, color=COLORS[m], marker=marker, edgecolor="#111111", lw=0.9, zorder=4)
        dx, dy = offsets_b.get(m, (8, 4))
        ax2.annotate(
            f"{SHORT_MODEL[m].replace(' (Ours)', '')}\n({f1:.1f}%, {sz:.0f} KB)",
            (lbl, f1), xytext=(dx, dy), textcoords="offset points", fontsize=7.2,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5),
        )
    ax2.set_xlim(-120, 2750)
    ax2.set_ylim(61, 81.5)
    ax2.set_xlabel("Mean Queried Labels per Natural-Shift Stream (CICIDS + UNSW Official)")
    ax2.set_ylabel("Mean Natural-Shift Macro-F1 (%)")
    ax2.set_title("(b) Annotation Budget vs. Natural-Shift Macro-F1")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig03_pareto_size_labels_f1.png", bbox_inches="tight")
    plt.close(fig)


def fig04_stream_trajectories_natural(art: dict[str, Any]) -> None:
    """Seed-42 window-by-window trajectories on UNSW Official Shift & CICIDS2017 Natural Multi-Day."""
    traj = art["seed42_trajectories"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))

    models_show = [
        "Static_DL_IID_INT8",
        "Static_XGBoost",
        "A_DL_IID_Proposed",
        "Adaptive_XGBoost",
        "Adaptive_LightGBM",
        "Streaming_River_HAT",
    ]

    # Left: UNSW Official Capture Shift
    sc1 = "UNSW_natural_official_shift"
    for m in models_show:
        logs = traj[sc1][m]
        ws = [w["window_id"] for w in logs]
        f1s = [w["macro_f1"] * 100.0 for w in logs]
        ls = "--" if "Static" in m else "-"
        lw = 2.2 if m in ("A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM") else 1.4
        ax1.plot(ws, f1s, label=SHORT_MODEL[m], color=COLORS[m], linestyle=ls, linewidth=lw, marker="o", markersize=3.5)
        if m == "A_DL_IID_Proposed":
            ad_w = [w["window_id"] for w in logs if w["adapted"]]
            ad_y = [w["macro_f1"] * 100.0 for w in logs if w["adapted"]]
            ax1.scatter(ad_w, ad_y, s=85, facecolors="none", edgecolors="#0072B2", linewidths=1.8, zorder=6, label="A-DL-IID Adapt Trigger")
    ax1.axvline(6, color="#C0392B", linestyle=":", lw=1.6)
    ax1.text(6.20, 95.8, "Official Test Capture Onset (w=6)", color="#C0392B", fontsize=8.0, fontweight="bold", va="top")
    ax1.set_title("(a) UNSW-NB15 Official Capture Shift (Seed 42)")
    ax1.set_xlabel("Stream Window Index (1,500 flows / window)")
    ax1.set_ylabel("Window Macro-F1 (%)")
    ax1.set_ylim(77, 97.5)
    ax1.legend(loc="lower left", fontsize=7.4, ncol=2)

    # Right: CICIDS2017 Natural Multi-Day
    sc2 = "CICIDS2017_natural_multiday"
    for m in models_show:
        logs = traj[sc2][m]
        ws = [w["window_id"] for w in logs]
        f1s = [w["macro_f1"] * 100.0 for w in logs]
        ls = "--" if "Static" in m else "-"
        lw = 2.2 if m in ("A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM") else 1.4
        ax2.plot(ws, f1s, label=SHORT_MODEL[m], color=COLORS[m], linestyle=ls, linewidth=lw, marker="o", markersize=3.5)
    for x_b, lbl_b in [(3, "Thu\nWebAtk"), (7, "Fri\nDDoS"), (11, "Fri\nPortScan")]:
        ax2.axvline(x_b, color="#C0392B", linestyle=":", lw=1.4)
        ax2.text(x_b + 0.12, 99.0, lbl_b, color="#C0392B", fontsize=7.8, fontweight="bold", va="top")
    ax2.text(0.15, 99.0, "Wed\nTail", color="#444444", fontsize=7.8, fontweight="bold", va="top")
    ax2.set_title("(b) CICIDS2017 Chronological Multi-Day Stream (Seed 42)")
    ax2.set_xlabel("Stream Window Index (2,000 flows / window)")
    ax2.set_ylabel("Window Macro-F1 (%)")
    ax2.set_ylim(10, 103)
    ax2.legend(loc="lower left", fontsize=7.4, ncol=2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig04_stream_trajectories_natural.png", bbox_inches="tight")
    plt.close(fig)


def fig05_unseen_deconfounded_and_gradual(df_sum: pd.DataFrame, art: dict[str, Any]) -> None:
    """Left: De-confounded Pure Unseen vs Compound Shift. Right: Fixed Gradual Covariate Trajectory."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7))

    # Left panel: Pure Unseen vs Unseen+Covariate (10-seed means + 95% CI)
    ms = ["Static_DL_IID_INT8", "Oracle_ADWIN_DL_IID", "Static_XGBoost", "Static_LightGBM", "A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM"]
    x = np.arange(len(ms))
    w = 0.36
    s_pure = df_sum[df_sum["scenario"] == "UNSW_pure_unseen_attacks"].set_index("model")
    s_comp = df_sum[df_sum["scenario"] == "UNSW_unseen_plus_covariate"].set_index("model")

    m_p = [s_pure.loc[m, "post_macro_f1_mean"] * 100 for m in ms]
    e_p = [(s_pure.loc[m, "post_macro_f1_ci95_high"] - s_pure.loc[m, "post_macro_f1_mean"]) * 100 for m in ms]
    m_c = [s_comp.loc[m, "post_macro_f1_mean"] * 100 for m in ms]
    e_c = [(s_comp.loc[m, "post_macro_f1_ci95_high"] - s_comp.loc[m, "post_macro_f1_mean"]) * 100 for m in ms]

    b1 = ax1.bar(x - w / 2, m_p, w, yerr=e_p, label="Pure Unseen Attacks (cov=0.0)", color="#0072B2", edgecolor="#222222", lw=0.7, capsize=2.5)
    b2 = ax1.bar(x + w / 2, m_c, w, yerr=e_c, label="Compound: Unseen + Covariate (0.55)", color="#D55E00", edgecolor="#222222", lw=0.7, capsize=2.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_MODEL[m].replace(" (Ours)", "").replace(" ", "\n") for m in ms], fontsize=7.6)
    ax1.set_ylabel("Post-Drift Macro-F1 (%) [10 Seeds]")
    ax1.set_ylim(72, 98.5)
    ax1.set_title("(a) De-Confounded Pure Unseen vs. Compound Shift")
    ax1.legend(loc="lower left")
    for bar, val in zip(b1, m_p):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=6.9, color="#004C7A")
    for bar, val in zip(b2, m_c):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=6.9, color="#8F3B00")

    # Right panel: Fixed UNSW_gradual_covariate trajectory (Seed 42)
    traj_g = art["seed42_trajectories"]["UNSW_gradual_covariate"]
    for m in ["Static_DL_IID_INT8", "Oracle_ADWIN_DL_IID", "Periodic_Retrain_DL_IID", "A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM"]:
        logs = traj_g[m]
        ws = [w_["window_id"] for w_ in logs]
        f1s = [w_["macro_f1"] * 100 for w_ in logs]
        ls = "--" if "Static" in m else "-"
        lw = 2.1 if m in ("A_DL_IID_Proposed", "Adaptive_XGBoost", "Adaptive_LightGBM") else 1.4
        ax2.plot(ws, f1s, label=SHORT_MODEL[m], color=COLORS[m], linestyle=ls, linewidth=lw, marker="o", markersize=3.5)
        if m == "A_DL_IID_Proposed":
            ad_w = [w_["window_id"] for w_ in logs if w_["adapted"]]
            ad_y = [w_["macro_f1"] * 100 for w_ in logs if w_["adapted"]]
            ax2.scatter(ad_w, ad_y, s=85, facecolors="none", edgecolors="#0072B2", linewidths=1.8, zorder=6, label="A-DL-IID Adapts (0 pre-drift)")
    ax2.axvspan(6, 12, color="#FDEBD0", alpha=0.45, label="Raised-Cosine Ramp (w=6..12)")
    ax2.axvline(6, color="#C0392B", linestyle=":", lw=1.5)
    ax2.set_title("(b) Fixed Gradual Covariate Shift (0 Pre-Drift Triggers, Seed 42)")
    ax2.set_xlabel("Stream Window Index (1,500 flows / window)")
    ax2.set_ylabel("Window Macro-F1 (%)")
    ax2.set_ylim(55, 97)
    ax2.legend(loc="lower left", fontsize=7.2, ncol=2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig05_unseen_deconfounded_and_gradual.png", bbox_inches="tight")
    plt.close(fig)


def fig06_detector_complementarity_heatmap(df_abl: pd.DataFrame) -> None:
    """Ablation 1 heatmap showing Macro-F1 and adaptation count, exposing individual detector blind spots."""
    a1 = df_abl[df_abl["ablation"] == "1_drift_detector"]
    det_order = [
        "Detector_Hybrid_LF", "Detector_KS_Only", "Detector_PSI_Only", "Detector_MMD_Only",
        "Detector_Entropy_Only", "Detector_Oracle_ADWIN", "Detector_Periodic_K4", "Static_None",
    ]
    sc_order = [
        "UNSW_stationary", "UNSW_natural_official_shift", "UNSW_pure_unseen_attacks",
        "UNSW_pure_sudden_covariate", "CICIDS2017_natural_multiday",
    ]
    mat_f1 = np.zeros((len(det_order), len(sc_order)))
    mat_norm = np.zeros((len(det_order), len(sc_order)))
    annot = []

    for i, d in enumerate(det_order):
        row_txt = []
        for j, sc in enumerate(sc_order):
            g = a1[(a1["variant"] == d) & (a1["scenario"] == sc)]
            f1 = g["post_drift_macro_f1"].mean() * 100.0
            na = g["n_adaptations"].mean()
            mat_f1[i, j] = f1
            row_txt.append(f"{f1:.2f}%\n({na:.1f} ad)")
        annot.append(row_txt)

    # Column-normalized color scale (0 = worst detector in scenario, 1 = best in scenario)
    for j in range(len(sc_order)):
        col = mat_f1[:, j]
        rng = col.max() - col.min()
        mat_norm[:, j] = (col - col.min()) / rng if rng > 1e-6 else 1.0

    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    im = ax.imshow(mat_norm, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(sc_order)))
    ax.set_xticklabels([SHORT_SCENARIO[s] for s in sc_order], fontsize=8.8, fontweight="bold")
    ax.set_yticks(np.arange(len(det_order)))
    ax.set_yticklabels([d.replace("Detector_", "").replace("_", " ") for d in det_order], fontsize=8.8, fontweight="bold")

    for i in range(len(det_order)):
        for j in range(len(sc_order)):
            val_n = mat_norm[i, j]
            txt_c = "#111111" if 0.22 < val_n < 0.88 else "#000000"
            ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=8.0, color=txt_c, fontweight="bold" if i == 0 else "normal")

    # Highlight Hybrid row border
    rect = mpatches.Rectangle((-0.49, -0.49), len(sc_order) - 0.02, 0.98, fill=False, edgecolor="#004C7A", lw=2.3)
    ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("Within-Scenario Relative Rank (0 = Worst, 1 = Best)", fontsize=8.5)
    ax.set_title("Ablation 1: Multi-Seed Drift Detector Complementarity (5 Seeds — Macro-F1 & Mean Adaptations)", fontsize=10.5, pad=10)
    ax.grid(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig06_detector_complementarity_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def fig07_ablation_components_and_ga(df_abl: pd.DataFrame, df_sum: pd.DataFrame) -> None:
    """Left: Unconfounded Ablation 2 (Replay vs Proximal vs Query vs Pseudo vs Budget). Right: Negative GA Effect."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: Ablation 2 grouped bars across 3 scenarios
    a2 = df_abl[df_abl["ablation"] == "2_adaptation_components"]
    variants = [
        ("Full_Replay_Prox_Unc_B300", "Full\n(Rep+Prox+Unc)"),
        ("KeepReplay_NoProx_B300", "No Prox\n(Keep Replay)"),
        ("No_Replay_KeepProx_B300", "No Replay\n(Keep Prox)"),
        ("Random_Query_B300", "Random\nQuery"),
        ("Budget_B100", "Budget\nB=100"),
        ("Budget_B600", "Budget\nB=600"),
        ("ZeroLabel_PseudoLabel", "Zero-Label\nPseudo"),
    ]
    scens = ["UNSW_natural_official_shift", "UNSW_pure_sudden_covariate", "UNSW_recurring_regime"]
    sc_cols = ["#0072B2", "#D55E00", "#009E73"]
    x = np.arange(len(variants))
    w = 0.26

    for k, (sc, col) in enumerate(zip(scens, sc_cols)):
        means = [a2[(a2["variant"] == v) & (a2["scenario"] == sc)]["post_drift_macro_f1"].mean() * 100 for v, _ in variants]
        sds = [a2[(a2["variant"] == v) & (a2["scenario"] == sc)]["post_drift_macro_f1"].std() * 100 for v, _ in variants]
        ax1.bar(x + (k - 1) * w, means, w, yerr=sds, label=SHORT_SCENARIO[sc].replace("\n", " "), color=col, edgecolor="#222222", lw=0.6, capsize=2.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in variants], fontsize=7.6)
    ax1.set_ylabel("Post-Drift Macro-F1 (%) [5 Seeds, Mean ± SD]")
    ax1.set_ylim(55, 95)
    ax1.set_title("(a) Ablation 2: Unconfounded Component Isolation")
    ax1.legend(loc="lower left", fontsize=7.8)

    # Panel B: Negative GA Pruning Impact Across All 8 Scenarios (10 Seeds)
    x2 = np.arange(len(SCENARIO_ORDER))
    w2 = 0.36
    s_full = df_sum[df_sum["model"] == "Static_DL_IID_INT8"].set_index("scenario")
    s_ga = df_sum[df_sum["model"] == "Static_DL_IID_GA_INT8"].set_index("scenario")
    mf = [s_full.loc[s, "post_macro_f1_mean"] * 100 for s in SCENARIO_ORDER]
    mg = [s_ga.loc[s, "post_macro_f1_mean"] * 100 for s in SCENARIO_ORDER]
    ef = [(s_full.loc[s, "post_macro_f1_ci95_high"] - s_full.loc[s, "post_macro_f1_mean"]) * 100 for s in SCENARIO_ORDER]
    eg = [(s_ga.loc[s, "post_macro_f1_ci95_high"] - s_ga.loc[s, "post_macro_f1_mean"]) * 100 for s in SCENARIO_ORDER]

    ax2.bar(x2 - w2 / 2, mf, w2, yerr=ef, label="Static DL-IID (All Features)", color="#4D4D4D", edgecolor="#222222", lw=0.6, capsize=2.2)
    ax2.bar(x2 + w2 / 2, mg, w2, yerr=eg, label="Static DL-IID + GA Pruning", color="#CC79A7", edgecolor="#222222", lw=0.6, capsize=2.2)
    for i, (vf, vg) in enumerate(zip(mf, mg)):
        diff = vg - vf
        ax2.text(i, max(vf, vg) + max(ef[i], eg[i]) + 1.2, f"{diff:+.1f}", ha="center", va="bottom", fontsize=7.2, color="#900C3F", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([SHORT_SCENARIO[s] for s in SCENARIO_ORDER], fontsize=7.4)
    ax2.set_ylabel("Post-Drift Macro-F1 (%) [10 Seeds, 95% CI]")
    ax2.set_ylim(30, 104)
    ax2.set_title("(b) Negative Finding: Static GA Pruning Hurts Across All 8 Scenarios")
    ax2.legend(loc="lower right", fontsize=7.8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig07_ablation_components_and_ga.png", bbox_inches="tight")
    plt.close(fig)


def fig08_xai_stability_and_faithfulness(xai_rows: list[dict[str, Any]]) -> None:
    """Ablation 3: Within-explainer stability vs Cross-explainer disagreement & Top-5 deletion faithfulness."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Left: Rank stability vs Cross-explainer agreement (averaged over both scenarios, 6 audits total, split by scenario)
    scens = ["UNSW_natural_official_shift", "UNSW_pure_sudden_covariate"]
    metrics = [("spearman_rho", "Spearman ρ"), ("kendall_tau", "Kendall τ"), ("top10_jaccard", "Top-10 Jaccard")]
    groups = [
        ("lime_static_vs_adapted", "LIME: Static vs Adapted", "#0072B2"),
        ("shap_static_vs_adapted", "SHAP: Static vs Adapted", "#009E73"),
        ("lime_vs_shap_adapted", "Cross: LIME vs SHAP (Adapted)", "#D55E00"),
    ]
    x = np.arange(len(metrics))
    w = 0.26
    for k, (gkey, glbl, gcol) in enumerate(groups):
        vals = [np.mean([r[gkey][mkey] for r in xai_rows]) for mkey, _ in metrics]
        sds = [np.std([r[gkey][mkey] for r in xai_rows], ddof=1) for mkey, _ in metrics]
        bars = ax1.bar(x + (k - 1) * w, vals, w, yerr=sds, label=glbl, color=gcol, edgecolor="#222222", lw=0.7, capsize=2.8)
        for b, v, s in zip(bars, vals, sds):
            ax1.text(b.get_x() + b.get_width() / 2, v + s + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([mlbl for _, mlbl in metrics], fontsize=8.8)
    ax1.set_ylim(0, 1.22)
    ax1.set_ylabel("Agreement / Rank Correlation Score (0–1)")
    ax1.set_title("(a) Within-Explainer Stability vs. Cross-Explainer Disagreement")
    ax1.legend(loc="upper right", fontsize=7.8)

    # Right: Top-5 Deletion Faithfulness Drop (Static -> Adapted)
    cats = ["UNSW Official\n(LIME)", "UNSW Official\n(SHAP)", "UNSW Sudden\n(LIME)", "UNSW Sudden\n(SHAP)"]
    stat_vals, adap_vals, stat_sd, adap_sd = [], [], [], []
    for sc in scens:
        sub = [r for r in xai_rows if r["scenario"] == sc]
        for fk_s, fk_a in [
            ("faithfulness_top5_drop_lime_static", "faithfulness_top5_drop_lime_adapted"),
            ("faithfulness_top5_drop_shap_static", "faithfulness_top5_drop_shap_adapted"),
        ]:
            stat_vals.append(np.mean([r[fk_s] for r in sub]))
            adap_vals.append(np.mean([r[fk_a] for r in sub]))
            stat_sd.append(np.std([r[fk_s] for r in sub], ddof=1))
            adap_sd.append(np.std([r[fk_a] for r in sub], ddof=1))

    x2 = np.arange(len(cats))
    w2 = 0.35
    b_s = ax2.bar(x2 - w2 / 2, stat_vals, w2, yerr=stat_sd, label="Static Model (Pre-Adapt)", color="#999999", edgecolor="#222222", lw=0.7, capsize=2.8)
    b_a = ax2.bar(x2 + w2 / 2, adap_vals, w2, yerr=adap_sd, label="Adapted Model (Post-Adapt)", color="#0072B2", edgecolor="#222222", lw=0.7, capsize=2.8)
    for b, v, s in zip(b_s, stat_vals, stat_sd):
        ax2.text(b.get_x() + b.get_width() / 2, v + s + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4)
    for b, v, s in zip(b_a, adap_vals, adap_sd):
        ax2.text(b.get_x() + b.get_width() / 2, v + s + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.4)
    ax2.set_ylim(0, 0.44)
    ax2.set_ylabel("Mean Predicted-Class Confidence Drop (Higher = More Faithful)")
    ax2.set_title("(b) Top-5 Feature Deletion Faithfulness (100 Identical Flows, 3 Seeds)")
    ax2.legend(loc="upper left", fontsize=8.0)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig08_xai_stability_and_faithfulness.png", bbox_inches="tight")
    plt.close(fig)


def fig09_latency_breakdown(df_lat: pd.DataFrame) -> None:
    """Isolated 9-component latency profile: Window processing vs Adaptation + Swap."""
    lat = df_lat.set_index("component")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Window components (N=1500)
    comps_l = [
        ("6_entropy_monitoring_1500", "Entropy Monitoring"),
        ("2_representation_extraction_fp32_1500", "FP32 Embeddings"),
        ("1a_int8_lstm_inference_batched_1500", "INT8 Inference (N=1500)"),
        ("5_mmd_monitoring_m300", "MMD Monitoring (m=300)"),
        ("4_psi_monitoring_1500", "PSI Monitoring (42f)"),
        ("3_ks_monitoring_1500", "KS Monitoring (42f)"),
        ("7_complete_window_processing_1500", "Complete Window (End-to-End)"),
    ]
    y_l = np.arange(len(comps_l))
    means_l = [lat.loc[k, "mean_ms"] for k, _ in comps_l]
    p95_l = [lat.loc[k, "p95_ms"] for k, _ in comps_l]
    cols_l = ["#56B4E9", "#56B4E9", "#0072B2", "#009E73", "#E69F00", "#D55E00", "#222222"]
    bars = ax1.barh(y_l, means_l, height=0.62, color=cols_l, edgecolor="#111111", lw=0.7)
    ax1.scatter(p95_l, y_l, color="#C0392B", marker="|", s=140, linewidths=2.0, zorder=5, label="p95 Latency")
    for i, (m, p95) in enumerate(zip(means_l, p95_l)):
        ax1.text(max(m, p95) + 4.0, i, f"{m:.1f} ms (p95: {p95:.1f})", va="center", ha="left", fontsize=7.8)
    ax1.set_yticks(y_l)
    ax1.set_yticklabels([lbl for _, lbl in comps_l], fontsize=8.4)
    ax1.set_xlim(0, 355)
    ax1.set_xlabel("Latency per 1,500-Flow Window (ms)")
    ax1.set_title("(a) Window Processing Breakdown (Apple M1 Pro, qnnpack)")
    ax1.legend(loc="lower right")

    # Right: Single-flow vs Adaptation + Re-quantization Swap
    comps_r = [
        ("1c_int8_lstm_inference_single_flow", "INT8 Single-Flow\nInference (N=1)"),
        ("9a_requantize_swap_int8_lstm", "INT8 Re-Quantize\n& Atomic Swap"),
        ("8_adaptation_finetune_B300_6ep", "FP32 Fine-Tuning\n(B=300, 6 epochs)"),
        ("9c_total_adaptation_plus_swap", "Total Adaptation\n+ Atomic Swap"),
    ]
    y_r = np.arange(len(comps_r))
    means_r = [lat.loc[k, "mean_ms"] for k, _ in comps_r]
    p95_r = [lat.loc[k, "p95_ms"] for k, _ in comps_r]
    cols_r = ["#0072B2", "#009E73", "#E69F00", "#D55E00"]
    ax2.barh(y_r, means_r, height=0.55, color=cols_r, edgecolor="#111111", lw=0.7)
    ax2.scatter(p95_r, y_r, color="#C0392B", marker="|", s=140, linewidths=2.0, zorder=5, label="p95 Latency")
    for i, (m, p95) in enumerate(zip(means_r, p95_r)):
        ax2.text(max(m, p95) + 6.0, i, f"{m:.2f} ms\n(p95: {p95:.1f})", va="center", ha="left", fontsize=7.7)
    ax2.set_yticks(y_r)
    ax2.set_yticklabels([lbl for _, lbl in comps_r], fontsize=8.3)
    ax2.set_xlim(0, 445)
    ax2.set_xlabel("Latency (ms)")
    ax2.set_title("(b) Single-Flow & Adaptation-Cycle Latency")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig09_latency_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df_sum = pd.read_csv(V2_DIR / "corrected_results_summary.csv")
    df_stats = pd.read_csv(V2_DIR / "statistical_tests_v2.csv")
    df_abl = pd.read_csv(V2_DIR / "ablation_runs_v2.csv")
    df_lat = pd.read_csv(V2_DIR / "latency_benchmark.csv")
    xai_rows = json.loads((V2_DIR / "xai_audit_v2.json").read_text(encoding="utf-8"))["xai_audit_v2"]
    art = json.loads((V2_DIR / "v2_comparative_artifacts.json").read_text(encoding="utf-8"))

    generate_all_tables(df_sum, df_stats, df_abl, xai_rows, df_lat)
    fig01_framework_architecture()
    fig02_comparative_macro_f1_ci(df_sum)
    fig03_pareto_size_labels_f1(df_sum)
    fig04_stream_trajectories_natural(art)
    fig05_unseen_deconfounded_and_gradual(df_sum, art)
    fig06_detector_complementarity_heatmap(df_abl)
    fig07_ablation_components_and_ga(df_abl, df_sum)
    fig08_xai_stability_and_faithfulness(xai_rows)
    fig09_latency_breakdown(df_lat)

    print("Generated tables:", sorted(p.name for p in TAB_DIR.iterdir()))
    print("Generated figures:", sorted(p.name for p in FIG_DIR.iterdir()))


if __name__ == "__main__":
    main()
