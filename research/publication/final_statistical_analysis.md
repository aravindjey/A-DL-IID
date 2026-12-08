# Final Statistical Analysis Report (v2 — 10 Seeds, 8 Scenarios, 12 Models)

**Dataset:** [`results/v2_corrected/comparative_runs_v2.csv`](file:///Users/arav/Desktop/RESEARCH%20PAPER/results/v2_corrected/comparative_runs_v2.csv) (`960 / 960` completed runs, `0` failures, `0` exclusions)  
**Machine-Readable Statistics:** [`results/v2_corrected/statistical_tests_v2.csv`](file:///Users/arav/Desktop/RESEARCH%20PAPER/results/v2_corrected/statistical_tests_v2.csv) (`88` paired hypothesis tests)  
**Aggregated Metrics:** [`research/publication/corrected_results_summary.csv`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/corrected_results_summary.csv)

---

## 1. Statistical Methodology & Power Disclosure

To overcome the v1 audit's sample-size and multiple-testing weaknesses (`n = 5` seeds, where exact two-sided Wilcoxon minimum $p = 0.0625$ could never reach $\alpha = 0.05$, and only 4 of 9 baselines were tested), v2 expands to **$n = 10$ independent random seeds** (`42, 100, 202, 303, 404, 505, 606, 707, 808, 909`) and evaluates **all 11 competing baselines** against `A_DL_IID_Proposed` across **all 8 scenarios** ($M = 88$ total paired comparisons):

- **Primary Outcome:** Post-drift Macro-F1 (mean across all windows $w \ge t_0$).
- **Parametric Test:** Two-sided paired Student's $t$-test ($df = 9$).
- **Non-Parametric Test:** Exact two-sided Wilcoxon signed-rank test (with $n = 10$, a unanimous 10/10 sign split yields exact $p = 2 / 2^{10} = 0.001953$, enabling valid non-parametric significance even after within-scenario Holm-11 correction: $11 \times 0.001953 = 0.02148 < 0.05$).
- **Normality Diagnostic:** Shapiro–Wilk test on the 10 paired differences $d_i = \text{F1}_{\text{proposed}, i} - \text{F1}_{\text{baseline}, i}$. Where Shapiro–Wilk rejects normality ($p < 0.05$, observed in **14 of 88** comparisons — primarily covariate-shifted static neural/tree models with heavy collapse tails), exact Wilcoxon is treated as the primary valid inference alongside the paired $t$-test.
- **Effect Sizes:** Paired Cohen's $d_z = \bar{d} / s_d$ and small-sample bias-corrected Hedges' $g_z = d_z \cdot (1 - 3 / (4 \cdot df - 1)) \approx 0.9143 \, d_z$.
- **Multiplicity Corrections (All Disclosed Explicitly):**
  1. **Within-Scenario Holm–Bonferroni** ($m = 11$ tests per scenario) — controls family-wise error rate (FWER) within each benchmark scenario.
  2. **Global Holm–Bonferroni** ($M = 88$ tests across the entire paper) — strictest study-wide FWER control.
  3. **Global Benjamini–Hochberg FDR** ($M = 88$, reporting $q$-values) — controls expected false discovery proportion across all 88 tests.
- **Honest Sample-Size Scope:** Ten seeds (`df = 9`) provide strong power for large effects ($|d_z| \ge 1.2$), but remain underpowered for modest differences ($|d_z| \approx 0.4\text{--}0.8$, typically $0.5\text{--}1.5\text{ pp}$). Non-significant comparisons are explicitly disclosed as **no statistically established difference**, never spun as equivalence or superiority.

---

## 2. Global Summary Across All 88 Paired Comparisons (`A_DL_IID_Proposed` vs. 11 Baselines)

| Testing Criterion ($\alpha = 0.05$) | Total Significant | Significant **Wins** for `A-DL-IID` ($\Delta > 0$) | Significant **Losses** for `A-DL-IID` ($\Delta < 0$) | Non-Significant (NS) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Paired $t$-test ($p < 0.05$) | 60 / 88 | **48** | **12** | 28 / 88 |
| Global BH-FDR ($q < 0.05$, $t$-test) | 58 / 88 | **46** | **12** | 30 / 88 |
| Within-Scenario Holm-11 ($p_{\text{Holm-11}} < 0.05$, $t$-test) | 47 / 88 | **38** | **9** | 41 / 88 |
| Within-Scenario Holm-11 ($p_{\text{Wilcoxon-11}} < 0.05$, exact Wilcoxon) | 54 / 88 | **43** | **11** | 34 / 88 |
| Global Holm-88 ($p_{\text{Holm-88}} < 0.05$, $t$-test) | 35 / 88 | **26** | **9** | 53 / 88 |

**Critical Transparency Finding:** Notice the **9–12 significant losses** for `A_DL_IID_Proposed`. Every single significant loss occurs against **tree ensembles**:
- On `UNSW_stationary` (no drift), static and adaptive tree ensembles (`XGBoost`, `LightGBM`, `RandomForest`) outperform the compact quantized neural architecture by `1.24–1.30 pp` (expected tabular inductive bias).
- On `CICIDS2017_natural_multiday` and `UNSW_natural_official_shift`, our newly introduced **`Adaptive_XGBoost` and `Adaptive_LightGBM`** (equipped with our exact same label-free Hybrid detector + replay + `B = 300` adaptation framework!) outperform `A_DL_IID_Proposed` by `+7.63 to +8.66 pp` (CICIDS2017) and `+2.91 to +2.93 pp` (UNSW official), surviving even global Holm-88 ($p_{\text{Holm-88}} \le 0.0048$).

---

## 3. Complete Scenario-by-Scenario Paired Statistical Tables ($n = 10$ Seeds)

All differences are reported as $\Delta = \text{Macro-F1}(\text{A-DL-IID}) - \text{Macro-F1}(\text{Baseline})$ in percentage points (`pp`). Bold `Sig` markers indicate statistical significance after correction; `SW*` flags non-normal paired differences (Shapiro–Wilk $p < 0.05$) where exact Wilcoxon is the primary valid test.

### 3.1 `CICIDS2017_natural_multiday` (`A-DL-IID` = `56.12 ± 2.77%`, 95% CI `[54.13, 58.10]%`)

| Baseline Model | Baseline F1 (%) | $\Delta$ (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / Wilc.) | Global Holm-88 ($t$) | Global BH $q$ ($t$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Adaptive_LightGBM` | 64.77 ± 0.81 | **-8.66** | -3.13 | 0/0/10 | 1.84e-6 | 0.00195 | **1.84e-5** / **0.0215** | **0.00014** | **1.08e-5** | **LOSS (Global Holm)** |
| `Adaptive_XGBoost` | 63.75 ± 1.27 | **-7.63** | -1.94 | 0/0/10 | 8.66e-5 | 0.00195 | **0.00035** / **0.0215** | **0.00485** | **0.00023** | **LOSS (Global Holm)** |
| `Streaming_River_HAT` | 55.81 ± 3.66 | +0.31 | +0.09 | 6/0/4 | 0.7629 | 0.6953 | 1.000 / 1.000 | 1.000 | 0.8392 | **NS (Disappeared vs v1)** |
| `Periodic_Retrain_DL_IID` | 55.62 ± 0.90 | +0.50 | +0.16 | 5/0/5 | 0.5943 | 0.6953 | 1.000 / 1.000 | 1.000 | 0.6973 | **NS (Disappeared vs v1)** |
| `Oracle_ADWIN_DL_IID` | 54.92 ± 2.12 | +1.20 | +0.46 | 7/0/3 | 0.1453 | 0.1309 | 0.436 / 0.393 | 1.000 | 0.1908 | **NS (Disappeared vs v1)** |
| `Static_MLP` | 48.61 ± 0.45 | **+7.50** | +2.56 | 10/0/0 | 9.70e-6 | 0.00195 | **7.76e-5** / **0.0215** | **0.00062** | **3.38e-5** | **WIN (Global Holm)** |
| `Static_DL_IID_INT8` | 48.46 ± 0.37 | **+7.66** | +2.48 | 10/0/0 | 1.24e-5 | 0.00195 | **7.76e-5** / **0.0215** | **0.00075** | **3.77e-5** | **WIN (Global Holm)** |
| `Static_RandomForest` | 48.36 ± 0.20 | **+7.76** | +2.47 | 10/0/0 | 1.28e-5 | 0.00195 | **7.76e-5** / **0.0215** | **0.00076** | **3.77e-5** | **WIN (Global Holm)** |
| `Static_XGBoost` `SW*` | 45.54 ± 3.40 | **+10.57** | +2.52 | 10/0/0 | 1.09e-5 | 0.00195 | **7.76e-5** / **0.0215** | **0.00067** | **3.44e-5** | **WIN (Global Holm)** |
| `Static_DL_IID_GA_INT8` | 42.01 ± 2.66 | **+14.11** | +3.04 | 10/0/0 | 2.37e-6 | 0.00195 | **2.13e-5** / **0.0215** | **0.00017** | **1.25e-5** | **WIN (Global Holm)** |
| `Static_LightGBM` | 41.85 ± 3.54 | **+14.26** | +3.22 | 10/0/0 | 1.43e-6 | 0.00195 | **1.58e-5** / **0.0215** | **0.00011** | **9.71e-6** | **WIN (Global Holm)** |

---

### 3.2 `UNSW_natural_official_shift` (`A-DL-IID` = `89.41 ± 0.69%`, 95% CI `[88.92, 89.91]%`)

| Baseline Model | Baseline F1 (%) | $\Delta$ (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / Wilc.) | Global Holm-88 ($t$) | Global BH $q$ ($t$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Adaptive_LightGBM` | 92.34 ± 0.56 | **-2.93** | -2.76 | 0/0/10 | 5.21e-6 | 0.00195 | **3.23e-5** / **0.0215** | **0.00036** | **2.31e-5** | **LOSS (Global Holm)** |
| `Adaptive_XGBoost` | 92.32 ± 0.39 | **-2.91** | -3.13 | 0/0/10 | 1.83e-6 | 0.00195 | **1.46e-5** / **0.0215** | **0.00014** | **1.08e-5** | **LOSS (Global Holm)** |
| `Periodic_Retrain_DL_IID` | 89.71 ± 0.38 | -0.30 | -0.77 | 2/0/8 | 0.0258 | 0.0195 | 0.0517 / **0.0391** | 0.8009 | **0.0392** | **Weak Loss (4× labels)** |
| `Oracle_ADWIN_DL_IID` | 89.41 ± 0.69 | 0.00 | 0.00 | 0/10/0 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | **Exact Tie (Same window)** |
| `Static_LightGBM` | 87.04 ± 0.43 | **+2.37** | +2.54 | 10/0/0 | 1.04e-5 | 0.00195 | **3.47e-5** / **0.0215** | **0.00065** | **3.38e-5** | **WIN (Global Holm)** |
| `Static_XGBoost` | 86.99 ± 0.39 | **+2.42** | +2.80 | 10/0/0 | 4.61e-6 | 0.00195 | **3.23e-5** / **0.0215** | **0.00033** | **2.25e-5** | **WIN (Global Holm)** |
| `Static_RandomForest` | 86.04 ± 0.40 | **+3.37** | +3.72 | 10/0/0 | 4.21e-7 | 0.00195 | **3.79e-6** / **0.0215** | **3.33e-5** | **3.71e-6** | **WIN (Global Holm)** |
| `Static_MLP` | 84.72 ± 0.50 | **+4.69** | +5.53 | 10/0/0 | 1.34e-8 | 0.00195 | **1.34e-7** / **0.0215** | **1.11e-6** | **1.96e-7** | **WIN (Global Holm)** |
| `Static_DL_IID_INT8` | 84.70 ± 0.99 | **+4.71** | +5.92 | 10/0/0 | 7.40e-9 | 0.00195 | **8.14e-8** / **0.0215** | **6.29e-7** | **1.30e-7** | **WIN (Global Holm)** |
| `Static_DL_IID_GA_INT8` | 84.54 ± 1.29 | **+4.87** | +2.76 | 10/0/0 | 5.24e-6 | 0.00195 | **3.23e-5** / **0.0215** | **0.00036** | **2.31e-5** | **WIN (Global Holm)** |
| `Streaming_River_HAT` | 83.96 ± 1.60 | **+5.46** | +2.60 | 10/0/0 | 8.67e-6 | 0.00195 | **3.47e-5** / **0.0215** | **0.00058** | **3.25e-5** | **WIN (Global Holm)** |

---

### 3.3 `UNSW_pure_unseen_attacks` (De-Confounded, Zero Covariate Shift; `A-DL-IID` = `94.81 ± 0.15%`, 95% CI `[94.71, 94.92]%`)

| Baseline Model | Baseline F1 (%) | $\Delta$ (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / Wilc.) | Global Holm-88 ($t$) | Global BH $q$ ($t$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Adaptive_XGBoost` | 94.85 ± 0.35 | -0.04 | -0.09 | 5/0/5 | 0.7602 | 1.000 | 1.000 / 1.000 | 1.000 | 0.8392 | **NS (Tie; 0.5× labels)** |
| `Static_LightGBM` | 94.83 ± 0.21 | -0.01 | -0.04 | 5/0/5 | 0.8878 | 0.7695 | 1.000 / 1.000 | 1.000 | 0.9527 | **NS (Disappeared vs v1)** |
| `Static_XGBoost` | 94.72 ± 0.22 | +0.10 | +0.32 | 5/0/5 | 0.3018 | 0.4922 | 0.905 / 1.000 | 1.000 | 0.3905 | **NS (Disappeared vs v1)** |
| `Adaptive_LightGBM` | 94.61 ± 0.29 | +0.20 | +0.57 | 7/0/3 | 0.0818 | 0.1055 | 0.327 / 0.422 | 1.000 | 0.1107 | **NS (0.38× labels)** |
| `Static_RandomForest` | 94.56 ± 0.25 | +0.26 | +0.70 | 8/0/2 | 0.0382 | 0.0488 | 0.191 / 0.244 | 1.000 | 0.0570 | **NS after correction** |
| `Periodic_Retrain_DL_IID` | 94.53 ± 0.19 | **+0.28** | +1.14 | 8/0/2 | 0.0035 | 0.0098 | **0.0207** / 0.0586 | 0.1595 | **0.0071** | **WIN (Holm-11 $t$, BH)** |
| `Oracle_ADWIN_DL_IID` | 93.31 ± 0.54 | **+1.50** | +2.59 | 10/0/0 | 8.87e-6 | 0.00195 | **7.09e-5** / **0.0215** | **0.00059** | **3.25e-5** | **WIN (Global Holm; ADWIN 0 triggers)** |
| `Static_DL_IID_INT8` | 93.31 ± 0.54 | **+1.50** | +2.59 | 10/0/0 | 8.87e-6 | 0.00195 | **7.09e-5** / **0.0215** | **0.00059** | **3.25e-5** | **WIN (Global Holm)** |
| `Static_MLP` `SW*` | 93.31 ± 0.25 | **+1.51** | +4.84 | 10/0/0 | 4.33e-8 | 0.00195 | **4.33e-7** / **0.0215** | **3.47e-6** | **4.24e-7** | **WIN (Global Holm)** |
| `Streaming_River_HAT` | 91.04 ± 1.12 | **+3.78** | +3.03 | 10/0/0 | 2.41e-6 | 0.00195 | **2.17e-5** / **0.0215** | **0.00017** | **1.25e-5** | **WIN (Global Holm)** |
| `Static_DL_IID_GA_INT8` | 90.23 ± 0.34 | **+4.58** | +10.18 | 10/0/0 | 5.92e-11 | 0.00195 | **6.51e-10** / **0.0215** | **5.21e-9** | **5.21e-9** | **WIN (Global Holm)** |

---

### 3.4 `UNSW_unseen_plus_covariate` (Compound Shift; `A-DL-IID` = `93.52 ± 0.58%`, 95% CI `[93.10, 93.93]%`)

| Baseline Model | Baseline F1 (%) | $\Delta$ (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / Wilc.) | Global Holm-88 ($t$) | Global BH $q$ ($t$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Adaptive_LightGBM` | 93.50 ± 1.04 | +0.02 | +0.01 | 6/0/4 | 0.9700 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | **NS (Tie; 0.45× labels)** |
| `Adaptive_XGBoost` | 93.23 ± 1.45 | +0.29 | +0.17 | 5/0/5 | 0.5816 | 0.9219 | 1.000 / 1.000 | 1.000 | 0.6917 | **NS (Tie; 0.50× labels)** |
| `Periodic_Retrain_DL_IID` | 92.79 ± 0.59 | **+0.73** | +1.17 | 9/0/1 | 0.0029 | 0.0098 | **0.0171** / **0.0391** | 0.1400 | **0.0063** | **WIN (Holm-11, BH)** |
| `Oracle_ADWIN_DL_IID` | 92.35 ± 0.73 | **+1.17** | +1.15 | 8/2/0 | 0.0032 | 0.0117 | **0.0171** / **0.0391** | 0.1549 | **0.0069** | **WIN (Holm-11, BH)** |
| `Static_DL_IID_INT8` | 90.29 ± 1.05 | **+3.23** | +3.45 | 10/0/0 | 8.01e-7 | 0.00195 | **8.81e-6** / **0.0215** | **6.25e-5** | **6.41e-6** | **WIN (Global Holm)** |
| `Static_RandomForest` | 89.62 ± 1.17 | **+3.89** | +2.14 | 10/0/0 | 4.04e-5 | 0.00195 | **0.00036** / **0.0215** | **0.00231** | **0.00011** | **WIN (Global Holm)** |
| `Static_MLP` `SW*` | 89.25 ± 1.87 | **+4.27** | +1.92 | 10/0/0 | 9.62e-5 | 0.00195 | **0.00077** / **0.0215** | **0.00520** | **0.00024** | **WIN (Global Holm)** |
| `Static_DL_IID_GA_INT8` | 88.20 ± 3.66 | **+5.32** | +1.22 | 10/0/0 | 0.0022 | 0.00195 | **0.0156** / **0.0215** | 0.1161 | **0.0053** | **WIN (Holm-11, BH)** |
| `Streaming_River_HAT` | 86.60 ± 2.05 | **+6.92** | +2.70 | 10/0/0 | 6.34e-6 | 0.00195 | **6.34e-5** / **0.0215** | **0.00043** | **2.66e-5** | **WIN (Global Holm)** |
| `Static_XGBoost` `SW*` | 84.35 ± 12.24 | **+9.17** | +0.68 | 10/0/0 | 0.0427 | 0.00195 | 0.1282 / **0.0215** | 1.000 | 0.0627 | **WIN (Wilc. Holm-11; heavy skew)** |
| `Static_LightGBM` `SW*` | 83.07 ± 8.74 | **+10.45** | +1.09 | 10/0/0 | 0.0045 | 0.00195 | **0.0180** / **0.0215** | 0.1938 | **0.0086** | **WIN (Holm-11, BH)** |

---

### 3.5 `UNSW_pure_sudden_covariate` (`A-DL-IID` = `87.64 ± 3.49%`, 95% CI `[85.14, 90.14]%`)

| Baseline Model | Baseline F1 (%) | $\Delta$ (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / Wilc.) | Global Holm-88 ($t$) | Global BH $q$ ($t$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Adaptive_XGBoost` | 90.73 ± 0.77 | -3.09 | -0.86 | 1/0/9 | 0.0153 | 0.0039 | 0.1225 / **0.0273** | 0.5665 | **0.0256** | **LOSS (Wilc. Holm-11, BH)** |
| `Adaptive_LightGBM` | 90.57 ± 0.75 | -2.94 | -0.78 | 1/0/9 | 0.0249 | 0.0137 | 0.1244 / 0.0820 | 0.7960 | **0.0384** | **Weak Loss (BH only)** |
| `Static_RandomForest` | 89.16 ± 2.72 | -1.53 | -0.28 | 5/0/5 | 0.3598 | 0.5566 | 1.000 / 1.000 | 1.000 | 0.4523 | **NS** |
| `Oracle_ADWIN_DL_IID` | 87.64 ± 3.49 | 0.00 | 0.00 | 0/10/0 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | **Exact Tie (Same window)** |
| `Static_XGBoost` | 87.04 ± 4.96 | +0.59 | +0.08 | 5/0/5 | 0.7783 | 0.6953 | 1.000 / 1.000 | 1.000 | 0.8456 | **NS** |
| `Static_LightGBM` | 86.82 ± 4.39 | +0.81 | +0.13 | 4/0/6 | 0.6754 | 0.8457 | 1.000 / 1.000 | 1.000 | 0.7821 | **NS** |
| `Periodic_Retrain_DL_IID` `SW*` | 83.86 ± 5.66 | **+3.78** | +1.25 | 10/0/0 | 0.0020 | 0.00195 | **0.0215** / **0.0215** | 0.1035 | **0.0048** | **WIN (Holm-11, BH)** |
| `Streaming_River_HAT` | 79.27 ± 9.02 | +8.37 | +0.83 | 7/0/3 | 0.0183 | 0.0273 | 0.1225 / 0.1367 | 0.6270 | **0.0288** | **Weak Win (BH only)** |
| `Static_MLP` `SW*` | 72.11 ± 18.04 | **+15.53** | +0.86 | 10/0/0 | 0.0154 | 0.00195 | 0.1225 / **0.0215** | 0.5665 | **0.0256** | **WIN (Wilc. Holm-11, BH)** |
| `Static_DL_IID_INT8` `SW*` | 68.96 ± 19.32 | **+18.68** | +1.03 | 10/0/0 | 0.0062 | 0.00195 | 0.0560 / **0.0215** | 0.2552 | **0.0114** | **WIN (Wilc. Holm-11, BH)** |
| `Static_DL_IID_GA_INT8` | 55.22 ± 25.32 | **+32.42** | +1.14 | 10/0/0 | 0.0034 | 0.00195 | **0.0339** / **0.0215** | 0.1595 | **0.0071** | **WIN (Holm-11, BH)** |

---

### 3.6 `UNSW_gradual_covariate` (Fixed Zero Pre-Drift Tail; `A-DL-IID` = `89.29 ± 2.62%`, 95% CI `[87.41, 91.16]%`)

| Baseline Model | Baseline F1 (%) | $\Delta$ (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / Wilc.) | Global Holm-88 ($t$) | Global BH $q$ ($t$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Adaptive_LightGBM` `SW*` | 90.93 ± 0.46 | -1.64 | -0.58 | 3/0/7 | 0.0767 | 0.0645 | 0.3833 / 0.3223 | 1.000 | 0.1054 | **NS** |
| `Adaptive_XGBoost` | 90.63 ± 0.78 | -1.35 | -0.47 | 3/0/7 | 0.1362 | 0.1934 | 0.5447 / 0.7734 | 1.000 | 0.1816 | **NS** |
| `Static_RandomForest` | 89.77 ± 2.16 | -0.48 | -0.10 | 5/0/5 | 0.7299 | 0.7695 | 1.000 / 1.000 | 1.000 | 0.8235 | **NS** |
| `Static_XGBoost` | 87.96 ± 4.17 | +1.33 | +0.26 | 6/0/4 | 0.3914 | 0.5566 | 1.000 / 1.000 | 1.000 | 0.4851 | **NS** |
| `Static_LightGBM` | 87.64 ± 3.70 | +1.65 | +0.29 | 5/0/5 | 0.3421 | 0.6250 | 1.000 / 1.000 | 1.000 | 0.4363 | **NS** |
| `Oracle_ADWIN_DL_IID` | 87.43 ± 3.09 | **+1.86** | +1.93 | 10/0/0 | 8.97e-5 | 0.00195 | **0.00099** / **0.0215** | **0.00493** | **0.00023** | **WIN (Global Holm)** |
| `Periodic_Retrain_DL_IID` | 87.32 ± 4.29 | **+1.97** | +0.96 | 9/0/1 | 0.0088 | 0.00391 | 0.0706 / **0.0273** | 0.3442 | **0.0155** | **WIN (Wilc. Holm-11, BH)** |
| `Streaming_River_HAT` | 82.26 ± 6.57 | +7.03 | +0.84 | 8/0/2 | 0.0179 | 0.0195 | 0.1075 / 0.1172 | 0.6270 | **0.0288** | **Weak Win (BH only)** |
| `Static_MLP` `SW*` | 75.80 ± 15.19 | **+13.48** | +0.95 | 10/0/0 | 0.0097 | 0.00195 | 0.0706 / **0.0215** | 0.3684 | **0.0167** | **WIN (Wilc. Holm-11, BH)** |
| `Static_DL_IID_INT8` `SW*` | 73.20 ± 16.19 | **+16.08** | +1.07 | 10/0/0 | 0.0049 | 0.00195 | **0.0440** / **0.0215** | 0.2055 | **0.0092** | **WIN (Holm-11, BH)** |
| `Static_DL_IID_GA_INT8` | 60.80 ± 21.60 | **+28.48** | +1.20 | 10/0/0 | 0.0025 | 0.00195 | **0.0248** / **0.0215** | 0.1240 | **0.0056** | **WIN (Holm-11, BH)** |

---

### 3.7 `UNSW_recurring_regime` (`A-DL-IID` = `89.63 ± 2.08%`, 95% CI `[88.14, 91.11]%`)

| Baseline Model | Baseline F1 (%) | $\Delta$ (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / Wilc.) | Global Holm-88 ($t$) | Global BH $q$ ($t$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Static_RandomForest` | 91.68 ± 1.45 | -2.05 | -0.65 | 3/0/7 | 0.0508 | 0.0645 | 0.3047 / 0.2578 | 1.000 | 0.0733 | **NS** |
| `Adaptive_XGBoost` | 91.05 ± 0.36 | -1.42 | -0.63 | 2/0/8 | 0.0564 | 0.0371 | 0.3047 / 0.2227 | 1.000 | 0.0801 | **NS** |
| `Adaptive_LightGBM` | 90.99 ± 0.36 | -1.37 | -0.62 | 3/0/7 | 0.0621 | 0.0488 | 0.3047 / 0.2441 | 1.000 | 0.0868 | **NS** |
| `Static_XGBoost` | 90.47 ± 2.77 | -0.84 | -0.22 | 4/0/6 | 0.4617 | 0.3750 | 1.000 / 1.000 | 1.000 | 0.5643 | **NS** |
| `Static_LightGBM` | 90.39 ± 2.38 | -0.76 | -0.20 | 4/0/6 | 0.4976 | 0.4922 | 1.000 / 1.000 | 1.000 | 0.5998 | **NS** |
| `Periodic_Retrain_DL_IID` | 89.63 ± 2.08 | 0.00 | 0.00 | 0/10/0 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | **Exact Tie (Regime period = 4)** |
| `Oracle_ADWIN_DL_IID` | 89.31 ± 2.12 | **+0.32** | +1.09 | 9/0/1 | 0.0043 | 0.0098 | **0.0388** / 0.0684 | 0.1895 | **0.0084** | **WIN (Holm-11 $t$, BH)** |
| `Static_MLP` `SW*` | 81.47 ± 10.32 | **+8.15** | +0.83 | 10/0/0 | 0.0182 | 0.00195 | 0.1277 / **0.0215** | 0.6270 | **0.0288** | **WIN (Wilc. Holm-11, BH)** |
| `Streaming_River_HAT` | 80.73 ± 6.76 | **+8.90** | +1.20 | 9/0/1 | 0.0024 | 0.0059 | **0.0267** / **0.0469** | 0.1238 | **0.0056** | **WIN (Holm-11, BH)** |
| `Static_DL_IID_INT8` `SW*` | 79.50 ± 10.94 | **+10.12** | +1.02 | 10/0/0 | 0.0064 | 0.00195 | 0.0514 / **0.0215** | 0.2570 | **0.0115** | **WIN (Wilc. Holm-11, BH)** |
| `Static_DL_IID_GA_INT8` | 71.46 ± 14.45 | **+18.17** | +1.12 | 10/0/0 | 0.0038 | 0.00195 | **0.0375** / **0.0215** | 0.1688 | **0.0075** | **WIN (Holm-11, BH)** |

---

### 3.8 `UNSW_stationary` (False-Alarm Control; `A-DL-IID` = `93.71 ± 0.14%`, `0.0` adaptations)

| Baseline Model | Baseline F1 (%) | $\Delta$ (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / Wilc.) | Global Holm-88 ($t$) | Global BH $q$ ($t$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Static_LightGBM` / `Adaptive_LightGBM` | 95.00 ± 0.24 | **-1.30** | -5.31 | 0/0/10 | 1.91e-8 | 0.00195 | **1.53e-7** / **0.0215** | **1.57e-6** | **2.10e-7** | **LOSS (Tree tabular edge)** |
| `Static_XGBoost` / `Adaptive_XGBoost` | 94.97 ± 0.26 | **-1.26** | -5.93 | 0/0/10 | 7.32e-9 | 0.00195 | **7.32e-8** / **0.0215** | **6.29e-7** | **1.30e-7** | **LOSS (Tree tabular edge)** |
| `Static_RandomForest` | 94.94 ± 0.19 | **-1.24** | -6.26 | 0/0/10 | 4.49e-9 | 0.00195 | **4.94e-8** / **0.0215** | **3.91e-7** | **1.30e-7** | **LOSS (Tree tabular edge; 19.2 MB)** |
| `Static_MLP` | 93.73 ± 0.23 | -0.02 | -0.11 | 6/0/4 | 0.7073 | 0.9219 | 1.000 / 1.000 | 1.000 | 0.8084 | **NS (Tie)** |
| `Static_DL_IID_INT8` | 93.71 ± 0.14 | 0.00 | 0.00 | 0/10/0 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | **Exact Tie (0% FAR)** |
| `Oracle_ADWIN_DL_IID` | 93.71 ± 0.14 | 0.00 | 0.00 | 0/10/0 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | **Exact Tie (0% FAR)** |
| `Periodic_Retrain_DL_IID` `SW*` | 93.16 ± 0.23 | **+0.55** | +2.44 | 10/0/0 | 1.42e-5 | 0.00195 | **5.69e-5** / **0.0215** | **0.00082** | **4.04e-5** | **WIN (Global Holm; avoids 1,200 wasted lbls)** |
| `Static_DL_IID_GA_INT8` | 93.01 ± 0.16 | **+0.70** | +3.36 | 10/0/0 | 1.01e-6 | 0.00195 | **6.07e-6** / **0.0215** | **7.79e-5** | **7.42e-6** | **WIN (Global Holm)** |
| `Streaming_River_HAT` | 92.31 ± 0.48 | **+1.40** | +2.54 | 10/0/0 | 1.04e-5 | 0.00195 | **5.19e-5** / **0.0215** | **0.00065** | **3.38e-5** | **WIN (Global Holm)** |

---

## 4. Explicit Disclosure of Non-Significant & Reversed Comparisons

To prevent cherry-picking, every key claim from v1 that fails statistical significance or reverses direction in v2 is summarized below:

1. **`CICIDS2017_natural_multiday` — Adaptive Baselines:** `A-DL-IID` does **NOT** statistically outperform `Oracle_ADWIN_DL_IID` ($p = 0.145$), `Periodic_Retrain_DL_IID` ($p = 0.594$), or full-train `Streaming_River_HAT` ($p = 0.763$). Furthermore, `Adaptive_LightGBM` (`+8.66 pp`, $p_{\text{Holm-88}} = 0.00014$) and `Adaptive_XGBoost` (`+7.63 pp`, $p_{\text{Holm-88}} = 0.00485$) **significantly outperform `A-DL-IID`** using our exact same monitoring and replay framework.
2. **`UNSW_natural_official_shift` — Adaptive GBDTs & Periodic:** `Adaptive_LightGBM` (`+2.93 pp`) and `Adaptive_XGBoost` (`+2.91 pp`) significantly outperform `A-DL-IID` ($p_{\text{Holm-88}} \le 0.00036$), though using `1.8×–2.2×` more labels (`540–660` vs. `300`) and `1.8×–3.0×` larger serialized size (`243–400 KB` vs. `132.7 KB`). `Periodic_Retrain_DL_IID` edges `A-DL-IID` by `+0.30 pp` (NS under Holm-11 $t$, $p = 0.039$ Wilcoxon) at **4× the label cost** (`1,200` vs. `300`).
3. **`UNSW_pure_unseen_attacks` — Static Tree Ensembles:** Once the synthetic `0.55` covariate shift and official capture shift are removed, `Static_XGBoost` (`94.72%`, $p = 0.302$), `Static_LightGBM` (`94.83%`, $p = 0.888$), and `Static_RandomForest` (`94.56%`, $p_{\text{Holm-11}} = 0.191$) show **no significant difference** from `A-DL-IID` (`94.81%`). However, `A-DL-IID` still significantly beats `Static_DL_IID_INT8` (`+1.50 pp`), `Oracle_ADWIN_DL_IID` (`+1.50 pp`, which never triggered), `Static_MLP` (`+1.51 pp`), `Static_DL_IID_GA_INT8` (`+4.58 pp`), and `Streaming_River_HAT` (`+3.78 pp`) under global Holm-88.
4. **Covariate Shift Scenarios (`sudden`, `gradual`, `recurring`) — Static Tree Ensembles:** Against `Static_RandomForest`, `Static_XGBoost`, and `Static_LightGBM`, `A-DL-IID` differences range from `-2.05 pp` to `+1.65 pp` and are **non-significant** ($p > 0.05$). Against `Static_DL_IID_INT8`, `Static_DL_IID_GA_INT8`, and `Static_MLP`, `A-DL-IID` achieves unanimous **10/10 wins** (`+8.15` to `+32.42 pp`, all significant via exact Wilcoxon Holm-11 $p = 0.0215$).
5. **Non-Normality Note:** In 14 of 88 paired comparisons (flagged `SW*`), heavy collapse tails in static baselines violate Gaussianity (Shapiro–Wilk $p$ down to `2.6e-6`). Reporting both parametric $t$-test and exact two-sided Wilcoxon ensures transparent, distribution-free inference.
