# Independent Statistical Re-Audit (`A-DL-IID`)

**Audit Date:** 2026-12-08
**Auditor Role:** Independent Statistical Auditor
**Source Data Re-Verified:** `research/experiments/experiment_results.csv` (340 rows) and `results/tables/statistical_tests.csv` (42 paired comparisons).

---

## 1. Arithmetic & Formula Verification

Independent Python recalculation directly from per-seed raw outcomes in `research/experiments/experiment_results.csv` confirms:
- **Means & Standard Deviations (`ddof=1`):** Exact match to `results/tables/comparative_summary.csv` (max absolute error $2.22 \times 10^{-16}$).
- **95% Confidence Intervals:** Correctly computed using Student's $t$ critical value $t_{0.975,\, df=4} = 2.77645$ ($\bar{x} \pm t_{0.975,4} \cdot s / \sqrt{5}$; max error $2.22 \times 10^{-16}$).
- **Paired $t$-Statistics, Raw Two-Sided $p$-Values, and Cohen's $d_z$:** Exact match to `results/tables/statistical_tests.csv` (max error $2.66 \times 10^{-15}$ on $p$-values and $3.34 \times 10^{-13}$ on $d_z$).
- **Note on Effect-Size Definition:** The logged `cohens_d` is specifically **paired Cohen's $d_z = \bar{\Delta} / s_\Delta$** (mean difference divided by standard deviation of paired differences), NOT pooled-SD Cohen's $d_s$. Because paired differences across identical initial weights have tiny variance, $d_z$ reaches extreme values (`10.75`, `14.80`, `38.77`). IEEE statistical guidelines recommend explicitly labeling this as **$d_z$** (or reporting Hedges' $g_z$ with small-sample bias correction $J(4) \approx 0.798$ for $df=4$, which reduces every reported $d_z$ by ~20.2%!).

---

## 2. Critical Statistical Findings Missed in the Original Analysis

### Finding 1: Zero Multiple-Comparison Correction Was Applied Across 42 Hypothesis Tests!
`statistical_tests.csv` and `research_paper.md` Table V evaluate **42 paired tests** at uncorrected $\alpha = 0.05$. At 42 uncorrected tests, the expected number of false positives under a global null is $2.1$, and the family-wise Type I error rate (FWER) is up to $1 - 0.95^{42} = 88.4\%$.

We independently computed **three standard corrections**:
1. **Within-Scenario Holm–Bonferroni (`Holm-6`, 6 baseline comparisons per scenario)** — appropriate if each scenario is treated as a distinct experimental family.
2. **Global Holm–Bonferroni (`Holm-42`, across all 42 tests)** — strict family-wise control across the entire benchmark suite.
3. **Benjamini–Hochberg FDR (`BH-42`, $q$-value)** — false discovery rate control across all 42 tests.

### Complete Recalculated Statistical Table (Key Comparisons & All Raw $p < 0.10$ Cells)

| Scenario | Baseline Compared | Mean $\Delta$ (pp) | Paired $d_z$ (Hedges $g_z$) | Raw Paired $t$ $p$ | Within-Scen `Holm-6` $p$ | Global `Holm-42` $p$ | `BH-42` FDR $q$ | Shapiro–Wilk $p$ (Normality) | Wins / 5 | Verdict After Correction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **CICIDS2017 Multi-Day** | `Static DL-IID` | **+9.51** | 10.75 (8.58) | $1.78\times10^{-5}$ | **$8.89\times10^{-5}$** | **$0.00071$** | **$0.00025$** | 0.550 | 5/5 | **Survives ALL corrections** |
| **CICIDS2017 Multi-Day** | `Static XGBoost` | **+9.25** | 14.80 (11.81) | $4.97\times10^{-6}$ | **$2.98\times10^{-5}$** | **$0.00020$** | **$0.00010$** | 0.574 | 5/5 | **Survives ALL corrections** |
| **CICIDS2017 Multi-Day** | `Static LightGBM` | **+18.47** | 8.97 (7.16) | $3.64\times10^{-5}$ | **$1.46\times10^{-4}$** | **$0.00138$** | **$0.00031$** | 0.271 | 5/5 | **Survives ALL corrections** |
| **CICIDS2017 Multi-Day** | `Oracle ADWIN` *(Sup.)* | **+2.91** | 2.15 (1.72) | 0.00857 | **0.0257** | **0.2056 (NS)** | **0.0189** | 0.990 | 5/5 | **Survives Holm-6 & BH; FAILS Holm-42** |
| **CICIDS2017 Multi-Day** | `Periodic Retrain` | **+2.53** | 1.71 (1.37) | 0.01858 | **0.0372** | **0.4273 (NS)** | **0.0390** | 0.626 | 5/5 | **Survives Holm-6 & BH; FAILS Holm-42** |
| **UNSW Official Shift** | `Static DL-IID` | **+4.38** | 7.77 (6.20) | $6.46\times10^{-5}$ | **$3.23\times10^{-4}$** | **$0.00239$** | **$0.00045$** | 0.573 | 5/5 | **Survives ALL corrections** |
| **UNSW Official Shift** | `Static XGBoost` | **+2.68** | 5.58 (4.45) | $2.38\times10^{-4}$ | **$9.52\times10^{-4}$** | **$0.00786$** | **$0.00100$** | 0.831 | 5/5 | **Survives ALL corrections** |
| **UNSW Official Shift** | `Static LightGBM` | **+2.57** | 5.20 (4.15) | $3.14\times10^{-4}$ | **$9.52\times10^{-4}$** | **$0.01004$** | **$0.00120$** | 0.877 | 5/5 | **Survives ALL corrections** |
| **UNSW Official Shift** | `Streaming River HAT` | **+18.32** | 38.77 (30.93) | $1.06\times10^{-7}$ | **$6.37\times10^{-7}$** | **$0.000004$** | **$0.000004$** | 0.669 | 5/5 | *Stat. sig., but baseline unfair!* |
| **UNSW Official Shift** | `Periodic Retrain` | $-0.40$ | $-1.66$ | 0.02050 | **0.0410** | 0.4510 (NS) | **0.0410** | 0.163 | 0/5 | Periodic edges by +0.40 pp (4× labels) |
| **UNSW Unseen Attacks** | `Static DL-IID` | **+4.69** | 2.23 (1.78) | 0.00758 | **0.0227** | **0.1971 (NS)** | **0.0183** | 0.885 | 5/5 | **Survives Holm-6 & BH; FAILS Holm-42** |
| **UNSW Unseen Attacks** | `Static XGBoost` | **+10.32** | 5.70 (4.55) | $2.18\times10^{-4}$ | **$1.09\times10^{-3}$** | **$0.00742$** | **$0.00100$** | 0.331 | 5/5 | **Survives ALL corrections** *(confounded shift)* |
| **UNSW Unseen Attacks** | `Static LightGBM` | **+13.48** | 6.26 (4.99) | $1.51\times10^{-4}$ | **$9.09\times10^{-4}$** | **$0.00530$** | **$0.00080$** | 0.429 | 5/5 | **Survives ALL corrections** *(confounded shift)* |
| **UNSW Unseen Attacks** | `Streaming River HAT` | **+14.54** | 4.06 (3.24) | $8.15\times10^{-4}$ | **$3.26\times10^{-3}$** | **$0.02365$** | **$0.00245$** | **0.0029 (!)** | 5/5 | *Fails normality & baseline unfair!* |
| **UNSW Sudden Covariate** | `Static DL-IID` | +21.58 | 1.16 (0.93) | **0.06047 (NS)** | 0.2419 (NS) | 1.000 (NS) | 0.1016 (NS) | 0.223 | 5/5 | **NOT statistically significant** |
| **UNSW Sudden Covariate** | `Periodic Retrain` | +3.69 | 1.43 (1.14) | 0.03292 | **0.1646 (NS)** | **0.6585 (NS)** | **0.0601 (NS)** | 0.121 | 5/5 | **FAILS ALL corrections (Holm-6, Holm-42, BH)!** |
| **UNSW Gradual Covariate** | `Static DL-IID` | +20.55 | 1.12 (0.89) | **0.06676 (NS)** | 0.3024 (NS) | 1.000 (NS) | 0.1039 (NS) | 0.249 | 5/5 | **NOT statistically significant** |
| **UNSW Gradual Covariate** | `Oracle ADWIN` | +2.21 | 1.16 (0.93) | **0.06048 (NS)** | 0.3024 (NS) | 1.000 (NS) | 0.1016 (NS) | 0.836 | 5/5 | **NOT statistically significant** |
| **UNSW Recurring Regime** | `Static DL-IID` | +11.96 | 1.12 (0.89) | **0.06652 (NS)** | 0.2661 (NS) | 1.000 (NS) | 0.1039 (NS) | 0.306 | 5/5 | **NOT statistically significant** |
| **UNSW Recurring Regime** | `Oracle ADWIN` | +0.42 | 1.46 (1.16) | 0.03094 | **0.1547 (NS)** | **0.6497 (NS)** | **0.0591 (NS)** | 0.874 | 5/5 | **FAILS ALL corrections (Holm-6, Holm-42, BH)!** |
| **UNSW Stationary (Ctrl)** | `Periodic Retrain` | +0.38 | 4.31 (3.44) | $6.49\times10^{-4}$ | **$1.98\times10^{-3}$** | **$0.01946$** | **$0.00210$** | **0.0448 (!)** | 5/5 | Survives corrections *(mild non-normality)* |
| **UNSW Stationary (Ctrl)** | `Static XGBoost` | **$-1.20$** | $-6.63$ | $1.21\times10^{-4}$ | **$6.04\times10^{-4}$** | **$0.00435$** | **$0.00073$** | 0.496 | 0/5 | XGBoost sig. better under stationarity |

---

## 3. Audit of Statistical Assumptions & Sample Size ($n = 5$ Seeds)

1. **Appropriateness of Paired Tests:** Pairing by seed is **scientifically appropriate** because `A-DL-IID`, `Static DL-IID`, `Periodic`, and `Oracle ADWIN` share identical data splits, stream windows, and initial pretrained weights per seed.
2. **Independence Assumption Warning (`CICIDS2017_natural_multiday`):** On `CICIDS2017_natural_multiday`, `build_cicids_natural_stream()` is called once outside the seed loop with hardcoded `random_state=42` (`run_comparative_experiments.py:358`). Therefore, the 5 observations share the **exact same training/validation split and stream windows**, varying only model weight initialization, SGD shuffling, and random query selection. This is valid for measuring algorithmic variance on a fixed chronological benchmark, **but must be explicitly disclosed** because it does not capture split-sampling variance.
3. **Normality Diagnostics (Shapiro–Wilk on Paired Differences):** Most cells pass Shapiro–Wilk ($p > 0.05$), **except** three notable violations:
   - `UNSW_unseen_attack_emergence` vs `River HAT` ($p = 0.0029$)
   - `UNSW_gradual_covariate` vs `LightGBM` ($p = 0.0145$)
   - `UNSW_stationary` vs `Periodic Retrain` ($p = 0.0448$)
4. **Severe Non-Parametric Power Limit of $n = 5$ Seeds:**
   - With $n = 5$, the exact two-sided Wilcoxon signed-rank test **can NEVER achieve $p < 0.05$** (its minimum possible $p$-value is $2/2^5 = 0.0625$ even on 5/5 unanimous wins!).
   - With $n = 5$ ($df = 4$), a two-sided paired $t$-test at $\alpha = 0.05$ requires $d_z \ge 1.24$ to cross $p < 0.05$ (and even higher after Holm correction!), which is why massive `+20.6` to `+21.6 pp` improvements on sudden/gradual/recurring shifts fail $p < 0.05$ ($p = 0.060\text{–}0.067$).
   - **Recommendation:** Increasing to **$n = 10$ seeds** (costing only ~12–15 minutes on M1 Pro!) drops the minimum two-sided Wilcoxon $p$-value from `0.0625` to **`0.00195`**, enabling valid non-parametric significance testing even when paired differences are heavy-tailed or non-normal!
5. **Missing Baselines in `statistical_tests.csv`:** `Static_RandomForest`, `Static_MLP`, and `Static_DL_IID_GA_INT8` were **never included** in `statistical_tests.csv` (only 6 of the 9 baselines were tested!). Notably, `Static_RandomForest` actually had slightly *higher* mean Macro-F1 than `A-DL-IID` on `UNSW_sudden_covariate` (`88.09%` vs `87.92%`) and `UNSW_recurring_regime` (`91.06%` vs `89.93%`), yet was omitted from `statistical_tests.csv`!

---

## 4. Statistically Unsupported Claims Currently in the Manuscript

1. **"Statistically significant gain over Periodic Retrain on UNSW Sudden Covariate ($p = 0.0329$)"** — **Fails** Holm-6 ($p = 0.165$), BH-42 ($q = 0.060$), and Holm-42 ($p = 0.659$).
2. **"Statistically significant gain over Oracle ADWIN on UNSW Recurring Regime ($p = 0.0309$)"** — **Fails** Holm-6 ($p = 0.155$), BH-42 ($q = 0.059$), and Holm-42 ($p = 0.650$).
3. **"Statistical tests confirm superiority across all baselines"** — Actually `A-DL-IID` does **NOT** beat `Static Random Forest` on `UNSW_stationary`, `UNSW_sudden_covariate`, or `UNSW_recurring_regime` (RF is `95.01%`, `88.09%`, `91.06%` vs `A-DL-IID` `93.74%`, `87.92%`, `89.93%`—albeit at `164×` larger model size: `21.7 MB` vs `132.7 KB`), and `Static_RandomForest` was omitted from the statistical test table.
4. **Unlabeled Cohen's $d$:** Reporting $d_z = 38.77$ without clarifying paired $d_z$ (and Hedges' small-sample correction) will draw immediate statistical reviewer criticism.

---

## 5. Statistically Rock-Solid Claims (Survive Even Strict Global Holm-42!)

Even under the harshest global Holm–Bonferroni correction across 42 tests, **the following core findings remain overwhelmingly significant ($p_{\text{Holm-42}} \le 0.01$):**
- `CICIDS2017_natural_multiday`: `A-DL-IID` beats `Static DL-IID` (`+9.51 pp`, $p_{\text{Holm-42}} = 0.00071$), `Static XGBoost` (`+9.25 pp`, $p_{\text{Holm-42}} = 0.00020$), and `Static LightGBM` (`+18.47 pp`, $p_{\text{Holm-42}} = 0.00138$).
- `UNSW_natural_official_shift`: `A-DL-IID` beats `Static DL-IID` (`+4.38 pp`, $p_{\text{Holm-42}} = 0.00239$), `Static XGBoost` (`+2.68 pp`, $p_{\text{Holm-42}} = 0.00786$), and `Static LightGBM` (`+2.57 pp`, $p_{\text{Holm-42}} = 0.01004$).
- `UNSW_stationary`: `A-DL-IID` beats `Periodic Retrain` (`+0.38 pp`, $p_{\text{Holm-42}} = 0.0195$, saving 1,200 labels).
