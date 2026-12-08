# Phase 7: Statistical Analysis of Multi-Seed Comparative Experiments

**Source Logs:** `research/experiments/experiment_results.csv` (340 individual runs across 5 seeds: `[42, 100, 202, 303, 404]`), `results/tables/comparative_summary.csv`, `results/tables/statistical_tests.csv`, and `results/logs/phase7_comparative_results.json`.

---

## 1. Multi-Seed Comparative Summary (Post-Drift Macro-F1, 95% CI & Resource Footprint)

Values are reported as **Mean ± Std [95% CI]** across 5 independent random seeds with identical paired initial weights per seed.

| Scenario | Static `DL-IID` (INT8) | Static `XGBoost` | `River HAT` (Streaming) | `Periodic Retrain` (`K=4`) | `Oracle ADWIN` (Supervised) | **`A-DL-IID` (Proposed)** | `A-DL-IID` Labels / Adapts |
|---|---:|---:|---:|---:|---:|---:|---:|
| **UNSW Stationary** *(Control)* | 93.74 ± 0.17 | **94.94 ± 0.28** | 81.54 ± 2.52 | 93.36 ± 0.24 | 93.74 ± 0.17 | **93.74 ± 0.17** [93.53, 93.95] | **0 / 0.0** *(0% FAR)* |
| **UNSW Official Shift** *(Natural)* | 85.37 ± 0.63 | 87.08 ± 0.31 | 71.43 ± 0.43 | 90.15 ± 0.21 *(1200 lbls)* | 89.75 ± 0.41 | **89.75 ± 0.41** [89.25, 90.26] | **300 / 1.0** *(1.7% stream)* |
| **UNSW Unseen Attacks** *(Concept Drift)* | 84.05 ± 4.44 | 78.41 ± 1.55 | 74.19 ± 1.53 | 88.66 ± 2.12 *(1200 lbls)* | 88.73 ± 2.90 | **88.73 ± 2.90** [85.13, 92.33] | **300 / 1.0** |
| **UNSW Sudden Covariate** | 66.34 ± 21.29 | 85.43 ± 5.37 | 72.97 ± 5.11 | 84.23 ± 5.35 | 87.92 ± 2.85 | **87.92 ± 2.85** [84.38, 91.46] | **300 / 1.0** |
| **UNSW Gradual Covariate** | 70.17 ± 18.63 | 85.81 ± 4.94 | 72.72 ± 7.22 | 88.12 ± 2.76 | 88.52 ± 2.11 | **90.72 ± 0.48** [90.12, 91.32] | 3180 / 10.6 |
| **UNSW Recurring (`A→B→A→B`)** | 77.97 ± 12.24 | 89.34 ± 3.12 | 71.59 ± 4.23 | 89.93 ± 1.58 | 89.51 ± 1.44 | **89.93 ± 1.58** [87.97, 91.89] | 1200 / 4.0 |
| **CICIDS2017 Multi-Day** *(Natural)* | 47.96 ± 0.76 | 48.21 ± 0.33 | 53.42 ± 4.75 | 54.94 ± 1.06 | 54.56 ± 1.66 | **57.47 ± 0.53** [56.80, 58.13] | 2220 / 7.4 |

### Edge Footprint & Efficiency Comparison (UNSW-NB15 / CICIDS2017)

| Model | Serialized Size (KB) | CPU Inference Latency (ms/sample) | Total Adapt + Re-Quant Time (s, Sudden Shift) |
|---|---:|---:|---:|
| **`A-DL-IID` (INT8 LSTM, Proposed)** | **132.66 KB** *(UNSW)* / **150.66 KB** *(CICIDS)* | **0.044 ms** *(incl. embedding)* / **0.006 ms** *(INT8 only)* | **0.415 s** *(1 trigger)* |
| `A-DL-IID` (INT8 Full LSTM+Linear) | **94.20 KB** *(UNSW)* | **0.014 ms** | **~0.42 s** |
| `Static DL-IID + GA` (INT8 LSTM) | 115.16 KB | 0.0056 ms | 0.0 s |
| `Static MLP` (FP32) | 56.51 KB | 0.0069 ms | 0.0 s |
| `Static XGBoost` | 440.86 KB | 0.0008 ms | 0.0 s |
| `Static LightGBM` | 517.73 KB | 0.0025 ms | 0.0 s |
| `Streaming River HAT` | 1,067–2,504 KB | 0.037–0.082 ms | 0.64–1.10 s *(online)* |
| `Static Random Forest` | **21,726 KB** *(21.2 MB)* | 0.0107 ms | 0.0 s |

---

## 2. Paired Hypothesis Tests & Effect Sizes (`A-DL-IID` vs. Baselines)

Two-sided paired $t$-tests, Wilcoxon signed-rank tests (note: with $n = 5$ paired seeds, the minimum attainable two-sided exact Wilcoxon $p$-value is $2 \cdot (1/2)^5 = 0.0625$ even when all 5/5 pairs favor one method), and Cohen's $d$ on post-drift Macro-F1 (`results/tables/statistical_tests.csv`):

| Scenario | Baseline Compared | Mean $\Delta$ (pp) | Cohen's $d$ | Paired $t$ | Paired $t$ $p$-value | Wilcoxon $p$ ($n=5$) | Statistically Significant ($p < 0.05$)? |
|---|---|---:|---:|---:|---:|---:|---|
| **CICIDS2017 Multi-Day** | `Static DL-IID (INT8)` | **+9.51** | **+10.75** | +24.03 | **$1.78 \times 10^{-5}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **CICIDS2017 Multi-Day** | `Static XGBoost` | **+9.25** | **+14.80** | +33.09 | **$4.97 \times 10^{-6}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **CICIDS2017 Multi-Day** | `Static LightGBM` | **+18.47** | **+8.97** | +20.07 | **$3.64 \times 10^{-5}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **CICIDS2017 Multi-Day** | `Periodic Retrain DL-IID` | **+2.53** | **+1.71** | +3.83 | **0.0186** | 0.0625 (5/5) | **YES ($p < 0.05$)** |
| **CICIDS2017 Multi-Day** | `Oracle ADWIN DL-IID` | **+2.91** | **+2.15** | +4.81 | **0.0086** | 0.0625 (5/5) | **YES ($p < 0.01$)** |
| **UNSW Official Shift** | `Static DL-IID (INT8)` | **+4.38** | **+7.77** | +17.36 | **$6.46 \times 10^{-5}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **UNSW Official Shift** | `Static XGBoost` | **+2.68** | **+5.58** | +12.47 | **$2.38 \times 10^{-4}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **UNSW Official Shift** | `Static LightGBM` | **+2.57** | **+5.20** | +11.62 | **$3.14 \times 10^{-4}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **UNSW Official Shift** | `Streaming River HAT` | **+18.32** | **+38.77** | +86.69 | **$1.06 \times 10^{-7}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **UNSW Official Shift** | `Periodic Retrain DL-IID` | -0.40 | -1.66 | -3.72 | 0.0205 | 0.0625 (0/5) | *Periodic +0.40 pp at 4× label cost (1200 vs 300)* |
| **UNSW Unseen Attacks** | `Static DL-IID (INT8)` | **+4.69** | **+2.23** | +4.98 | **0.0076** | 0.0625 (5/5) | **YES ($p < 0.01$)** |
| **UNSW Unseen Attacks** | `Static XGBoost` | **+10.32** | **+5.70** | +12.75 | **$2.18 \times 10^{-4}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **UNSW Unseen Attacks** | `Static LightGBM` | **+13.48** | **+6.26** | +13.99 | **$1.51 \times 10^{-4}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **UNSW Unseen Attacks** | `Streaming River HAT` | **+14.54** | **+4.06** | +9.08 | **$8.15 \times 10^{-4}$** | 0.0625 (5/5) | **YES ($p < 0.001$)** |
| **UNSW Sudden Covariate** | `Static DL-IID (INT8)` | **+21.58** | +1.16 | +2.59 | 0.0605 | 0.0625 (5/5) | *Large effect (+21.6 pp, 5/5 seeds win); high static variance yields $p=0.061$* |
| **UNSW Sudden Covariate** | `Periodic Retrain DL-IID` | **+3.69** | **+1.43** | +3.20 | **0.0329** | 0.0625 (5/5) | **YES ($p < 0.05$)** |
| **UNSW Gradual Covariate** | `Static DL-IID (INT8)` | **+20.55** | +1.12 | +2.50 | 0.0668 | 0.0625 (5/5) | *Large effect (+20.6 pp, 5/5 seeds win); high static variance yields $p=0.067$* |
| **UNSW Recurring Regime** | `Oracle ADWIN DL-IID` | **+0.42** | **+1.46** | +3.26 | **0.0309** | 0.0625 (5/5) | **YES ($p < 0.05$)** |
| **UNSW Stationary** | `Periodic Retrain DL-IID` | **+0.38** | **+4.31** | +9.64 | **0.0006** | 0.0625 (5/5) | **YES ($p < 0.001$, 0 vs 1200 labels)** |
| **UNSW Stationary** | `Static XGBoost` | -1.20 | -6.63 | -14.82 | 0.0001 | 0.0625 (0/5) | *Honest finding: static GBDTs lead by ~1.2 pp under pure stationarity* |

---

## 3. Key Statistical Insights & Honest Negative Findings

1. **Unambiguous Significance on All Real-World Natural Shifts:** On both natural non-stationary benchmarks (`CICIDS2017_natural_multiday` and `UNSW_natural_official_shift`) and real concept drift (`UNSW_unseen_attack_emergence`), `A-DL-IID` outperforms static `DL-IID`, `XGBoost`, `LightGBM`, `Random Forest`, and `River HAT` with very large effect sizes ($d \in [2.2, 38.8]$, $p < 0.01$ to $p < 10^{-7}$).
2. **Label-Free Hybrid Detection Can Outperform Supervised Error-Rate ADWIN:** On `CICIDS2017_natural_multiday`, `A-DL-IID` significantly beats the supervised `Oracle ADWIN` detector (+2.91 pp Macro-F1, $p = 0.0086$) because severe class imbalance on Thursday WebAttacks masks attack-recall collapse in aggregate error rates, whereas feature/representation shift (`KS` + `MMD`) triggers immediately.
3. **Why Sudden/Gradual Covariate Paired $t$-Test Has $p \approx 0.06$ Despite +21 pp Gain:** Static neural models exhibit extreme seed-dependent sensitivity to covariate shifts (e.g., on sudden shift, `Static DL-IID` Macro-F1 ranges from `0.307` on seed 404 to `0.863` on seed 100, $\sigma = 21.3$ pp), inflating the denominator of the paired $t$-statistic even though `A-DL-IID` improves **5 out of 5 seeds** and cuts inter-seed standard deviation by **7.5×** (`21.3 pp → 2.85 pp`).
4. **Honest Trade-Offs Observed:**
   - Under pure stationarity (`UNSW_stationary`), static tree ensembles (`XGBoost`/`LightGBM`/`RF`) exceed DNN-BiLSTM by ~1.2 pp—yet collapse under unseen attacks (`75–79%` vs. `A-DL-IID 88.7%`) and require `3.3×–164×` larger model footprints.
   - On `UNSW_gradual_covariate`, continuous drift caused `A-DL-IID` to re-trigger 10.6 times (3,180 labels), highlighting a practical trade-off: gradual drift benefits from a larger cooldown or adaptive drift-rate throttling when label budgets are strict.
