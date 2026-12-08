# Phase 7: Experimental Protocol & Statistical Analysis Plan

## 1. Research Hypotheses & Questions

- **Primary Hypothesis ($H_1$):** Under both naturally occurring traffic shifts and controlled non-stationary drift scenarios, `A-DL-IID` (label-free drift-triggered selective replay + atomic INT8 re-quantization) achieves statistically significantly higher post-drift Macro-F1 and minority-attack recall than static `DL-IID` while maintaining an ultra-lightweight edge footprint (< 150 KB) and using strictly fewer human labels than periodic retraining or fully supervised streaming.
- **Null Hypothesis ($H_0$):** Adaptation yields no statistically significant improvement in post-drift Macro-F1 over static `DL-IID` (paired two-sided test, $\alpha = 0.05$).

---

## 2. Leakage-Free Prequential Evaluation Protocol

Every streaming experiment strictly enforces **test-then-adapt** ordering:
1. **Initial Offline Split:** Preprocessing (imputation, encoding, `StandardScaler`), GA feature selection, and initial model training use ONLY the initial training/validation split $\mathcal{D}_0$. Test/stream windows are never touched during scaling or hyperparameter tuning.
2. **Window Evaluation Before Update:** At each chronological window $W_t$, the currently deployed model predicts all $N$ flows in $W_t$ and records all detection metrics **prior** to drift detection or adaptation on $W_t$.
3. **Multi-Seed Independence:** Every comparative experiment runs across **5 independent random seeds** (`seeds = [42, 100, 202, 303, 404]`) to compute means, standard deviations, 95% $t$-confidence intervals, paired $t$-tests, Wilcoxon signed-rank tests, and Cohen's $d$ effect sizes.

---

## 3. Models Compared Under Identical Splits & Streams

| Model ID | Description | Online Adaptation? | Labels Used in Stream | Edge Footprint Category |
|---|---|---|---|---|
| **M1: Static `DL-IID` (INT8)** | Leakage-sanitized Khan et al. (2025) DNN-BiLSTM + INT8 `{nn.LSTM}` quantization | None (frozen) | 0 | ~115–135 KB |
| **M2: Static `DL-IID + GA` (INT8)** | Same with offline GA-selected feature subset | None (frozen) | 0 | ~110–125 KB |
| **M3: Static `MLP`** | Compact 3-layer MLP (128-64-C, no BiLSTM) | None (frozen) | 0 | ~60–90 KB |
| **M4: Static `Random Forest`** | 100-tree RF (max_depth=16) | None (frozen) | 0 | Multi-MB |
| **M5: Static `XGBoost`** | 150-tree GBDT (max_depth=6) | None (frozen) | 0 | ~300–600 KB |
| **M6: Static `LightGBM`** | 150-tree LightGBM (max_depth=8) | None (frozen) | 0 | ~300–600 KB |
| **M7: `River HAT` (Streaming)** | Hoeffding Adaptive Tree (ADWIN-based) with budgeted stream labels | Continuous online | Budget-matched | ~200–1000 KB |
| **M8: `Periodic Retrain DL-IID`** | Blindly retrains every $K=4$ windows with replay + INT8 re-quantization | Blind periodic | Fixed every $K$ windows | ~115–135 KB |
| **M9: `Oracle ADWIN DL-IID`** | Supervised `ADWIN` error-rate trigger + replay + INT8 re-quantization | Supervised drift | Full stream labels for detection + $B_L$ per trigger | ~115–135 KB |
| **M10: `A-DL-IID` (Proposed)** | **Hybrid Label-Free Drift Trigger (KS+PSI+MMD+Entropy) + Uncertainty-Stratified Replay + Proximal L2 + Atomic INT8 Re-Quantization** | **Label-free drift-triggered** | **0 for detection; $\le B_L$ per alarm** | **~115–135 KB** |

---

## 4. Planned Ablation Studies (5 Dimensions)

1. **Drift Detector Ablation:** `Hybrid (KS+PSI+MMD+Entropy)` vs. `KS-only` vs. `MMD-only` vs. `Entropy-only` vs. `Supervised ADWIN Oracle` vs. `Periodic Blind` vs. `Static` — evaluated on both non-stationary scenarios AND stationary control `S0` (measuring false-alarm rate!).
2. **Adaptation & Replay Ablation:** `Full A-DL-IID (Replay + Proximal + Uncertainty Query)` vs. `No Replay (fine-tune on new window only — tests forgetting!)` vs. `Random Query (vs. Uncertainty-Stratified)` vs. `Zero-Label Pseudo-Label Self-Training` vs. `Label Budget Sweep (B_L ∈ {100, 300, 600})`.
3. **Feature Selection Stability Under Drift:** `Full Sanitized Features` vs. `Offline GA-Selected Features` across `S2`–`S6` and `CICIDS2017` natural multi-day shift.
4. **Quantization Precision Ablation:** `FP32 Shadow` vs. `INT8 LSTM-only (Khan et al.)` vs. `INT8 Full (LSTM + Linear)` — comparing Macro-F1, model size (KB), inference latency (ms/sample), and re-quantization overhead (ms).
5. **Explainability (XAI) Stability Audit:** `LIME` vs. `KernelSHAP` pre-drift, during drift, and post-adaptation — measuring Spearman $\rho$, Top-10 Jaccard overlap, and explanation latency.
