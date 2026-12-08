# Forensic Experimental Integrity, Leakage, Drift & Ablation Audit

**Audit Date:** 2026-12-08
**Auditor Role:** Forensic Statistical & ML Systems Auditor
**Artifacts Audited Directly:** `research/experiments/experiment_results.csv`, `results/tables/comparative_summary.csv`, `results/tables/statistical_tests.csv`, `results/tables/ablation_results.csv`, `results/tables/multiclass_minority_results.csv`, `results/logs/phase7_comparative_results.json`, `results/logs/phase7_ablation_xai.json`, `results/logs/phase4_drift_degradation.json`, `research/reproduction/baseline_results.csv`, `configs/*.yaml`, `src/**/*.py`, `experiments/**/*.py`.

---

## 1. Arithmetic Discrepancy Resolved: Why `340` Runs Instead of `5 × 7 × 10 = 350`?

**Exact Forensic Finding (Verified from `research/experiments/experiment_results.csv`):**
- Total rows: **340** (`0` duplicates, `0` NaNs in primary metrics).
- Seeds: `5` (`[42, 100, 202, 303, 404]`).
- Scenarios: `7` (`UNSW_stationary`, `UNSW_natural_official_shift`, `UNSW_sudden_covariate`, `UNSW_gradual_covariate`, `UNSW_recurring_regime`, `UNSW_unseen_attack_emergence`, `CICIDS2017_natural_multiday`).
- Unique models: `10`.
- **Root Cause of the 10 Missing Runs:** `Static_DL_IID_GA_INT8` was executed on **only 5 of the 7 scenarios** (25 runs). In `experiments/adaptive/run_comparative_experiments.py` (lines 509–514 and 547–552), `Static_DL_IID_GA_INT8` was **explicitly omitted** from:
  1. `UNSW_unseen_attack_emergence` (`0` runs instead of `5`, because `unsw_ga_indices` was computed on full UNSW-NB15 including withheld attacks and thus could not be reused without leakage—yet no fresh known-only GA run was executed).
  2. `CICIDS2017_natural_multiday` (`0` runs instead of `5`, because no GA feature selection was run on 78-feature CICIDS2017).
- **Exact Arithmetic:** $(5 \text{ scenarios} \times 10 \text{ models} + 2 \text{ scenarios} \times 9 \text{ models}) \times 5 \text{ seeds} = (50 + 18) \times 5 = \mathbf{340 \text{ runs}}$.
- **Reporting Defect:** The executive summary, `run_comparative_experiments.py` docstring (`5 Seeds x 7 Scenarios x 10 Models`), and `research_paper.md` Section VIII.B ("five seeds totaling 340 comparative runs, we benchmark 10 models") never disclosed these 10 omitted GA cells! Furthermore, `comparative_summary.csv` has **68 rows** (`5×10 + 2×9`), matching `340 / 5 = 68`.
- **Aggregation Accuracy Check:** Recomputing all 68 group means, sample standard deviations (`ddof=1`), and 95% $t$-CIs (`df=4`, $t_{0.975,4}=2.7764$) from `experiment_results.csv` matches `comparative_summary.csv` to machine precision (max abs diff $\le 2.22 \times 10^{-16}$).

**Ablation Grid Verification (`results/tables/ablation_results.csv`):**
- Total rows: **147** (`0` duplicates), 3 seeds (`[42, 100, 202]`):
  - `1_drift_detector`: 3 scenarios (`stationary`, `sudden_covariate`, `recurring_regime`) × 8 variants × 3 seeds = **72 runs**.
  - `2_adaptation_replay`: 2 scenarios (`sudden_covariate`, `recurring_regime`) × 7 variants × 3 seeds = **42 runs**.
  - `3_feature_selection`: 2 scenarios × 4 variants × 3 seeds = **24 runs**.
  - `4_quantization`: 1 scenario (`UNSW_official_test`) × 3 precision modes × 3 seeds = **9 runs**.
  - Total: $72 + 42 + 24 + 9 = \mathbf{147 \text{ runs}}$ (exact arithmetic match).

---

## 2. Critical Software Bugs & Data-Leakage / Evaluation Integrity Defects

### CRITICAL DEFECT #1 — Cooldown Counter Reset Bug in `detectors.py` & `adaptive_model.py`
- **Location:** `src/drift/detectors.py:183` (`self.windows_since_alarm_ = 999`) called via `src/models/adaptive_model.py:181` (`self.lf_detector_.fit_reference(X_win, ..., calibrate_thresholds=False)`) immediately after every adaptation!
- **Verified Consequence (from `phase7_comparative_results.json` seed 42 trajectories):**
  - Calling `fit_reference()` resets `windows_since_alarm_ = 999`, **completely neutralizing `cooldown_windows = 1`**!
  - Simultaneously, `calibrate_thresholds=False` replaces bootstrap window-level `ent_std_ref_` with `max(std(ent_ref) / sqrt(500), 0.01)`, drastically shrinking the entropy denominator.
  - On `UNSW_gradual_covariate` (`true_dp = [6]`), `A_DL_IID_Proposed` adapted on **10 consecutive windows `0, 1, 2, 3, 4, 5, 6, 7, 8, 9`**—including **6 adaptations BEFORE `t0 = 6`** (triggered because `drift_simulator.py:127` uses a logistic curve `alpha = 1/(1+exp(-1.2*(w-7.5)))` which is nonzero even at `w = 0`, giving `intensity = 0.0002` to `0.076` for `w = 0..5`)!
  - On `CICIDS2017_natural_multiday` (`true_dp = [3, 7, 11]`), `A_DL_IID_Proposed` adapted on consecutive windows **`0, 1`**, `3`, `8`, `11`, **`13, 14`** (violating cooldown at `0→1` and `13→14`, and consuming 600 labels during the supposed `Wed_InDist` pre-drift baseline!).
- **Impact:** **HIGH (Must Fix Before Submission).** Invalidates claims that cooldown prevented consecutive re-triggering and explains much of the excessive `3,180`-label cost on gradual drift.

### CRITICAL DEFECT #2 — Validation-Pool Overlap / Data Leakage in Synthetic UNSW Streams
- **Location:** `experiments/adaptive/run_comparative_experiments.py:381-439` and `experiments/ablation/run_ablation_and_xai.py:89-157`.
- **Verified Mechanics:**
  1. `X_va` (`35,069` rows) is used for **early stopping** of `DNNBiLSTM` and `CompactMLP`.
  2. `fw.initialize_reference(X_va, y_va)` loads **4,000 labeled rows from `X_va`** into `replay_buffer_` and `X_ref_`.
  3. All four controlled UNSW streams (`UNSW_stationary`, `sudden`, `gradual`, `recurring`) draw 18 windows of `1,500` rows (`27,000` total) via independent `rng.choice(len(X_va), size=1500, replace=False)` per window.
  4. **Exact Overlap Math:**
     - **11.41%** (`4,000 / 35,069`) of every evaluation window's base rows are **already stored with ground-truth labels inside `replay_buffer_` and `X_ref_`**! (Under covariate shifts those rows are perturbed, so they are shifted copies of memorized validation rows; under `UNSW_stationary` and recurring `regime_A`, they are **exact duplicate rows**!)
     - **4.28%** of each window overlaps any single prior window, meaning queried labels from window `w` leak exact rows into future windows `w' > w`.
- **Clean Scenarios Confirmed (Zero Train/Val Leakage):**
  - `UNSW_natural_official_shift` post-drift windows (`w >= 6`) come from the strictly disjoint official test file `X_te` (`82,332` rows)—0% train/val overlap (only ~0.36% chance a 300-row queried batch from `w=6` is redrawn in a later test window due to sampling with replacement across windows; slicing `X_te` into disjoint chunks removes even that 0.36%!).
  - `CICIDS2017_natural_multiday` (`research/drift/drift_generation.py:57-99`) splits Tuesday + first 70% of Wednesday for training and creates **strictly disjoint, chronological non-overlapping windows** for Wed-tail, Thu-Web, Fri-DDoS, and Fri-PortScan (`0.0%` row overlap!).
- **Impact:** **HIGH (Must Fix Synthetic UNSW Split Before Submission).** Fix by splitting `X_tr_df` into 3 strictly disjoint partitions (`train` / `val+ref` / `stream_pool`) and slicing stream windows without replacement!

### CRITICAL DEFECT #3 — Triple-Confounded `UNSW_unseen_attack_emergence` (Covariate vs. Concept Drift)
- **Location:** `src/drift/drift_simulator.py:228-232` & `run_comparative_experiments.py:497-505`.
- **Verified Fact:** `build_unseen_attack_stream(..., shift_benign_after_t0=True)` injects an **undisclosed synthetic `0.55`-intensity covariate shift on 1/3 of features across ALL flows** (`w >= 6`) ON TOP OF crossing from `Xk_va` (official train capture) to `Xk_te` (official test capture) ON TOP OF introducing 6 unseen attack families!
- **Scientific Problem:** The manuscript presents `UNSW_unseen_attack_emergence` as clean "Real Concept Drift (6 withheld attack families)." Because an artificial `0.55` covariate shift was simultaneously injected, it is **impossible to tell** whether `A-DL-IID`'s label-free detector triggered because of unseen attack semantics or merely because of the injected synthetic covariate shift! (And in Phase 4's `drift_degradation_summary.csv`, `UNSW_unseen_attack_emergence` still contains the unfixed pre-drift contamination where `pre_drift_macro_f1 = 0.8446 < post_drift_macro_f1 = 0.8633`, producing negative degradation `-1.87 pp`!)
- **Impact:** **HIGH.** Must run a clean ablation with `shift_benign_after_t0=False` (pure unseen attacks, and separately same-capture vs. cross-capture) so real concept drift is not confounded with synthetic covariate shift.

### CRITICAL DEFECT #4 — Unfair Baseline Initialization for `Streaming_River_HAT`
- **Location:** `src/models/baselines.py:110-114`.
- **Verified Fact:** `River HAT` is warm-started on **only `4,000` samples** (`2.85%` of UNSW's `140,272` training flows), whereas `DL-IID`, `MLP`, `RF`, `XGBoost`, and `LightGBM` train on **100% (`140,272` flows)**!
- **Result:** `River HAT` starts at `81.54%` on `UNSW_stationary` (12.2 pp below `DL-IID`), making all massive Cohen's $d$ claims against `River HAT` (`d = 38.77`, $p = 1.06 \times 10^{-7}$) an artifact of severe under-training rather than a fair streaming comparison!
- **Impact:** **HIGH.** Any cybersecurity or streaming-ML reviewer will reject this comparison immediately. Also note: comparing `A-DL-IID` against *static* `XGBoost`/`LightGBM` under drift without an *adaptive* `XGBoost`/tree baseline (e.g., drift-triggered `XGBoost` refit using the same 300-label budget) leaves open the question: *"Does adaptation gain come from `DNN-BiLSTM` or would drift-triggered `XGBoost` beat `A-DL-IID` at ~440 KB?"*

### CRITICAL DEFECT #5 — Latency Measurement Misattribution & End-to-End Overhead Underreporting
- **Location:** `src/models/adaptive_model.py:72-88, 121` vs `research_paper.md` Section VI & XI.
- **Verified Fact (via direct timing check):**
  - `infer_ms` in `_infer_and_embed()` wraps **ONLY** the INT8 forward pass (lines 72–78), excluding `extract_representation()` (lines 83–87) AND `lf_detector_.detect()` (line 121).
  - Yet `research_paper.md` claimed `0.044 ms/sample` was *"including 128-d embedding extraction"* and claimed total monitoring overhead was *"`<90 ms` per 2,000-flow window"*.
  - Actual measured end-to-end window processing time (INT8 inference + 128-d embedding extraction + KS + PSI + MMD + entropy) on M1 Pro is **`0.178 ms/sample` = `~267 ms` per 1,500-flow window** (`~356 ms` per 2,000-flow window)—**4× higher** than the `<90 ms` claim, though still ~5,600 flows/sec (viable for gateways). The 7× jump inside `infer_ms` (`0.005 ms` static vs `0.034–0.049 ms` hybrid) occurs due to CPU BLAS/cache contention after NumPy/SciPy `detect()` runs.

### CRITICAL DEFECT #6 — Label-Budget Asymmetry & Selective Reporting on CICIDS2017
- On `UNSW_natural_official_shift`, the manuscript emphasizes `A-DL-IID` uses 75% fewer labels than `Periodic` (`300` vs `1,200`).
- On `CICIDS2017_natural_multiday`, `A-DL-IID` consumes **`2,220` labels** (`7.4` adapts)—**2.47× MORE** than `Periodic` (`900` labels, `3.0` adapts) and **19.4% MORE** than `Oracle ADWIN` (`1,860` labels, `6.2` adapts)—yet the manuscript celebrates beating `Periodic` (`+2.53 pp`) and `ADWIN` (`+2.91 pp`) without highlighting the much higher label budget!
- Furthermore, on `UNSW_recurring_regime`, regime switches occurred at `w = 4, 8, 12, 16` (`n_windows // 4 = 4`), **exact multiples of `periodic_interval = 4`**, accidentally synchronizing `Periodic` with every drift point and yielding byte-identical results to `A-DL-IID`!

---

## 3. Manuscript-vs-Code Factual Mismatch Ledger

| Item | Claimed in `research_paper.md` / `.tex` | Verified Actual Code / Config | Severity |
|---|---|---|---|
| UNSW Window Size | `N = 2,000`, 18 windows = `36,000` flows (Sec VI, IX) | `window_size: 1500`, 18 windows = **`27,000` flows** (`configs/experiments.yaml:24`); 300 labels = 1.11% of stream (1.67% of 12 post-drift windows) | **Major** |
| Adaptation Epochs | `adapt_epochs = 8` (Sec VIII.B) | `adapt_epochs: 6` (`configs/experiments.yaml:32`; `8` only in 10-class follow-up) | **Major** |
| Random Forest Trees | `Static Random Forest (200 trees)` (Sec VIII.B) | `n_estimators=100, max_depth=16` (`src/models/baselines.py:58`) | **Major** |
| MMD Subsample Size | `m = 400` (Sec VI) | `max_samples=300` in `detect()` (`detectors.py:199`), `250` in `fit_reference()` (`detectors.py:174`) | **Moderate** |
| Composite Trigger Eq. | `max_m r_m >= 1.5` (all 4 signals) (Sec VII.B) | `(s_mmd >= 1.5) or (s_ks >= 1.5) or (s_ent >= 1.6)` — excludes `s_psi`, uses `1.6` for entropy (`detectors.py:229-231`) | **Major** |
| Recurring Switch Points | `t ∈ {6, 10, 14}` (Sec IX) | `w ∈ {4, 8, 12, 16}` (`drift_simulator.py:139`: `18 // 4 = 4`) | **Major** |
| Replay Eviction Policy | "Reservoir replay" / `ReservoirUpdate` (Sec V–VII) | 50% most-recent + 50% uniform historical class-balanced eviction (`replay.py:49-56`) | **Moderate** |
| Comparative Grid Size | "5 seeds × 7 scenarios × 10 models (340 runs)" | `Static_DL_IID_GA_INT8` omitted on 2 scenarios (`350 - 10 = 340`) | **Major** |
| End-to-End Monitoring Latency | `0.044 ms/sample` (incl. embedding); `<90 ms` / 2,000 flows | `0.044 ms` excludes embedding & `detect()`; actual end-to-end is **`0.178 ms/sample`** (~`267 ms` / 1,500 flows) | **Major** |
| Calibration Formula | "Stationary-calibrated thresholds" | Hardcoded floors (`ks>=0.14, psi>=0.25, mmd>=0.035, ent_z=2.5`) + `8`-split bootstrap + heuristic additive margins (`+0.03, +0.05, +0.015`) (`detectors.py:169-179`) | **Moderate** |

---

## 4. Ablation & Explainability Audit

1. **Ablation 2 Confound & Zero-Effect Component:**
   - `No_Replay_FineTuneOnly` (`run_ablation_and_xai.py:131`) simultaneously disabled replay (`use_replay=False`) **and** proximal regularization (`proximal_lambda=0.0`).
   - `No_Proximal_Lambda0` (`use_replay=True, proximal_lambda=0.0`) yields `88.77%` vs `88.75%` (sudden) and `90.35%` vs `90.43%` (recurring), proving `proximal_lambda = 1e-3` has **no measurable empirical contribution**.
   - `Random_Query_B300` **outperforms** `Uncertainty_Stratified` on sudden covariate shift (`89.34%` vs `88.75%`, FNR `5.73%` vs `6.81%`), contradicting any broad claim that uncertainty-stratified querying is strictly superior.
2. **Ablation 1 Detector Coverage Gap:**
   - Ablation 1 only ran on `stationary`, `sudden_covariate`, and `recurring_regime` (synthetic UNSW shifts)—where `KS_Only`, `PSI_Only`, and `Hybrid_LF` produced **100% identical numbers** (`88.75%` sudden, `90.43%` recurring)! The sole empirical evidence favoring `Hybrid_LF` over `KS_Only`/`Entropy_Only` comes from **single-seed (seed 42) Phase 4** (`drift_degradation_summary.csv`), NOT multi-seed Ablation 1!
3. **XAI Audit Methodological Weaknesses (`run_ablation_and_xai.py:185-240`):**
   - **Sample size:** Only `20` flows (`10` benign, `10` attack) on `1` seed (`42`) of `1` synthetic scenario (`UNSW_sudden_covariate`).
   - **Confounded comparison:** `lime_pre` / `shap_pre` explained `X_exp_pre` (Window 0) with background `X_va[:1000]`, whereas `lime_post_adapt` / `shap_post_adapt` explained **different samples** `X_exp_dr` (Window 6) with a **different background** `w_drift.X[:1000]`! (When holding the explained samples fixed on `X_exp_dr`—comparing `drifted_static` vs `post_adapt`, which was logged but omitted from the manuscript—LIME $\rho = 0.628$, SHAP $\rho = 0.662$, and LIME-vs-SHAP on drifted static was already $\rho = 0.417$, cosine $0.802$, meaning the post-adaptation jump to $\rho = 0.523$, cosine $0.823$ is much smaller than the manuscript's `0.335 → 0.523` framing suggests!)
   - **Severe KernelSHAP undersampling:** `nsamples = 100` for `42` features (`bg_n = 40`) yields high Monte Carlo variance; LIME used `num_samples = 350` (vs default `5,000`).
   - **Positive-vector cosine inflation:** Cosine similarity of non-negative `mean(|attr|)` vectors is mathematically bounded in `[0, 1]` and heavily dominated by the top 2–3 features (`sttl`, `ct_state_ttl`), masking weak full-rank correlation (`SHAP pre-vs-post ρ = 0.318`).
