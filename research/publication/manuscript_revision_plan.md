# Manuscript Revision Plan & Minimal Scientifically Sufficient Experiment Plan

**Audit Date:** 2026-12-08
**Goal:** Move `A-DL-IID` from **`C. MAJOR REVISION REQUIRED`** to **`A. READY FOR SUBMISSION`** at *IEEE Access* or *Journal of Information Security and Applications (JISA)* with the smallest scientifically sufficient set of code fixes, targeted experiments, and manuscript edits.

---

## 1. Priority 0 — Mandatory Code & Bug Fixes (Before Re-Running Any Experiment)

*Important: Back up original `results/` and `research/experiments/` into `results_v1_backup/` before overwriting anything.*

1. **Fix Cooldown Reset & Entropy-Std Collapse Bug (`src/drift/detectors.py:183` & `src/models/adaptive_model.py:181`):**
   - Add a `reset_cooldown: bool = True` parameter to `HybridLabelFreeDriftDetector.fit_reference()`. When refreshing reference statistics post-adaptation (`adaptive_model.py:181`), pass `reset_cooldown=False` (preserving `windows_since_alarm_ = 0` so `cooldown_windows >= 1` is genuinely enforced!) AND preserve the calibrated window-level `ent_std_ref_` (do not overwrite it with `std(ent_ref)/sqrt(500)`).
   - **Why Mandatory:** Eliminates the bug that caused 10 consecutive adaptations (`w=0..9`) on `UNSW_gradual_covariate` and consecutive `0→1`, `13→14` triggers on `CICIDS2017_natural_multiday`.
2. **Fix Strict 3-Way Disjoint Splitting for Synthetic UNSW Streams (`experiments/adaptive/run_comparative_experiments.py` & `experiments/ablation/run_ablation_and_xai.py`):**
   - Split UNSW training data into **three strictly disjoint partitions**: `train` (70%), `val_and_ref` (15%, for early stopping + `X_ref_` + replay seeding), and `stream_pool` (15% $\approx 26{,}300$ rows, sliced **without replacement** into disjoint chronological windows!).
   - For `UNSW_natural_official_shift`, slice `X_te` (`82,332` rows) **without replacement** into strictly disjoint test windows (`0.0%` inter-window overlap).
   - **Why Mandatory:** Completely eliminates the 11.4% replay-to-stream row overlap and 4.3% inter-window duplicate leakage in synthetic UNSW scenarios.
3. **Fix Pre-Drift Logistic Tail in `UNSW_gradual_covariate` (`src/drift/drift_simulator.py:127`):**
   - Set `intensity = 0.0` strictly for `w < t0`, then ramp smoothly from `0` to `1.6` for `w >= t0`.
   - **Why Mandatory:** Prevents false "pre-drift" perturbations at `w=0..5`.
4. **Fix End-to-End Timing Instrumentation (`src/models/adaptive_model.py`):**
   - Log three separate explicit timings per window: (i) `int8_infer_ms_per_sample`, (ii) `embed_ms_per_sample`, and (iii) `drift_monitor_ms_per_sample` (so total end-to-end monitoring latency `~0.178 ms/sample` is reported transparently alongside `0.005–0.006 ms` pure INT8 inference).
   - Skip `extract_representation` in `static`, `periodic`, and `supervised_adwin` modes so those baselines aren't penalized in wall-clock benchmarking.
5. **Fix Confounded Ablation 2 (`run_ablation_and_xai.py:131`):**
   - Ensure `No_Replay_FineTuneOnly` keeps `proximal_lambda=1e-3` (changing ONLY `use_replay=False`) and add `No_Replay_No_Proximal` separately if desired—or remove `proximal_lambda` from the architecture entirely if it provides zero gain across clean runs.

---

## 2. Priority 1 — Smallest Scientifically Sufficient Re-Experiment Plan

*(Estimated total compute on Apple M1 Pro CPU: ~45–75 minutes total. Do NOT launch until user approves backup & re-run.)*

| Exp ID | Targeted Experiment | Exact Scientific Justification | Scope & Estimated Runtime |
|---|---|---|---|
| **E1** | **Clean 10-Seed Comparative Re-Run** (Fixed cooldown + 3-way disjoint UNSW pools + complete GA grid + fair `River HAT` + **Adaptive `XGBoost` baseline**) | (i) Fixes cooldown bug & synthetic UNSW overlap; (ii) $n=10$ seeds lowers exact two-sided Wilcoxon floor from `0.0625` to **`0.00195`**, enabling valid non-parametric + Holm-corrected inference; (iii) warms up `River HAT` on **100% of training data** (or at least 50k flows, clearly matched); (iv) adds **drift-triggered `Adaptive XGBoost`** (refit on the exact same 300-label budget!) to answer whether neural adaptation beats an adaptive GBDT; (v) includes `Static_RandomForest` and `Static_MLP` in `statistical_tests.csv`; (vi) resolves `340 vs 350` by either running GA on all 7 scenarios or cleanly stating GA is evaluated on the 5 full-UNSW scenarios. | 10 seeds × 7 scenarios (~25–35 min on M1 Pro) |
| **E2** | **De-Confounded Unseen-Attack Concept Drift (`shift_benign_after_t0=False`)** | Isolates **pure unseen-attack real concept drift** (6 withheld attacks, zero synthetic covariate shift, same-capture vs. cross-capture) from the triple-confounded stream currently in `run_comparative_experiments.py`. | 10 seeds × 1 scenario (~4 min) |
| **E3** | **Ablation 1 on Both Natural Shifts (`UNSW_natural_official_shift` + `CICIDS2017_natural_multiday`) + Clean Ablation 2** | Currently multi-signal detector complementarity (`Hybrid` vs `KS_Only` vs `Entropy_Only`) is supported only by 1-seed Phase 4; running Ablation 1 across 5–10 seeds on both natural shifts makes the detector fusion claim statistically airtight. Also re-runs de-confounded Ablation 2. | 5 seeds (~8 min) |
| **E4** | **Strengthened, Unconfounded XAI Audit** | Expand from 20 samples / 1 seed / `nsamples=100` to **`100` balanced flows across 3 seeds** on **both** `UNSW_natural_official_shift` (real shift) and `UNSW_sudden_covariate`, holding the **exact same 100 test flows and identical reference background** fixed when comparing `Static_Drifted` vs `Post_Adapted` models, with `nsamples=500` KernelSHAP and `num_samples=1000` LIME, plus **rank-based metrics** (Kendall $\tau$, Spearman $\rho$, Top-5/Top-10 Jaccard, and faithfulness/deletion AUC) rather than inflated positive-vector cosine similarity. | 3 seeds × 100 flows (~10 min) |
| **E5** *(Optional, Strong Bonus for IoT Venues)* | **One Native IoT Dataset Validation** (e.g., `TON_IoT` Network or `Edge-IIoTset` or `CICIoT2023` compact public subset) | Directly closes the #1 external-validity objection (*"UNSW-NB15 and CICIDS2017 are enterprise/general benchmarks, not native IoT protocols"*). Strongly recommended if targeting *JISA* or *IEEE Access* IoT reviewers. | 5 seeds × 1 natural IoT stream (~10 min) |

---

## 3. Priority 2 — Mandatory Manuscript Revisions (`research_paper.md` & `research_paper.tex`)

1. **Synchronize Every Number & Equation to Actual Code (Zero Discrepancies):**
   - Fix UNSW window size (`1,500`, 27,000 flows), `adapt_epochs` (`6`), `RandomForest` (`100` trees), MMD subsample (`m = 300`), recurring transition windows (`w ∈ {4, 8, 12, 16}`), composite trigger equation (matching `detectors.py` verbatim), hardcoded calibration floors, and recency-balanced 50/50 replay terminology.
   - Report **both** pure INT8 inference latency (`~0.005–0.006 ms/sample`) AND true end-to-end monitoring latency (`~0.178 ms/sample`, `~267 ms/window`) with full breakdown.
   - Add **Algorithm 1** (complete prequential monitoring, querying, replay, and atomic INT8 re-quantization pseudocode) and explicit equations for all evaluation metrics ($\Delta_{\text{deg}}$, $T_{\text{rec}}$, forgetting, FPR/FNR).
2. **Reframe Novelty Honestly & Remove Unsupported Claims:**
   - Position paper clearly as an **Empirical Audit, Lightweight Systems Architecture, and Non-Stationary Evaluation Study** (do NOT claim novel drift test statistics or novel proximal continual learning theory).
   - Remove or downgrade `proximal_lambda` if clean E3 confirms zero effect; honestly note `Random_Query` matches or edges out `Uncertainty_Stratified` on sudden shift.
   - Explicitly report label-budget trade-offs on **both** UNSW (saves 75% labels vs Periodic) **and** CICIDS2017 (uses more labels than Periodic/ADWIN if still true after cooldown fix!).
   - Qualify false-alarm rate per dataset (`UNSW_stationary` vs `CICIDS2017 Wed_InDist`).
3. **Upgrade Statistical Reporting:**
   - Report within-scenario **Holm–Bonferroni** and global **BH-FDR** adjusted $p$-values, paired Cohen's **$d_z$** + Hedges' **$g_z$**, exact Wilcoxon $p$-values (meaningful at $n=10$), and include **all** baselines (`RandomForest`, `MLP`, `Adaptive XGBoost`) in Table V.
4. **Fix Citations & Bibliography:**
   - Export official CrossRef/IEEE Xplore BibTeX for all references to verify every volume, issue, page number, and issue year.
   - Add the **6 missing foundational citations** (Gretton 2012, Lundberg & Lee 2017, Page 1954, Kirkpatrick 2017, Nguyen 2023, Engelen 2021) + XGBoost/LightGBM/River/Holm citations.
   - Fix `[42]` (Al Rawajbeh *et al.*, 2025) placement and restore it in `research_paper.tex`.
5. **Bring `research_paper.tex` to 100% Parity with `research_paper.md`:**
   - Format `research_paper.tex` using the official **IEEE Access** (`ieeeaccess.cls`) or **Elsevier JISA** (`elsarticle.cls`) template with ALL tables, ALL figures, Algorithm 1, complete bibliography, author bios/ORCID placeholders, and required **AI-assistance disclosure** in Acknowledgments (if applicable under publisher policy).
   - Trim Abstract to **180–230 words** (crisp IEEE style).
