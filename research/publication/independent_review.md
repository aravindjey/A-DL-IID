# Independent IEEE Journal Peer Review Report

**Manuscript Title:** *An Adaptive and Lightweight Deep Learning Framework for Robust IoT Intrusion Detection Under Evolving Network Traffic Distributions*
**Files Reviewed:** `research/manuscript/research_paper.md` and `research/manuscript/research_paper.tex`
**Reviewer Persona:** Senior IEEE Associate Editor & Cybersecurity / ML Referee
**Recommendation:** **MAJOR REVISION**

---

## 1. Overall Assessment

The manuscript addresses a timely, practically important problem in IoT cybersecurity: post-deployment degradation of lightweight, quantized deep learning Intrusion Detection Systems (IDS) under evolving traffic distributions. Its strongest asset is a **forensic, reproducible code audit** of Khan *et al.*'s `DL-IID` (*IEEE Access*, 2025), coupled with an end-to-end engineering evaluation of a dual-precision (`FP32 shadow ↔ INT8 edge`) adaptive lifecycle across UNSW-NB15 and multi-day CICIDS2017—including candid negative results on static GA pruning, zero-label pseudo-labeling, and ultra-rare 10-class attack scarcity.

However, **in its current form, the manuscript is NOT ready for publication** and would receive a **Major Revision (or Reject-and-Resubmit)** at *IEEE Access*, *IEEE IoT Journal*, or *JISA*. A rigorous audit against the accompanying source code, configurations, and logs uncovered **six substantive scientific/methodological defects** alongside **ten factual manuscript-vs-code mismatches** and **missing foundational citations**.

---

## 2. Major Technical Issues (Rejection Risks)

### M1. Software Bug Disabling Cooldown & Pre-Drift Triggering on Gradual/CICIDS Streams
Inspection of `src/drift/detectors.py:183` and `src/models/adaptive_model.py:181` reveals that refreshing the reference window after an adaptation calls `fit_reference(..., calibrate_thresholds=False)`, which **resets `windows_since_alarm_ = 999`** (completely disabling `cooldown_windows = 1`) and collapses `ent_std_ref_` to `std(ent_ref)/sqrt(500)`. Consequently, in seed-42 trajectories, `A-DL-IID` fired on **10 consecutive windows (`0..9`)** of `UNSW_gradual_covariate` (including 6 pre-drift windows `0..5` due to a nonzero logistic tail at `w=0`) and on consecutive windows `0→1` and `13→14` of `CICIDS2017_natural_multiday`. This invalidates the claimed cooldown mechanism and contradicts the blanket *"0.0% stationary false alarms"* claim on chronological CICIDS2017 `Wed_InDist`.

### M2. Validation-Pool Overlap / Leakage in Synthetic UNSW-NB15 Streams
In `run_comparative_experiments.py` and `run_ablation_and_xai.py`, `X_va` (`35,069` rows) simultaneously serves as (i) early-stopping validation data, (ii) drift reference & labeled replay-buffer initialization (`4,000` labeled rows = **11.41%** of `X_va`), and (iii) the sampling pool for all 18 stream windows (`27,000` flows drawn independently with replacement across windows). While the two real-world natural-shift experiments (`UNSW_natural_official_shift` post-drift on disjoint `X_te` and `CICIDS2017_natural_multiday` disjoint chronological chunks) are free of train/val leakage, **all four synthetic UNSW streams (`stationary`, `sudden`, `gradual`, `recurring`) suffer 11.4% replay-to-stream row overlap and 4.3% inter-window duplicate overlap**. The data must be partitioned into three strictly disjoint subsets (`train` / `val+ref` / `disjoint stream chunks`).

### M3. Triple-Confounded `UNSW_unseen_attack_emergence` Scenario
Section IX frames `UNSW_unseen_attack_emergence` as pure real concept drift (6 withheld attack families). Code inspection (`drift_simulator.py:228-232`) reveals `shift_benign_after_t0=True` also injects an **undisclosed `0.55`-intensity synthetic covariate shift on 1/3 of features** on top of crossing from the official train capture (`Xk_va`) to the official test capture (`Xk_te`). Reviewers cannot distinguish whether label-free drift detection succeeded due to unseen attack semantics or the artificial covariate shift. Pure unseen-attack emergence (`shift_benign_after_t0=False`) must be evaluated separately.

### M4. Unfair `Streaming_River_HAT` Baseline & Missing Adaptive GBDT Competitor
`Streaming_River_HAT` (`baselines.py:110`) is warm-started on only `4,000` samples (`2.85%` of UNSW training data) versus `140,272` samples (`100%`) for `DL-IID` and GBDTs, explaining its weak `81.5%` stationary baseline. Meanwhile, `XGBoost` (`441 KB`) and `LightGBM` (`518 KB`) are evaluated *only* in static mode—without an **adaptive drift-triggered GBDT baseline** (refitting `XGBoost`/`LightGBM` on the same 300-label budget) to test whether `DNN-BiLSTM` is genuinely superior to a lightweight adaptive tree ensemble at gateway scale.

### M5. Missing Multiple-Comparison Control, Missing Baselines in Stats Table, and $n=5$ Wilcoxon Limit
- **42 paired $t$-tests** are reported with zero multiplicity correction. Under global Holm–Bonferroni (`Holm-42`), `A-DL-IID` vs. `Static DL-IID`/`XGBoost`/`LightGBM` on CICIDS2017 and UNSW Official Shift remain strongly significant ($p \le 0.010$), **but** `A-DL-IID` vs. `Periodic` (sudden, $p_{\text{Holm-6}}=0.165$) and vs. `Oracle ADWIN` (recurring, $p_{\text{Holm-6}}=0.155$; CICIDS2017, $p_{\text{Holm-42}}=0.206$) lose family-wise significance.
- `Static_RandomForest` (which actually edges out `A-DL-IID` on sudden `88.09%` vs `87.92%` and recurring `91.06%` vs `89.93%`) was omitted from `statistical_tests.csv`.
- With $n=5$ seeds, two-sided Wilcoxon can never reach $p<0.05$ (`min = 0.0625`). Expanding to $n=10$ seeds resolves non-parametric power cleanly.
- Effect sizes must be labeled paired **$d_z$** (with Hedges' $g_z$ small-sample correction).

### M6. Incomplete Comparative Grid (`340` vs `350`), Confounded Ablation 2, and Weak XAI Audit
- **340 vs 350:** `Static_DL_IID_GA_INT8` was silently omitted on `CICIDS2017_natural_multiday` and `UNSW_unseen_attack_emergence`.
- **Ablation 2:** `No_Replay_FineTuneOnly` turned off both replay AND `proximal_lambda`; `proximal_lambda=1e-3` shows **zero measurable gain** (`-0.02` to `+0.08 pp`), and `Random_Query_B300` beats `Uncertainty_Stratified` on sudden shift (`89.34%` vs `88.75%`).
- **Ablation 1:** Never ran on natural shifts (`UNSW_natural_official_shift` or `CICIDS2017`), leaving multi-signal superiority supported only by single-seed Phase 4.
- **XAI Audit:** 20 samples, 1 seed, 1 synthetic shift, severe KernelSHAP undersampling (`nsamples=100` for 42 features), mismatched backgrounds/instances across pre vs. post comparisons, weak SHAP rank correlation ($\rho=0.318$), and inflated positive-vector cosine similarity.

---

## 3. Section-by-Section Manuscript Critique

- **Title:** Clear and appropriate; consider inserting *"Quantized"* or *"Audit and"* if positioning around empirical systems contribution (e.g., *"A-DL-IID: Auditing and Adapting Lightweight Quantized Deep Learning for IoT Intrusion Detection Under Evolving Traffic Distributions"*).
- **Abstract:** Overly dense (single ~330-word block—*IEEE Access* recommends 150–250 words). Contains unsupported *"0.0% stationary false alarms"* without qualifying CICIDS2017, omits CICIDS2017's 2,220-label cost, and overstates XAI findings.
- **Section I (Introduction):** Well-motivated; clearly states 1 primary and 7 secondary research questions. Needs explicit bullet list separating **reproduced `DL-IID` components** vs. **new `A-DL-IID` contributions**.
- **Section II (Related Work):** Comprehensive and current through 2026 (`AOC-IDS`, `ReCDA`, `Li et al. 2026`, `DRIFT-CL`, `GDD-MKA`, `HECATE-IDS`, `Xu et al. 2026`, `Oladipupo et al. 2026`). Fix mis-citation of `[42]` (Al Rawajbeh *et al.*) in II.D.
- **Section III (Research Gap):** Strong comparative framing against adversarial and cross-dataset directions, but soften G4 (XAI) unless XAI audit is substantially expanded.
- **Sections IV–VII (Formulation, Methodology, Architecture, Math):**
  - **Fix 6 exact code mismatches:** `N=1,500` (UNSW) not `2,000`; `adapt_epochs=6` not `8`; `m=300` not `400`; trigger rule excludes `s_psi` and uses `s_ent >= 1.6` (not `max_m r_m >= 1.5`); replay is 50/50 recency-historical (not Vitter's reservoir); disclose hardcoded threshold floors (`0.14/0.25/0.035/2.5`) and heuristic weights (`0.30/0.20/0.30/0.20`).
  - **Missing equations/algorithms:** Add a formal **Algorithm 1 (`A-DL-IID` Prequential Monitoring & Atomic Re-Quantization Loop)** and explicit mathematical definitions of the **evaluation metrics** (Macro-F1, FPR, FNR, degradation $\Delta_{\text{deg}}$, recovery time $T_{\text{rec}}$, and forgetting) currently missing from Section VII!
- **Sections VIII–IX (Setup & Datasets):**
  - Fix `RF 100 trees` (not 200), UNSW `27,000` flows (not 36,000), recurring switch points `{4, 8, 12, 16}` (not `{6, 10, 14}`), and disclose fixed CICIDS2017 chronological split across seeds.
  - Clearly distinguish **true IoT datasets** (RF Fingerprinting, CICIoMT2024 log audit) from **enterprise/general network benchmarks** (UNSW-NB15, CICIDS2017); overclaiming "IoT" without a genuine live IoT packet/flow adaptation dataset (e.g., `TON_IoT` or `CICIoT2023` or `Edge-IIoTset`) is a major reviewer vulnerability!
- **Sections X–XII (Results, Comparison, Ablations):**
  - **Strongest parts:** Table I (`D1–D10` code audit), Table II (leakage impact), Table III (honest 10-class minority scarcity).
  - **Fix latency misreporting:** Report both pure INT8 inference (`0.005–0.006 ms/sample`) AND true end-to-end monitoring latency (`~0.178 ms/sample`, `~267 ms` per 1,500-flow window), and fix the false claim that `0.044 ms` included embedding extraction.
  - **Fix selective label reporting:** Explicitly discuss why `A-DL-IID` used 2,220 labels vs. 900 (`Periodic`) and 1,860 (`Oracle ADWIN`) on CICIDS2017.
  - **Sync `.md` and `.tex`:** `research_paper.tex` compressed 20 sections into 11 sections, dropped `[42]`, dropped Tables I, II, III, V, VI, and dropped 9 of the 15 figures! A journal LaTeX submission must be the **complete** paper, not an abridged summary.
- **Sections XIII–XVII (Discussion, Limitations, Threats, Conclusion, Future Work):** Refreshingly honest on negative findings, but must add the newly audited limitations (gateway RAM vs MCU, CICIDS2017 label budget, absence of hardware IoT testbed & native IoT flow adaptation dataset).
- **Section XVIII (References):** Add 6 missing foundational citations (Gretton 2012, Lundberg & Lee 2017, Page 1954, Kirkpatrick 2017, Nguyen 2023, Engelen 2021) and verify all volume/page numbers via CrossRef BibTeX.
