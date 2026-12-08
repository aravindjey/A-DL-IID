# PUBLICATION READINESS REPORT — `A-DL-IID`

**Project:** *An Adaptive and Lightweight Deep Learning Framework for Robust IoT Intrusion Detection Under Evolving Network Traffic Distributions (`A-DL-IID`)*
**Audit Date:** 2026-12-08
**Audit Scope:** Full forensic inspection of manuscript (`.md` & `.tex`), source code (`src/`, `experiments/`, `configs/`), raw logs (`results/logs/*.json`, `results/tables/*.csv`, `research/experiments/experiment_results.csv`, `research/drift/drift_degradation_summary.csv`, `research/reproduction/baseline_results.csv`), 57-paper literature database, and 2025–2026 journal guidelines.

---

## 1. FINAL EDITORIAL VERDICT

### **VERDICT: `C. MAJOR REVISION REQUIRED`**

**Summary Justification:**
`A-DL-IID` is **scientifically salvageable and rests on a genuine, publishable empirical and systems-engineering core**—specifically:
1. A 100% verified, high-impact **forensic reproducibility audit (`D1–D10`)** of Khan *et al.* (*IEEE Access*, 2025) exposing target/identifier leakage and majority-class collapse;
2. Strong, **global-Holm-42-significant gains ($p \le 0.010$)** on the two cleanest, leak-free natural-shift streams (`CICIDS2017_natural_multiday`: `+9.51 pp` vs Static `DL-IID`, $p_{\text{Holm-42}} = 0.00071$; `UNSW_natural_official_shift`: `+4.38 pp`, FPR `28.19% → 15.92%`, $p_{\text{Holm-42}} = 0.00239$, using only 300 labels = 1.11% of stream) inside a verified **94–151 KB** INT8 deployment footprint with `<10 ms` atomic re-quantization; and
3. Valuable **honest negative empirical findings** (offline GA pruning shift fragility, zero-label pseudo-labeling failure, and ultra-rare `<0.1%` 10-class attack scarcity).

**However, submitting the current manuscript as-is would result in Major Revision or Rejection** due to **eight concrete, verifiable defects** uncovered during our independent code and statistical audit. None require abandoning the project, and all can be cleanly resolved via the ~1-hour targeted revision plan in `manuscript_revision_plan.md`.

---

## 2. Verified Rejection-Risk Issues (Evidence-Backed)

| Priority | Defect Category | Verified Forensic Evidence | Companion Audit File |
|---|---|---|---|
| **P0 (Blocker)** | **Cooldown Reset Bug & Pre-Drift Triggering** | `detectors.py:183` sets `windows_since_alarm_ = 999` inside `fit_reference()`, which `adaptive_model.py:181` calls after every adaptation—**disabling `cooldown_windows=1`** and shrinking `ent_std_ref_`. Seed-42 logs show `A-DL-IID` fired on **10 consecutive windows `0..9`** of `UNSW_gradual_covariate` (6 before `t0=6` due to nonzero logistic tail) and consecutive `0→1`, `13→14` on `CICIDS2017_natural_multiday` (contradicting blanket *"0.0% stationary FAR"*). | `experimental_integrity_audit.md` |
| **P0 (Blocker)** | **Validation-Pool Overlap in Synthetic UNSW Streams** | `X_va` (`35,069` rows) is simultaneously used for early stopping, `replay_buffer_` initialization (`4,000` labeled rows = **11.41% overlap**), and independent per-window sampling across 18 synthetic windows (**4.28%** pairwise window overlap). *(Natural `UNSW_official` post-drift `X_te` and chronological `CICIDS2017` are clean of train/val leakage.)* | `experimental_integrity_audit.md` |
| **P0 (Blocker)** | **Triple-Confounded Unseen-Attack Scenario** | `drift_simulator.py:228-232` passes `shift_benign_after_t0=True`, injecting an **undisclosed `0.55` synthetic covariate shift** on top of official `train → test` capture shift and 6 withheld attacks—preventing clean separation of real concept drift from covariate shift. | `experimental_integrity_audit.md` |
| **P0 (Blocker)** | **Unfair `River HAT` Baseline & Missing Adaptive GBDT** | `baselines.py:110` caps `River HAT` warm-start at `4,000` flows (**2.85%** of UNSW train) vs. `140,272` flows (**100%**) for `DL-IID`/GBDTs, artificially inflating effect sizes (`d_z = 38.77`). Meanwhile, `XGBoost`/`LightGBM` are evaluated only statically, omitting a fair drift-triggered adaptive GBDT comparison. | `experimental_integrity_audit.md`, `independent_review.md` |
| **P1 (Major)** | **Uncorrected Multiplicity, $n=5$ Wilcoxon Floor & Missing Baselines** | Zero multiple-comparison correction across 42 tests; `A-DL-IID` vs `Periodic` (sudden) and vs `Oracle ADWIN` (recurring) **fail** Holm-6, BH-42, and Holm-42; vs `Oracle ADWIN` (CICIDS) fails Holm-42 (`p=0.206`); `Static_RandomForest` (which beats `A-DL-IID` on sudden/recurring at 21.7 MB) was omitted from `statistical_tests.csv`; $n=5$ pins exact Wilcoxon $p \ge 0.0625$; effect sizes must be labeled paired **$d_z$** / Hedges' **$g_z$**. | `statistical_reaudit.md` |
| **P1 (Major)** | **Ten Manuscript-vs-Code Factual Mismatches & `340 vs 350` Omission** | `340` runs occurred because `Static_DL_IID_GA_INT8` was silently omitted on 2 of 7 scenarios (`350 - 10 = 340`). Manuscript misstates UNSW `window_size` (`2,000` vs `1,500`), `adapt_epochs` (`8` vs `6`), `RF` trees (`200` vs `100`), MMD subsample (`400` vs `300`), trigger rule (`max_m r_m >= 1.5` vs excluding `s_psi` & `s_ent >= 1.6`), recurring switches (`{6,10,14}` vs `{4,8,12,16}`), replay policy ("reservoir" vs 50/50 recency-historical), end-to-end latency (`0.044 ms` misattributed vs actual **`0.178 ms/sample`** / `~267 ms` per window), and omits CICIDS2017's 2,220-label cost vs Periodic's 900. | `experimental_integrity_audit.md`, `independent_review.md` |
| **P1 (Major)** | **Weak/Confounded Ablations & XAI Audit** | Ablation 2 confounded `No_Replay` with `proximal_lambda=0`, while `proximal_lambda=1e-3` shows **zero gain** (`-0.02` to `+0.08 pp`); `Random_Query` beats `Uncertainty_Stratified` on sudden shift (`89.34%` vs `88.75%`); Ablation 1 never ran on natural shifts; XAI used 20 flows / 1 seed / `nsamples=100` KernelSHAP / mismatched backgrounds / inflated positive cosine (SHAP $\rho = 0.318$ is weak). | `experimental_integrity_audit.md`, `novelty_audit.md` |
| **P1 (Major)** | **Missing Foundational Citations & `.tex`/`.md` Parity Gap** | 0 fabricated DOIs (52/52 valid), **but** 6 core foundational citations are missing (Gretton 2012, Lundberg & Lee 2017, Page 1954, Kirkpatrick 2017, Nguyen 2023, Engelen 2021), `[42]` is mis-cited in `.md` and dropped in `.tex`, and `research_paper.tex` is an abridged 11-section summary missing 5 tables and 9 figures. | `citation_verification.md`, `independent_review.md` |

---

## 3. Facts Verified vs. Unverified Assumptions Separated

- **Verified Facts (Checked Directly Against Code & Raw Logs):**
  - All 52 manuscript DOIs resolve to real papers in OpenAlex (`literature_database.csv`).
  - All 68 means/SDs/CIs in `comparative_summary.csv` and all 42 raw $t$-tests/$d_z$ in `statistical_tests.csv` match `experiment_results.csv` to $\le 10^{-13}$.
  - Phase 3 forensic discrepancies `D1–D10` in `external/DL-IID` and INT8 compression sizes (`94.2–150.7 KB`, `<10 ms` swap) are directly verified.
  - Both natural-shift streams (`UNSW_natural_official_shift` post-drift `X_te` and `CICIDS2017_natural_multiday` disjoint chronological days) are free of train/val leakage and survive strict global Holm-42 correction against Static `DL-IID`, `XGBoost`, and `LightGBM`.
- **Assumptions / Unverified Claims (Must Be Bounded or Tested):**
  - *"Generalizes to physical IoT edge deployments"* — **Unverified assumption:** All dynamic adaptation experiments ran on enterprise/general tabular benchmarks (UNSW-NB15, CICIDS2017) on an Apple M1 Pro desktop, not on a physical ARM IoT gateway or native IoT protocol capture (e.g., `TON_IoT`/`Edge-IIoTset`).
  - *"Immediate oracle labels available upon drift alarm"* — **Modeling assumption:** Delayed or noisy SOC labels are not yet simulated.
  - *"Multi-signal fusion beats single detectors statistically"* — **Currently only single-seed Phase 4 evidence**, not yet validated across multi-seed Ablation 1 on natural shifts.

---

## 4. Recommended Publication Strategy

1. **Execute Priority 0 & Priority 1** in `manuscript_revision_plan.md` (~1 hour total compute after backing up v1 results; zero fundamental architecture redesign required).
2. **Position Novelty Honestly:** Frame the paper as a **Forensic Reproducibility Audit + Lightweight Quantized Adaptive Systems Architecture + Honest Empirical Trade-Off Study**—not an algorithmic drift-detection breakthrough.
3. **Target Venue:**
   - **Primary OA Target:** ***IEEE Access*** (direct continuity with Khan *et al.* 2025, Komarchesqui *et al.* 2026, and Li *et al.* 2026; no page limit/overlength fees; \$2,160 APC or institutional waiver; requires ORCID, Graphical Abstract, and AI-tool disclosure).
   - **Primary \$0 Subscription Target:** ***Journal of Information Security and Applications (JISA, Elsevier)*** (Q1, JIF ~4.4; strong engineering security fit; strongly advise adding 1 native IoT dataset stream E5).
   - **Avoid:** *Computers & Security* (active ML-IDS scope moratorium), *IEEE IoT Journal* (requires physical IoT hardware testbed + \$175/page overlength fees past 8 pages), and *ESWA* (~11% acceptance rate, high algorithmic novelty bar).

---

## 5. Complete Audit Deliverables Index (`research/publication/`)

1. [PUBLICATION_READINESS_REPORT.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/PUBLICATION_READINESS_REPORT.md) — Consolidated verdict (`C. MAJOR REVISION REQUIRED`) & executive synthesis.
2. [independent_review.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/independent_review.md) — Full IEEE peer review covering Sections I–XVIII.
3. [novelty_audit.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/novelty_audit.md) — Component-level novelty decomposition & 2023–2026 competitive matrix.
4. [experimental_integrity_audit.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/experimental_integrity_audit.md) — `340 vs 350` proof, cooldown bug, validation overlap, unseen-attack confound, latency audit, ablation & XAI critique.
5. [statistical_reaudit.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/statistical_reaudit.md) — Independent recalculation of 42 paired tests, Holm-6/Holm-42/BH-42 corrections, Shapiro–Wilk normality, Hedges' $g_z$, and $n=5$ Wilcoxon floor.
6. [citation_verification.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/citation_verification.md) — Automated + manual audit of all 52 `.md` / 51 `.tex` citations and 6 missing foundational references.
7. [manuscript_revision_plan.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/manuscript_revision_plan.md) — Prioritized code-fix, minimal re-experiment plan (E1–E5), and manuscript rewrite guide.
8. [journal_venue_comparison.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/journal_venue_comparison.md) — Evidence-backed comparison of *IEEE Access*, *JISA*, *IEEE IoT-J*, *Computers & Security*, and *ESWA*.
9. [submission_readiness_checklist.md](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/submission_readiness_checklist.md) — Actionable pre-submission verification checklist.
