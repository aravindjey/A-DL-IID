# Journal Submission Readiness Checklist (`A-DL-IID`)

**Audit Date:** 2026-12-08
**Target Venues:** *IEEE Access* (Primary OA) / *Journal of Information Security and Applications (JISA)* (Primary Free-to-Publish Subscription)
**Current Status:** **NOT YET READY** — Complete every unchecked `[ ]` box before submission.

---

## 1. Codebase & Scientific Integrity Fixes
- [ ] Back up v1 experimental results (`results/` and `research/experiments/`) prior to revision re-runs.
- [ ] Fix cooldown reset bug in `src/drift/detectors.py:183` (`reset_cooldown=False` on post-adaptation `fit_reference()`) and preserve calibrated `ent_std_ref_`.
- [ ] Fix synthetic UNSW 3-way disjoint partitioning (`train` / `val+ref` / `stream_pool` sliced without replacement) to eliminate 11.4% replay-to-stream overlap.
- [ ] Slice `UNSW_natural_official_shift` `X_te` windows without replacement (0.0% inter-window overlap).
- [ ] Set `UNSW_gradual_covariate` `intensity = 0.0` strictly for `w < t0` (remove pre-drift logistic tail).
- [ ] De-confound `UNSW_unseen_attack_emergence` by evaluating `shift_benign_after_t0=False` (pure unseen attacks without injected synthetic covariate shift).
- [ ] Instrument separate timings for `int8_infer_ms`, `embed_ms`, and `drift_monitor_ms` (and skip embedding extraction in non-MMD baselines).
- [ ] De-confound Ablation 2 (`No_Replay_FineTuneOnly` keeps `proximal_lambda` fixed) and decide whether to retain or prune zero-effect `proximal_lambda`.

## 2. Targeted Experimental Strengthening
- [ ] Expand main comparative suite to **$n = 10$ seeds** (enabling exact two-sided Wilcoxon $p \ge 0.00195$).
- [ ] Train `Streaming_River_HAT` on full/fair initial training data (not 4,000-row 2.8% cap).
- [ ] Add a **drift-triggered `Adaptive XGBoost`** baseline (same 300-label budget) for fair adaptive-vs-adaptive comparison.
- [ ] Resolve the `340 vs 350` grid gap (either run GA on all 7 scenarios or explicitly document the exact 5-scenario GA subset in text & tables).
- [ ] Run multi-seed Ablation 1 (single detectors vs Hybrid) on **both natural shifts** (`UNSW_natural_official_shift` and `CICIDS2017_natural_multiday`).
- [ ] Re-run XAI audit on `100` balanced flows × `3` seeds with matched backgrounds/instances, `nsamples=500` KernelSHAP, `num_samples=1000` LIME, and faithfulness/rank metrics.
- [ ] *(Recommended for IoT focus)* Add 1 native IoT network dataset stream (e.g., `TON_IoT` or `Edge-IIoTset`).
- [ ] Re-generate all 15 figures (`results/figures/fig01..fig15*.png`) from updated v2 logs and verify every label/legend visually.

## 3. Statistical & Reporting Rigor
- [ ] Include **all** baselines (`RandomForest`, `MLP`, `Adaptive XGBoost`, `GA`) in `results/tables/statistical_tests.csv`.
- [ ] Apply and report **within-scenario Holm–Bonferroni** and **global BH-FDR** adjusted $p$-values alongside raw $p$-values.
- [ ] Label effect sizes explicitly as **paired Cohen's $d_z$** and report small-sample **Hedges' $g_z$**.
- [ ] Report label budgets symmetrically across ALL scenarios (including CICIDS2017 and gradual drift).
- [ ] Report both pure INT8 inference latency (`~0.006 ms`) and true end-to-end monitoring latency (`~0.178 ms`), plus total gateway RAM (`~1.1 MB` vs `94–151 KB` edge binary).

## 4. Manuscript Alignment & Bibliography
- [ ] Verify 100% alignment between `research_paper.md`, `research_paper.tex`, `configs/*.yaml`, and CSV logs (`window_size`, `adapt_epochs`, `RF trees`, `m`, trigger equation, recurring switch points, replay eviction name).
- [ ] Trim Abstract to 180–230 words; explicitly separate reproduced `DL-IID` vs. proposed `A-DL-IID` components in Section I.
- [ ] Add formal **Algorithm 1** and mathematical definitions of all evaluation metrics.
- [ ] Export official CrossRef / IEEE Xplore BibTeX for all references; verify every volume, issue, page span, and official issue year.
- [ ] Add 6 missing foundational citations (Gretton 2012, Lundberg & Lee 2017, Page 1954, Kirkpatrick 2017, Nguyen 2023, Engelen 2021) + XGBoost, LightGBM, River, Holm.
- [ ] Fix `[42]` (Al Rawajbeh *et al.*, 2025) placement and ensure 100% parity between `.md` and `.tex` (all tables, all figures, all sections).

## 5. Publisher Administrative Compliance (*IEEE Access* / *JISA*)
- [ ] Format `.tex` in official target template (`ieeeaccess.cls` or `elsarticle.cls`) and compile cleanly to PDF with zero LaTeX warnings/overfull boxes.
- [ ] Prepare **Graphical Abstract** (*IEEE Access*: 660×295 px JPG <45 KB; *JISA*: high-res summary graphic) and Research Highlights (if *JISA*).
- [ ] Link populated **ORCID ID** for corresponding author(s) and add author biographies/headshots (if *IEEE Access*).
- [ ] Include transparent **AI-tool disclosure** in Acknowledgments (mandatory per *IEEE Access* & Elsevier editorial policies) and verify APC funding / institutional Read & Publish agreement or subscription route.
- [ ] Prepare clean anonymized/public code & reproduction archive (Zenodo DOI or GitHub release excluding raw copyrighted datasets, with exact `requirements.txt` and `pytest` verification).
