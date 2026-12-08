# Project Progress Tracker

**Project:** A Model-Agnostic Framework for Drift Detection and Selective Adaptation in Lightweight Network Intrusion Detection Systems (evolved from `A-DL-IID`)
**Foundational Paper:** Ahwar Khan, Md Asdaque Hussain, and Faisal Anwer, "A Hybrid Lightweight Deep Learning-Based Intrusion Detection Approach in IoT Utilizing Feature Selection & Explainable Artificial Intelligence," *IEEE Access*, vol. 13, pp. 192451–192466, Nov. 2025. DOI: `10.1109/ACCESS.2025.3630753`
**Original Repository:** https://github.com/ahwarkhan/DL-IID (commit `ba9fd74c85992f2441677068d14b7b056ae11f90`)
**Workspace:** `/Users/arav/Desktop/RESEARCH PAPER`
**Last Updated:** 2026-12-08

## Environment Summary

- **OS:** macOS 15.7.7 (Darwin 24.6.0, ARM64)
- **CPU:** Apple M1 Pro (8 cores)
- **RAM:** 16 GB
- **Python Environment:** `.venv` Python 3.11.13 (`torch==2.5.1` `qnnpack`, `numpy==1.26.4`, `pandas==2.2.3`, `pyarrow==17.0.0`, `scipy==1.14.1`, `scikit-learn==1.6.1`, `xgboost==2.1.4`, `lightgbm==4.7.0`, `river==0.22.0`, `lime==0.2.0.1`, `shap==0.47.2`, `matplotlib==3.10.9`, `seaborn==0.13.2`, `pytest==9.2.0`)

---

## Phase Tracking

### PHASES 1–12: Initial Discovery, Reproduction & v1 Baseline (Archived Untouched)
- **Status:** COMPLETED & PRESERVED UNTOUCHED (for full audit traceability)
- **Preserved v1 Artifacts:** `research/reproduction/`, `research/literature/literature_database.csv` (57 OpenAlex-verified papers), `research/experiments/experiment_results.csv` (340 v1 runs), `results/tables/`, `results/figures/`, `research/manuscript/research_paper.md`, `research/manuscript/research_paper.tex`.

### PHASE 13: Independent Pre-Submission Scientific Audit
- **Status:** COMPLETED (100%) — Verdict: `C. MAJOR REVISION REQUIRED`
- **Artifacts:** `research/publication/novelty_assessment.md`, `experimental_audit.md`, `leakage_and_evaluation_audit.md`, `baseline_fairness_audit.md`, `statistical_audit.md`, `claims_vs_evidence_matrix.md`, `publication_readiness_decision.md`.

### PHASE 14: Major Revision Experimental & Implementation Corrections (Frozen v2 Dataset)
- **Status:** COMPLETED (100%) — Verdict: **SCIENTIFICALLY DEFENSIBLE** (`code_hash = 029fe4e5bad65c99`)
- **Authoritative Data (`results/v2_corrected/`):** **1,287 / 1,287 runs `ok`** (`960` comparative + `200` detector ablation + `120` component ablation + `6` controlled 100-flow XAI + `1` 9-component latency profile), **100 / 100 zero-leakage certificates PASS**, **11 / 11 pytest passing**, `0` consecutive adaptations.
- **Audit Deliverables:** `research/publication/leakage_free_split_audit.md`, `final_leakage_audit.md`, `final_latency_benchmark.md`, `final_statistical_analysis.md`, `final_experimental_audit.md`, `final_experiment_manifest.csv`, `corrected_results_summary.csv`.

### PHASE 15: Path A — Rewritten v2 Journal Submission Package (Awaiting Author Approval)
- **Status:** COMPLETED (100%) — **NOT SUBMITTED / AWAITING USER APPROVAL**
- **Final Publication Deliverables (`research/publication/`):**
  - `research/publication/final_manuscript.md` (complete rewritten manuscript around model-agnostic framework & Pareto frontier, 50/50 verified citations, 0 v1 claims)
  - `research/publication/final_manuscript.tex` (clean `IEEEtran` LaTeX matching `.md` 1-to-1, 0 unescaped underscores, 38/38 balanced environments, 50/50 citations)
  - `research/publication/final_figures/` (9 freshly regenerated, visually inspected 300-DPI v2 figures)
  - `research/publication/final_tables/` (8 programmatically verified v2 tables in `.csv`, `.md`, and `.tex` = 24 files)
  - `research/publication/final_reference_audit.md` (50/50 verified references, 0 fabricated/orphan entries)
  - `research/publication/final_journal_recommendation.md` (IEEE Access vs. Computers & Security vs. Computer Networks comparison with verified 2025–2026 fees & requirements)
  - `research/publication/final_submission_checklist.md` (12-point integrity audit + independent critical reviewer assessment + author pre-upload actions)
