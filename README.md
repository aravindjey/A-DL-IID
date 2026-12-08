# A-DL-IID: An Adaptive and Lightweight Deep Learning Framework for Robust IoT Intrusion Detection Under Evolving Network Traffic Distributions

An end-to-end, reproducible research codebase, audit, experimental suite, and IEEE-style manuscript extending the foundational lightweight IoT Intrusion Detection System **DL-IID** (Ahwar Khan, Md Asdaque Hussain, and Faisal Anwer, *IEEE Access*, Vol. 13, pp. 192451–192466, 2025, DOI: `10.1109/ACCESS.2025.3630753`).

---

## Key Research Contributions

1. **Forensic Code & Reproducibility Audit of `ahwarkhan/DL-IID`:** Identified 10 concrete paper-vs-code discrepancies (`D1–D10`)—including target/identifier leakage in UNSW-NB15 and CICIDS2017, 100% FPR majority-class collapse on CICIoMT2024, circular unscaled K-Means pseudo-labeling on RF Fingerprinting, double-softmax training distortion, and singleton-sequence ($T=1$) BiLSTM execution.
2. **Proposed `A-DL-IID` Framework:** Integrates a **94–151 KB** INT8 dynamically quantized `DNN-BiLSTM` fast path, a **stationary-calibrated label-free multi-signal drift monitor** (Top-$k$ KS + Top-$k$ PSI + 128-d representation RBF-$\widehat{\text{MMD}}^2$ + normalized predictive entropy $z_H$), **uncertainty-stratified budgeted querying**, **class-balanced reservoir experience replay**, **proximal-regularized FP32 shadow fine-tuning**, and **`<10 ms` atomic INT8 re-quantization**.
3. **Statistically Validated Non-Stationary Performance (340 5-Seed Runs + 147 Ablations + 10-Class Study):**
   - **0.0% stationary false alarms** on `UNSW_stationary`.
   - **CICIDS2017 Multi-Day Natural Shift:** **57.47% Macro-F1** (86.90% Acc, 150.7 KB) vs. 47.96% Static `DL-IID` (`+9.51 pp`, $p = 1.78 \times 10^{-5}$), 48.21% `XGBoost` ($p = 4.97 \times 10^{-6}$), and 54.56% supervised `Oracle ADWIN` (`+2.91 pp`, $p = 0.0086$).
   - **UNSW-NB15 Official Capture Shift:** **89.75% Macro-F1** (FPR cut from 28.19% → 15.92%, 132.7 KB) vs. 85.37% Static `DL-IID` (`+4.38 pp`, $p = 6.46 \times 10^{-5}$) using **only 1 adaptation / 300 labels** (1.67% of stream, 0.43 s adapt time).
   - **UNSW-NB15 Unseen Attack Emergence (6 withheld attacks):** **88.73% Macro-F1** vs. 84.05% Static `DL-IID` ($p = 0.0076$) and 78.41% `XGBoost` ($p = 2.18 \times 10^{-4}$).
4. **Honest Scope Boundaries & Negative Findings:** Documents static GA pruning shift fragility (`-1.58` to `-2.70 pp`), zero-label self-training failure (`-11.89 pp`), gradual-drift label accumulation (`3,180` labels), stationary GBDT edge (`+1.2 pp`), and sub-0.1% 10-class minority-attack scarcity (`Worms` F1 drop despite higher overall accuracy and recall).

---

## Repository Structure

```text
.
├── configs/                       # Frozen YAML experiment configs (baseline, adaptive, experiments)
├── data/
│   ├── README.md                  # Dataset provenance, licensing & schema notes
│   └── raw/                       # RF Fingerprinting, UNSW-NB15, CICIDS2017 multi-day Parquets
├── experiments/
│   ├── baseline/run_reproduction.py
│   ├── adaptive/run_comparative_experiments.py
│   ├── adaptive/run_multiclass_minority_study.py
│   ├── ablation/run_ablation_and_xai.py
│   └── generate_figures.py        # Generates all 15 300-DPI publication figures
├── external/DL-IID/               # Cloned original ahwarkhan/DL-IID repo (commit ba9fd74)
├── logs/research_execution.log    # Chronological execution log
├── research/
│   ├── literature/                # 57 OpenAlex-verified papers CSV + review
│   ├── research_gap_analysis.md   # Comparative gap analysis (Directions A vs B vs C)
│   ├── reproduction/              # Code audit, reproduction report, baseline_results.csv
│   ├── drift/                     # Drift design, drift_generation.py, notebook, summary CSV
│   ├── architecture/              # Proposed architecture + mathematical formulation
│   ├── experiments/               # Protocol, experiment_results.csv, stats & ablation reports
│   ├── research_validation_report.md # Independent peer-review & reproducibility audit
│   └── manuscript/                # research_paper.md + IEEEtran research_paper.tex
├── results/
│   ├── figures/                   # fig01..fig15 (300-DPI PNG)
│   ├── tables/                    # Comparative, statistical, ablation & 10-class CSVs
│   └── logs/                      # Complete JSON histories & experiment artifacts
├── src/                           # Modular Python package (data, features, models, drift, adaptation, xai, eval)
├── tests/test_core_pipeline.py    # 6 automated unit tests
├── PROJECT_STATUS.md
├── pyproject.toml
└── requirements.txt
```

---

## Environment Setup & Exact Reproduction Commands

Tested on macOS 15.7.7 (Apple M1 Pro, ARM64, 16 GB RAM), Python 3.11.13, PyTorch 2.5.1 (`qnnpack`).

```bash
# 1. Create virtual environment & install dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify unit tests (6/6 should pass)
PYTHONPATH="." pytest -v

# 3. Phase 3 — Baseline reproduction (faithful as-coded + leakage-sanitized)
PYTHONPATH="." python experiments/baseline/run_reproduction.py

# 4. Phase 4 — Drift degradation & detector complementarity characterization
PYTHONPATH="." python research/drift/drift_generation.py

# 5. Phase 7 — 5-seed comparative benchmark (340 runs + 42 paired statistical tests)
PYTHONPATH="." python experiments/adaptive/run_comparative_experiments.py

# 6. Phase 7 — 3-seed ablation suite (147 runs) + LIME/KernelSHAP XAI drift audit
PYTHONPATH="." python experiments/ablation/run_ablation_and_xai.py

# 7. Phase 7 — 3-seed 10-class minority-attack study
PYTHONPATH="." python experiments/adaptive/run_multiclass_minority_study.py

# 8. Phase 9 — Regenerate all 15 publication-quality figures (300 DPI)
PYTHONPATH="." python experiments/generate_figures.py
```

---

## Key Deliverables Index

- **Academic Manuscript (Markdown & IEEEtran LaTeX):** `research/manuscript/research_paper.md`, `research/manuscript/research_paper.tex`
- **Independent Audit Report:** `research/research_validation_report.md`
- **Literature Database (57 verified DOIs) & Review:** `research/literature/literature_database.csv`, `research/literature/literature_review.md`
- **Research Gap Analysis:** `research/research_gap_analysis.md`
- **Original Code Audit & Reproduction Report:** `research/reproduction/original_code_audit.md`, `research/reproduction/reproduction_report.md`
- **Statistical & Ablation Reports:** `research/experiments/statistical_analysis.md`, `research/experiments/ablation_study.md`
- **Figures (`fig01`–`fig15`):** `results/figures/`

---

## Attribution & Open Science Notice

- Bibliographic metadata in `research/literature/literature_database.csv` was retrieved via OpenAlex (`CC0 1.0`, see `.licenses/literature_search_openalex_LICENSE.txt`).
- Foundational baseline: A. Khan, M. A. Hussain, and F. Anwer, *IEEE Access*, 2025 (`10.1109/ACCESS.2025.3630753`).
- Datasets: UNSW-NB15 (Moustafa & Slay, 2015), CICIDS2017 (Sharafaldin *et al.*, 2018), RF Fingerprinting (Nguyen *et al.*, 2023), and CICIoMT2024 (Dadkhah *et al.*, 2024).
