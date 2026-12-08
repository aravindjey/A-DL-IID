# Phase 2: Research Gap Validation & Strategic Direction Selection

## 1. Problem Identification

Our foundational paper—Khan et al. (2025, *IEEE Access*, `10.1109/ACCESS.2025.3630753`)—introduces **DL-IID**, a lightweight IoT intrusion detection framework combining a DNN-BiLSTM neural network (`DLB`), Genetic Algorithm (GA) feature selection, post-training INT8 dynamic quantization (108.42 KB), and LIME explainability. While DL-IID reports 97.66%–100.0% binary accuracy across four benchmarks, it is trained and evaluated strictly under **static, offline, i.i.d. assumptions**.

Before committing to a research direction, we critically audit whether our provisional direction (Option B: Adaptive IoT IDS under Data Drift) is genuinely novel and scientifically stronger than two major alternatives:
- **Direction A:** Adversarially Robust Lightweight IoT Intrusion Detection.
- **Direction B:** Adaptive Lightweight IoT Intrusion Detection Under Data Drift.
- **Direction C:** Cross-Dataset Generalisation in IoT Intrusion Detection.

---

## 2. Existing Research Landscape & What Has Already Been Solved

A rigorous check of 2020–2026 publications (including the 24 publications already citing Khan et al., 2025) reveals that **all three broad umbrellas already contain substantial prior work**:

### Direction A — Adversarial Robustness in IoT IDS
- **Already Solved / Heavily Saturated:**
  - Feature-space evasion attacks (FGSM, PGD, C&W, JSMA) and adversarial training on ML/DL NIDS are heavily published (Ennaji et al., 2025, *IEEE Access* survey).
  - Domain-constrained tabular adversarial attacks preserving flow validity (`A2PM`, Vitorino et al., 2023) and realistic packet/traffic-space attacks (Han et al., 2021, *IEEE JSAC*; Apruzzese et al., 2022, *ACM DTRAP*) have raised the scientific bar sharply: simple unconstrained FGSM/PGD on CSV features is now widely criticized as unrealistic.
  - Most critically, Alajaji et al. (2026, *IEEE Access*, `10.1109/access.2026.3732098`) *already* published a rigorous feature-space adversarial robustness + computational-cost evaluation specifically targeting lightweight IoT and healthcare-sensing ML-NIDS!

### Direction B — Adaptive IoT IDS Under Data Drift
- **Already Solved (Broad Concept):**
  - Generic drift-aware NIDS is active and well-established: `AOC-IDS` (Zhang et al., 2024, IEEE INFOCOM), `ReCDA` (Yang et al., 2024, ACM KDD), `Soltani et al.` (2024, *Cybersecurity*), `DRIFT-CL` (Saidane et al., 2026, IEEE WCNC), `GDD-MKA` (Fei et al., 2026, IEEE SMC), `Li et al.` (2026, *IEEE Access*, River streaming + DDM/EDDM/ADWIN on CICIDS2017 & 5G-NIDD), `Xu et al.` (2026, MMD + gradient-matching coresets), `Oladipupo et al.` (2026, LoRA GRU-AE with Page-Hinkley), and `HECATE-IDS` (Javed et al., 2026).
- **What Remains Genuinely Unresolved (Specific Defensible Gap):**
  1. **Quantized Lightweight DNN-BiLSTM Adaptation Lifecycle:** None of the quantized DNN-BiLSTM IoT IDS works (Wang et al., 2023; Khan et al., 2025; Misrak & Melaku, 2025) support online drift detection or adaptation, and conversely, the 2024–2026 continual NIDS works do not operate within the ~100–300 KB INT8-quantized DNN-BiLSTM regime or measure the full adaptation + re-quantization cost.
  2. **Label-Free vs. Supervised Drift Triggering Under Label Budgets:** Supervised error-rate detectors (`ADWIN`/`DDM`/`EDDM` in Li et al., 2026; loss/accuracy in `DRIFT-CL`, Saidane et al., 2026) assume immediate ground-truth labels during live traffic—unrealistic at the IoT edge (Lukats et al., 2024). How **label-free hybrid drift detectors** (multivariate KS/PSI feature shift + representation/entropy shift) compare directly against supervised oracles for triggering **class-balanced replay updates** in quantized DNN-BiLSTM remains uncharacterized.
  3. **Offline GA Feature-Selection Stability Under Drift:** Wrapper GA feature selection (`DL-IID`) prunes ~40–70% of features assuming a stationary distribution. Whether static GA pruning accelerates degradation under covariate shift, prior shift, and unseen attacks—and whether adaptation can recover minority-class attack recall on a fixed lightweight feature budget—has not been rigorously tested.
  4. **XAI Attribution Drift Pre- vs. Post-Adaptation:** Moving beyond single-sample LIME screenshots (Khan et al., 2025) to measure whether LIME/SHAP explanations shift under traffic drift and stabilize after replay adaptation remains largely unexplored in lightweight adaptive IDS.

### Direction C — Cross-Dataset Generalisation in IoT IDS
- **Already Solved / Active Competitors:**
  - Standardized cross-dataset IoT IDS benchmarks have just been published in 2026—including Rodríguez et al. (2026, *Internet of Things*, showing intra-dataset F1 > 0.99 collapses to < 0.50 cross-dataset), Thanh (2026, `TAN-IDS`, *PLoS ONE*), Di Monda et al. (2026, `Sec-CDAN`, *IEEE TCCN*), and Alghamdi & Dardouri (2026, *Computers*)—which **already cites Khan et al. (2025) DL-IID** and benchmarks CNN-BiLSTM-Attention cross-dataset!
- **Severe Technical Barrier with DL-IID's Datasets:**
  - DL-IID's four datasets (RF: 7 raw physical features; CICIDS2017: 85 CICFlowMeter features; CICIoMT2024: 45 IoMT features; UNSW-NB15: 44 Argus/Bro features) have **fundamentally incompatible feature definitions**. Cross-dataset evaluation requires either discarding DL-IID's datasets in favor of pre-harmonized NetFlow-v2 datasets or re-extracting hundreds of gigabytes of raw PCAPs—weakening direct continuity with the foundational paper.

---

## 3. Comparative Evaluation Matrix (Directions A vs. B vs. C)

Scoring scale: **1 (Low/Weak) to 5 (High/Strong)**.

| Criterion | Direction A: Adversarial Robustness | Direction B (Refined): Drift-Adaptive Quantized Lightweight IDS | Direction C: Cross-Dataset Generalisation |
|---|---:|---:|---:|
| **Research Novelty (Specific Gap)** | 2.5 / 5 (Saturated; Alajaji et al. 2026 already covers lightweight IoT) | **4.2 / 5** (Specific gap: label-free drift + replay + INT8 re-quantization + GA/XAI stability on DL-IID) | 2.5 / 5 (Alghamdi & Dardouri 2026 already cites DL-IID for cross-dataset BiLSTM) |
| **Literature Gap Defensibility** | 2.0 / 5 (Feature-space evasion critiqued by Apruzzese 2022) | **4.5 / 5** (Directly backed by Komarchesqui 2026 & Lukats 2024 gaps) | 3.0 / 5 (Well-known collapse; requires UDA/NetFlow) |
| **Scientific Importance** | 4.5 / 5 | **5.0 / 5** (Operational decay affects *all* deployed IoT IDS even without an adaptive adversary) | 4.5 / 5 |
| **Technical Feasibility (M1 Pro, 16 GB RAM)** | 3.5 / 5 (Traffic-space PCAP mutation is heavy) | **5.0 / 5** (Tabular flow streams + compact PyTorch DNN-BiLSTM + River/SciPy run cleanly on M1 Pro) | 2.5 / 5 (Harmonizing raw PCAPs is storage/compute heavy) |
| **Dataset Availability & Continuity with DL-IID** | 4.0 / 5 | **5.0 / 5** (Direct continuity with UNSW-NB15, CICIDS2017/RF, natural + controlled drift scenarios) | 2.0 / 5 (DL-IID's 4 datasets have incompatible schemas) |
| **Experimental Reproducibility** | 3.5 / 5 (Threat-model assumptions vary widely) | **5.0 / 5** (Deterministic drift generators, time-ordered splits, fixed seeds, multi-run CIs) | 3.5 / 5 (Schema harmonization choices introduce confounders) |
| **Undergraduate / Independent Research Feasibility** | 3.5 / 5 | **5.0 / 5** | 3.0 / 5 |
| **Publication Potential (IEEE Access / Sensors / IoT)** | 3.0 / 5 | **4.5 / 5** | 3.0 / 5 |
| **Composite Mean Score** | **3.31 / 5** | **4.78 / 5** | **3.00 / 5** |

---

## 4. Identified Research Gaps & Confidence Levels

| Gap ID | Specific Unresolved Gap | Supporting Evidence | Confidence Level |
|---|---|---|---|
| **G1** | **Post-Deployment Adaptation Lifecycle of INT8-Quantized DNN-BiLSTM IDS:** Quantized lightweight DNN-BiLSTM models (Wang et al. 2023; Khan et al. 2025; Misrak & Melaku 2025) are static; continual NIDS (2024–2026) do not study bounded replay + INT8 re-quantization under ~100–300 KB budgets. | Direct audit of 57-paper database + all 24 citations of Khan et al. (2025) | **HIGH (85–90%)** |
| **G2** | **Label-Free vs. Supervised Drift Triggering Under Realistic Label Budgets:** Operational comparison of unsupervised detectors (multivariate KS/PSI + prediction entropy/confidence shift) vs. supervised oracles (ADWIN/Page-Hinkley) for triggering selective replay on lightweight deep IDS. | Lukats et al. (2024); Komarchesqui et al. (2026); Li et al. (2026) rely on immediate labels | **HIGH (85%)** |
| **G3** | **Stability of Wrapper GA Feature Selection & Minority-Class Recall Under Non-Stationarity:** Empirical evaluation of whether static GA feature pruning exacerbates drift vulnerability and whether class-balanced replay preserves minority-attack F1. | Fatima et al. (2024); Chou & Jiang (2021); Khan et al. (2025) binary-only evaluation | **MEDIUM-HIGH (80%)** |
| **G4** | **Quantitative XAI Attribution Drift Across Pre-Drift and Post-Adaptation States:** Measuring LIME/SHAP attribution stability and rank correlation before drift, during shift, and after adaptation on quantized IDS. | Neupane et al. (2022); Gaspar et al. (2024); Khan et al. (2025) single-instance LIME | **MEDIUM-HIGH (75%)** |

---

## 5. Competing Approaches & Honest Technical Limitations

- **Competing Approaches to Benchmark Against:**
  1. Original static `DL-IID` (reproduced faithfully, plus leakage-sanitized static `DNN-BiLSTM` baseline).
  2. Classical static ML baselines (`Random Forest`, `XGBoost`/`LightGBM`, `MLP`).
  3. Streaming/online baseline (`River` Hoeffding Adaptive Tree / Adaptive Random Forest or online SGD/MLP with ADWIN).
  4. Periodic blind retraining vs. drift-triggered selective replay (to test whether drift detection actually reduces compute/labeling cost compared to naive periodic retraining!).
- **Honest Technical Limitations to Acknowledge Upfront:**
  - Fully unsupervised adaptation (zero labels forever) risks **confirmation bias / self-poisoning** under real concept drift or novel attacks; therefore, our realistic operational model uses **label-free drift detection** to trigger **budget-constrained selective labeling** (a small analyst-verified window combined with class-balanced experience replay), and explicitly evaluates **label-free pseudo-label adaptation vs. budgeted human-in-the-loop replay vs. supervised oracle**.
  - Tabular flow datasets require carefully documented distinction between **naturally occurring distribution shifts** (e.g., UNSW-NB15 official train-to-test shift, multi-attack regime shifts, temporal day-to-day shifts) and **controlled synthetic drift scenarios** (sudden, gradual, incremental, recurring covariate/prior/concept shifts).

---

## 6. Final Recommendation

**Selected Direction:** **Refined Direction B — Adaptive Lightweight Quantized Deep Learning for IoT Intrusion Detection Under Evolving Traffic Distributions (`A-DL-IID`).**

**Refined Research Focus:** Rather than claiming generic novelty in "drift-aware IDS," our defensible scientific contribution investigates:
1. A rigorous **reproducibility & leakage audit** of Khan et al. (2025) `DL-IID` across its official code and benchmarks.
2. Controlled and natural **non-stationary stress testing** quantifying how static `DL-IID` (with and without GA feature selection) degrades under covariate shift, prior shift, real concept drift, and unseen attack emergence—with full **macro-F1, minority-class recall, FPR/FNR, and PR-AUC** reporting.
3. A **lightweight drift-aware adaptation framework (`A-DL-IID`)** pairing **label-free multi-signal drift monitoring** (feature-space KS/PSI + predictive uncertainty/entropy) with **class-balanced reservoir experience replay + fast FP32 fine-tuning + INT8 dynamic re-quantization**, explicitly measuring detection recovery, catastrophic forgetting, labeling budget, adaptation latency, and edge memory footprint.
4. **Pre-drift vs. post-adaptation XAI auditing** (LIME and SHAP) tracking how feature attributions evolve across distribution shifts.

**Decision Verdict:** Direction B (Refined) is scientifically defensible, computationally tractable, empirically falsifiable, and strongly positioned for publication. Proceed to **Phase 3: Original Model Reproduction**.
