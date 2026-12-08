# Final Submission Checklist & Independent Critical Reviewer Audit (v2)

**Manuscript:** *A Model-Agnostic Framework for Drift Detection and Selective Adaptation in Lightweight Network Intrusion Detection Systems*  
**Submission Package Location:** [`research/publication/`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/)  
**Authoritative Data Release:** [`results/v2_corrected/`](file:///Users/arav/Desktop/RESEARCH%20PAPER/results/v2_corrected/) (`code_hash = 029fe4e5bad65c99`, `1,287 / 1,287` runs `ok`)  
**External Submission Status:** **NOT SUBMITTED / NOT UPLOADED — AWAITING AUTHOR APPROVAL**

---

## 1. Automated Technical & Integrity Verification Checklist

| # | Verification Item | Status | Verified Evidence |
| :---: | :--- | :---: | :--- |
| 1 | Frozen v2 dataset complete (`0` failures, `0` exclusions) | **PASS** | `1,287 / 1,287` runs `ok` in [`final_experiment_manifest.csv`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_experiment_manifest.csv) (`960` comparative + `320` ablations + `6` XAI + `1` latency) |
| 2 | Zero v1 results used to support current claims | **PASS** | All 8 tables and 9 figures generated programmatically from `results/v2_corrected/` via [`generate_publication_assets.py`](file:///Users/arav/Desktop/RESEARCH%20PAPER/experiments/v2/generate_publication_assets.py); forbidden-phrase scan (`<90 ms`, `340 runs`, `universally outperforms`) clean |
| 3 | All historical v1 files & manuscripts preserved untouched | **PASS** | `research/experiments/experiment_results.csv`, `results/tables/`, `results/figures/`, `research/manuscript/research_paper.md`, and `.tex` untouched |
| 4 | Zero-leakage splits & non-overlapping stream windows | **PASS** | `100 / 100` runtime zero-overlap certificates passing ([`leakage_free_split_audit.md`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/leakage_free_split_audit.md), [`final_leakage_audit.md`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_leakage_audit.md)) |
| 5 | Cooldown & calibration regression tests | **PASS** | `11 / 11` pytest passing; `0` consecutive adaptations across all `1,280` adaptive runs |
| 6 | Full 10-seed statistical rigor & transparency | **PASS** | `88 / 88` paired tests (`11` baselines × `8` scenarios), raw $t$-test, exact Wilcoxon, Shapiro–Wilk, Hedges' $g_z$, Holm-11, Global Holm-88, BH-FDR $q$ ([`final_statistical_analysis.md`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_statistical_analysis.md)) |
| 7 | Honest reporting of reversed & negative findings | **PASS** | Explicitly reports Adaptive GBDTs outperforming `A-DL-IID`, CICIDS NS baselines, negative GA pruning, pseudo-labeling collapse, negligible proximal $\lambda$, LIME-vs-SHAP divergence, and `Fri_PortScan`/`Thu_WebAttacks` FNR |
| 8 | Scope accuracy (no IoT-hardware or native-IoT overclaims) | **PASS** | Title and Sections I, VI, IX explicitly scope to enterprise/mixed tabular benchmarks and Apple M1 Pro ARM64 CPU; zero Raspberry Pi or Jetson deployment claims |
| 9 | Figures regenerated cleanly from v2 & visually inspected | **PASS** | All `9 / 9` 300-DPI PNGs in [`final_figures/`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_figures/) visually inspected; zero text overlap or clipping |
| 10 | Tables verified against source CSVs | **PASS** | All `8 / 8` tables (`24` files: `.csv`, `.md`, `.tex`) in [`final_tables/`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_tables/) programmatically generated from `results/v2_corrected/` |
| 11 | Reference & citation integrity (`MD` & `TeX` 1-to-1) | **PASS** | `50 / 50` references defined and cited in both `final_manuscript.md` and `final_manuscript.tex`; `0` orphan refs, `0` undefined citations, `0` unescaped LaTeX underscores, `38/38` balanced LaTeX environments ([`final_reference_audit.md`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_reference_audit.md)) |
| 12 | Local LaTeX PDF compilation | **PENDING (Tooling)** | `pdflatex` is not installed in the local sandbox; upload [`final_manuscript.tex`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.tex) + [`final_figures/`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_figures/) to Overleaf or local TeXLive to build and visually verify the final PDF |

---

## 2. Mandatory Author Action Items Before External Submission

Before submitting to any journal, the human author(s) must complete these non-automatable items:
1. **Author Metadata & ORCID:** Replace placeholder author block in [`final_manuscript.md`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.md) and [`final_manuscript.tex`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.tex) with full legal names, institutional affiliations, corresponding email, and a publicly populated **ORCID iD** (mandatory for *IEEE Access*).
2. **Venue-Specific Formatting:**
   - *For IEEE Access:* Switch `\documentclass[journal]{IEEEtran}` to the official `ieeeaccess` class, add author biographies + headshots, and include an **Acknowledgments / AI-Assisted Preparation Disclosure** (mandatory per IEEE Access submission policy).
   - *For Computers & Security (Elsevier):* Convert `\documentclass` to `elsarticle`, add 3–5 Highlights (≤85 characters each), CRediT authorship statement, and Elsevier Declaration of Generative AI in Scientific Writing.
3. **Compile & Inspect Final PDF:** Compile on Overleaf/TeXLive and verify column breaks, two-column table placement (`table*`), figure captions, and page count (`< 20` pages recommended by *IEEE Access*).
4. **Code & Artifact Archiving:** Publish the clean code repository (`src/`, `experiments/v2/`, `configs/v2_experiments.yaml`, `tests/`) to GitHub/Zenodo and insert the permanent artifact link in the manuscript's Data & Code Availability statement.

---

## 3. Final Independent Critical Reviewer Audit (Item #9)

Acting as an independent, skeptical peer reviewer for *IEEE Access* and *Computers & Security*, I audited [`final_manuscript.md`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.md) and [`final_manuscript.tex`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.tex) end-to-end against [`results/v2_corrected/`](file:///Users/arav/Desktop/RESEARCH%20PAPER/results/v2_corrected/).

### A. Are There Any Remaining Unsupported Claims or Factual Errors?
- **Numerical Accuracy:** **Verified clean.** Every reported Macro-F1, standard deviation, label count, size (KB), $p$-value, Hedges' $g_z$, ablation delta, XAI correlation, deletion drop, and latency millisecond matches `results/v2_corrected/` CSVs/JSONs verbatim.
- **Overclaim Check:** **Clean.** The manuscript no longer claims universal superiority of `A-DL-IID`, does not claim combining existing drift statistics is algorithmically novel, does not claim physical Raspberry Pi / Jetson deployment, and does not claim validation on native IoT protocols.

### B. Remaining Scientific Weaknesses a Tough Peer Reviewer Will Likely Raise
Even with a clean, honest v2 manuscript, reviewers are likely to probe six real limitations (all now disclosed in Section IX, yet still worth preparing rebuttal responses for):

1. **Moderate-to-High Reviewer Likelihood — Request for a Third, Native IoT Dataset (`TON_IoT` or `Edge-IIoTset`):** Although our title accurately says *"Lightweight Network Intrusion Detection Systems"*, our related work cites IoT-lineage baselines (`DL-IID`, `Realguard`, `Kitsune`). A reviewer may ask for one native IoT protocol capture during a minor/major revision round to confirm whether the same `A-DL-IID` vs. `Adaptive XGBoost` Pareto frontier holds on MQTT/CoAP/Modbus flows.
2. **Moderate Reviewer Likelihood — Why Retain KS in `Hybrid_LF` When KS Costs `74.4 ms` and PSI Mirrors It on UNSW?** Our own Latency Table (Table VIII) and Ablation 1 (Table V) show that `KS` takes `74.4 ms` (`4.7×` slower than `PSI` at `15.9 ms`) while `KS_Only` and `PSI_Only` behave nearly identically on UNSW. A sharp systems reviewer may ask for one extra ablation row evaluating a leaner `PSI + MMD + Entropy` (or `PSI + Entropy`) hybrid monitor to prove whether dropping KS cuts window latency substantially without losing detection coverage.
3. **Moderate Reviewer Likelihood — Delayed & Noisy SOC Labels:** Our protocol assumes `B = 300` queried labels arrive error-free before window $w + 1$. Security-focused reviewers at *Computers & Security* frequently ask how performance degrades under a 1–3 window labeling delay or 5–15% analyst label noise.
4. **Moderate Reviewer Likelihood — Multi-Class Minority Attack Tracking Under v2 Disjoint Splits:** Our v2 results expose binary FNR bottlenecks on `Thu_WebAttacks` (`52.2–55.0%`) and `Fri_PortScan` (`74.4–100%`), but do not include a full 10-class UNSW attack-family breakdown under the v2 5-way disjoint protocol.
5. **Low-to-Moderate Reviewer Likelihood — Physical Low-Power Edge Hardware Validation:** Profiling on an Apple M1 Pro ARM64 CPU cleanly establishes component proportions and thread-contention mechanics, but does not measure power draw (Watts) or absolute latency on a `5 W` Raspberry Pi 4 / Jetson Nano.
6. **Low Reviewer Likelihood — Per-Seed GA Re-Selection & Duplicate Raw Rows:** Recomputing the GA feature mask independently inside each of the 10 seeds (rather than reusing seed 42's mask for the underperforming `Static_DL_IID_GA_INT8` baseline) and running an optional deduplicated-CSV sensitivity check would close the last minor internal-validity nitpicks.

### C. Overall Independent Reviewer Verdict

**Verdict:** **READY FOR AUTHOR REVIEW & JOURNAL SUBMISSION** (targeting ***IEEE Access*** or ***Computers & Security***, subject to completing the four author metadata/PDF compilation items in Section 2 above).

No claim exceeds the v2 empirical evidence; the experimental harness is leakage-free and reproducible; negative results and adaptive-GBDT wins are reported transparently; and the revised model-agnostic Pareto-frontier narrative provides a genuinely useful, defensible contribution to lightweight NIDS engineering.
