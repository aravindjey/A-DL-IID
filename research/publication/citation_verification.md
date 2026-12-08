# Independent Citation & Bibliography Verification Audit

**Audit Date:** 2026-12-08
**Scope:** Automated + manual verification of all 52 references in `research/manuscript/research_paper.md` and 51 references in `research/manuscript/research_paper.tex` against `research/literature/literature_database.csv` (OpenAlex-verified DOIs).

---

## 1. Summary Verification Metrics

| Check | `research_paper.md` | `research_paper.tex` | Status |
|---|---:|---:|---|
| Total References Parsed | 52 | 51 | **MISMATCH** (Ref `[42]` Al Rawajbeh *et al.* 2025 missing in `.tex`) |
| Valid DOIs Found in OpenAlex DB | 52 / 52 (100%) | 51 / 51 (100%) | **PASS** (0 fabricated DOIs) |
| Uncited Bibliography Entries | 0 | 0 | **PASS** |
| Undefined In-Text Citations | 0 | 0 | **PASS** |
| Online-First vs. Issue-Year Discrepancies | 5 | 5 | **MINOR FIX** (standardize to official journal issue year) |
| Author Diacritic / Spelling Discrepancy | 1 (`Lü` → `Lu`) | 1 (`Lü` → `Lu`) | **MINOR FIX** |
| Missing Foundational Citations for Used Methods | **6** | **6** | **MAJOR FIX REQUIRED** |
| Unverified / Extrapolated Volume-Page Numbers | Several | Several | **VERIFY AGAINST CROSSREF BEFORE SUBMISSION** |

---

## 2. Detailed Discrepancy Log

### A. Missing Entry Between `.md` and `.tex`
- **`[42]` M. Al Rawajbeh, M. A. Jayanthi, L. K. Ramasamy, and F. Khan**, *"Trustworthy Adaptive AI for Real-Time Intrusion Detection in Industrial IoT Security,"* *IoT*, vol. 6, no. 3, p. 53, 2025 (`10.3390/iot6030053`): Present in `research_paper.md` (cited in Sec. II.D), **omitted** in `research_paper.tex`. Note also that in `research_paper.md` Sec. II.D, `[42]` is placed next to *"NIDS critiques warn against benchmark shortcuts"*, whereas Al Rawajbeh *et al.* (2025) is an adaptive IIoT SHAP ensemble paper, NOT a benchmark-critique paper! **Claim-to-citation mismatch!**

### B. Online-First (OpenAlex) vs. Official Journal Issue Year (5 Entries)
All 5 DOIs are 100% genuine, but `literature_database.csv` recorded the OpenAlex Early-Access year while the manuscript used the final journal issue year. Verify exact bibliographic issue years via CrossRef/IEEE Xplore before final formatting:
1. **`[10]` Lu *et al.*** (`10.1109/tkde.2018.2876857`): OpenAlex = `2018` (Early Access Oct 2018); IEEE TKDE Vol. 31, Issue 12 = **`2019`** (issue year is correct; note diacritic `J. Lü` vs `J. Lu`).
2. **`[26]` Agrahari & Singh** (`10.1016/j.jksuci.2021.11.006`): OpenAlex = `2021` (online Nov 2021); JKSU-CIS Vol. 34, Issue 10 = **`2022`** (issue year is correct).
3. **`[27]` Chu *et al.*** (`10.3934/math.2024076`): OpenAlex = `2023`; AIMS Math Vol. 9, Issue 1 = **`2024`** (issue year is correct).
4. **`[28]` Liu *et al.*** (`10.1109/tcyb.2020.2983962`): OpenAlex = `2020`; IEEE TCYB Vol. 51, Issue 6 = **`2021`** (issue year is correct).
5. **`[49]` Masana *et al.*** (`10.1109/tpami.2022.3213473`): OpenAlex = `2022`; IEEE TPAMI Vol. 45, Issue 5 = **`2023`** (issue year is correct).

### C. Bibliographic Metadata Caution (Volume / Page Numbers)
`research/literature/literature_database.csv` stores **title, authors, year, venue, and DOI**, NOT volume/issue/page numbers for all entries. In `research_paper.md` and `.tex`, volume/issue/page numbers were filled in for several entries (e.g., `[1]`, `[2]`, `[16]`, `[17]`, `[37]`, `[38]`, `[39]`, `[40]`, `[43]`, `[44]`, `[45]`, `[49]`). **Action Required:** Before journal submission, export official BibTeX directly from CrossRef / IEEE Xplore / DOI resolver (`curl -LH "Accept: application/x-bibtex" https://doi.org/<DOI>`) for all 52+ DOIs so that every volume, issue, and page span is 100% verified from publisher records!

### D. Six Critical Missing Foundational Citations (Must Add Before Submission)
Every method mathematically defined or empirically invoked in the paper MUST cite its original primary source:
1. **Unbiased RBF-$\widehat{\text{MMD}}^2$ (Section VII.B):** Missing **A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, and A. Smola**, *"A Kernel Two-Sample Test,"* *J. Machine Learning Research (JMLR)*, vol. 13, pp. 723–773, 2012. *(Ironically cited in `mathematical_formulation.md` but dropped from the manuscript!)*
2. **SHAP / KernelSHAP (Section XII):** Missing **S. M. Lundberg and S.-I. Lee**, *"A Unified Approach to Interpreting Model Predictions,"* in *Proc. NeurIPS*, 2017. *(Only secondary IDS SHAP papers `[37], [38]` are cited!)*
3. **Page–Hinkley Change Detection (Section X.B):** Missing **E. S. Page**, *"Continuous Inspection Schemes,"* *Biometrika*, vol. 41, no. 1/2, pp. 100–115, 1954. *(Mentioned by name in Section X.B with zero citation!)*
4. **Proximal / Weight-Anchored Continual Learning (Section VII.C):** Missing **J. Kirkpatrick *et al.***, *"Overcoming catastrophic forgetting in neural networks,"* *PNAS*, vol. 114, no. 13, pp. 3521–3526, 2017 (and/or **X. Li *et al.***, *ICML* 2018 for $L_2$-SP).
5. **RF Fingerprinting Dataset Provenance (Section IX):** Missing **N. D. Nguyen *et al.*** (2023, *IEEE IoT J.*) or the exact primary reference for `datatest_final_maha_450_test_1.csv` used in Khan *et al.* (2025) and our Phase 3 reproduction! *(Verify exact DOI from Khan et al.'s bibliography before inserting.)*
6. **CICIDS2017 Dataset Artifacts (Section XV Threats to Validity):** Missing **G. Engelen, V. Rimmer, and W. Joosen**, *"Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study,"* in *Proc. IEEE Security and Privacy Workshops (SPW)*, 2021. *(Mentioned in `literature_database.csv` row P54, missing from manuscript!)*

### E. Missing Foundational References for Statistical & Tree Baselines (Recommended)
- **XGBoost:** T. Chen and C. Guestrin, *ACM KDD*, 2016.
- **LightGBM:** G. Ke *et al.*, *NeurIPS*, 2017.
- **Hoeffding Adaptive Tree (`River HAT`):** A. Bifet and R. Gavaldà, *IDA*, 2009 (and River library: Montiel *et al.*, *JMLR*, 2021).
- **Holm–Bonferroni Correction:** S. Holm, *Scandinavian Journal of Statistics*, 1979.
- **Population Stability Index (PSI) / Two-Sample KS:** Standard statistical citations (e.g., Massey 1951 for KS; Siddiqi / Yurdakul for PSI).

### F. Claim-to-Citation Audit Findings
- **PASS:** Claims citing `[5]` (Khan *et al.*, 2025), `[6]` (Wang *et al.*, 2023), `[9]` (Gama *et al.*, 2014), `[10]` (Lu *et al.*, 2019), `[11]` (Lukats *et al.*, 2024), `[12]` (Komarchesqui *et al.*, 2026), `[13]` (Li *et al.*, 2026), `[14]` (Saidane *et al.*, 2026), `[15]` (Oladipupo *et al.*, 2026), `[25]` (Bifet & Gavaldà, 2007), `[29]` (Xu *et al.*, 2026), `[30]` (Zhang *et al.*, 2024), `[31]` (Yang *et al.*, 2024), `[34]` (Fei *et al.*, 2026), `[35]` (Javed *et al.*, 2026), `[36]` (Ribeiro *et al.*, 2016), `[41]` (Chou & Jiang, 2021), `[46]` (Alajaji *et al.*, 2026), `[47]` (Alghamdi & Dardouri, 2026), `[50]`–`[52]` (datasets) **accurately reflect the verified paper records**.
- **FIX REQUIRED:**
  1. **`[42]` (Al Rawajbeh *et al.*, 2025)** is mis-cited in `research_paper.md` Sec. II.D as a NIDS benchmark-shortcut critique; move it to Sec. II.C/D as an *adaptive explainable IIoT ensemble* baseline!
  2. **OpenAlex-abstract caution:** For several 2024–2026 papers (`[7], [8], [19], [22], [34], [35]`), `literature_database.csv` captured metadata/abstracts rather than full PDFs. The manuscript carefully avoided citing unverified numerical metrics from those abstracts (good!), and should keep doing so unless the full PDFs are verified.
