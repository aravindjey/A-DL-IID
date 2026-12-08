# Journal Suitability Assessment & Submission Recommendation (v2)

**Target Manuscript:** *A Model-Agnostic Framework for Drift Detection and Selective Adaptation in Lightweight Network Intrusion Detection Systems*  
**Evidence Base:** Frozen v2 corrected dataset ([`results/v2_corrected/`](file:///Users/arav/Desktop/RESEARCH%20PAPER/results/v2_corrected/), `1,287` runs, `100` zero-leakage certificates)  
**Policy Note:** Peer review outcomes are inherently uncertain; **no journal acceptance is guaranteed**. Each venue below is evaluated strictly on scope fit, publication model, manuscript formatting rules, fees, and realistic reviewer expectations.

---

## 1. Side-by-Side Comparison of Candidate Journals

| Criterion | **IEEE Access** (Primary Option A) | **Computers & Security** (Elsevier — Primary Option B) | **Computer Networks** (Elsevier — Option C) |
| :--- | :--- | :--- | :--- |
| **Publisher / Model** | IEEE — Fully Gold Open Access | Elsevier — Hybrid (Free subscription OR Gold OA) | Elsevier — Hybrid (Free subscription OR Gold OA) |
| **Author Fees (2025–2026)** | **\$2,160 USD** standard APC (+ local tax); 5% IEEE Member discount (~\$2,052); 20% dual IEEE + Society discount (~\$1,728); no page limits / no overlength fees (editors advise `< 20` pages) | **\$0** (traditional subscription) OR **\$3,190 USD** (+ tax) for Gold OA (waivers/Read & Publish agreements may apply) | **\$0** (traditional subscription) OR **~\$2,330–\$2,460 USD** (+ tax) for Gold OA (waivers/Read & Publish agreements may apply) |
| **Editorial Scope Fit** | **Very High.** Multidisciplinary IEEE engineering & cybersecurity; directly published both our foundational baseline (Khan et al., *IEEE Access* 2025) and recent concept-drift NIDS studies (Komarchesqui et al. 2026; Li et al. 2026). | **High.** Dedicated information & network security flagship; strong reader appetite for empirical NIDS evaluation, negative results, leakage audits, and operational SOC trade-offs. | **Moderate–High.** Broad computer networking & distributed systems journal; favors protocol/packet-level networking contributions and system-level edge/network deployment telemetry. |
| **Required Format / Template** | Official double-column `IEEEtran` / IEEE Access LaTeX or Word template; both source and matching PDF required; public ORCID mandatory; short author bios + photos; explicit AI-usage disclosure in Acknowledgments. | Elsevier `elsarticle` LaTeX or Word; single-column review PDF; Highlights (3–5 bullets, ≤85 chars each); CRediT authorship statement; graphical abstract optional. | Elsevier `elsarticle` LaTeX or Word; Highlights (3–5 bullets); CRediT authorship statement; strong emphasis on reproducibility and network-layer grounding. |
| **Typical Review Rigor & Expectations** | Soundness-focused rapid peer review (~4–8 weeks first decision). Evaluates technical correctness, reproducibility, fair baselines, and statistical rigor rather than demanding a breakthrough new deep architecture. | High-scrutiny security specialist reviewers (~2–4 months first decision). Expects threat-model clarity, zero leakage, strong tree + neural baselines, realistic operational costs, and clear security takeaways. | High-scrutiny networking reviewers (~2–4 months first decision). Frequently asks for packet/flow capture realism, physical edge hardware profiling, or protocol-level evaluation beyond CSV benchmarks. |

---

## 2. Detailed Per-Journal Assessment

### 2.1 *IEEE Access*
- **Why It Fits Strongly:**
  1. **Direct Lineage Continuity:** Our foundational architecture (`DL-IID`, Khan et al., *IEEE Access*, vol. 13, 2025, DOI `10.1109/ACCESS.2025.3630753`) and two closely related 2026 drift-resilient NIDS works (Komarchesqui et al. 2026; Li et al. 2026) were published directly in *IEEE Access*. An empirical, leakage-free audit and model-agnostic extension of a recent *IEEE Access* paper fits the journal's exact editorial mandate.
  2. **Alignment with Soundness-First Review:** Because our revised contribution is an honest, thoroughly audited **model-agnostic framework and empirical Pareto-frontier study** (rather than a flashy new neural layer), *IEEE Access*'s emphasis on technical validity, reproducible methodology, and transparent reporting of both positive and negative results aligns exceptionally well.
  3. **Template Readiness:** Our [`final_manuscript.tex`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.tex) is already structured in clean two-column `IEEEtran` format, requiring only swapping the document class header to `ieeeaccess` and adding author biographies/ORCIDs before submission.
- **Realistic Risks & Objections:**
  - Mandatory **\$2,160 USD APC** (unless covered by an institutional open-access agreement or eligible waiver).
  - Reviewers may still ask why native IoT protocol datasets (`TON_IoT`, `Edge-IIoTset`) or Raspberry Pi profiling were not included; our explicit scope framing ("Lightweight Network Intrusion Detection Systems", not "IoT hardware deployment") directly mitigates this.

### 2.2 *Computers & Security* (Elsevier)
- **Why It Fits Well:**
  1. **Zero-Fee Option + High Security Prestige:** Offers traditional subscription publication at **\$0 cost** to authors while reaching a focused academic and SOC-practitioner security audience.
  2. **Appreciation for Methodological Forensics & Honest Negative Findings:** *Computers & Security* has a strong track record of publishing rigorous methodological audits of NIDS benchmarks, data leakage pitfalls, and fair neural-vs-GBDT trade-off studies. Our findings that (a) static GA pruning hurts under drift, (b) zero-label pseudo-labeling collapses, (c) adaptive GBDTs outperform quantized DNN-BiLSTM on heterogeneous tabular shifts while `A-DL-IID` leads on footprint and UNSW label cost, and (d) LIME and KernelSHAP disagree substantially (`rho = 0.38–0.41`) are directly valuable to *Computers & Security* readers.
- **Realistic Risks & Objections:**
  - Reviewers at *Computers & Security* are strict about **minority-class/per-attack-family performance** and **adversarial/delayed-label threat models**. They may request either a multi-class v2 re-run or additional evaluation under delayed/noisy analyst labels during a major revision round.
  - Requires converting [`final_manuscript.tex`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.tex) from `IEEEtran` to Elsevier `elsarticle` format and adding Highlights + CRediT statements.

### 2.3 *Computer Networks* (Elsevier)
- **Why It Fits Moderately:**
  1. **Zero-Fee Option + Relevant Scope:** Covers network security, traffic analysis, and edge intrusion detection, with **\$0 subscription publishing** (or ~\$2,330–\$2,460 OA).
  2. **Strong Systems Orientation:** Our isolated 9-component latency profile (including PyTorch/SciPy CPU thread-contention analysis and `6.62 ms` atomic INT8 swap) appeals to systems-minded networking reviewers.
- **Realistic Risks & Objections:**
  - Highest desk-rejection / major-revision risk among the three for a purely tabular flow-CSV study: *Computer Networks* reviewers routinely demand **hardware-in-the-loop edge measurements** (e.g., Raspberry Pi / Jetson / DPDK line-rate profiling) or **multi-protocol network/IoT captures** beyond UNSW-NB15 and CICIDS2017. Without physical gateway measurements, *Computer Networks* is a weaker primary match than *IEEE Access* or *Computers & Security*.

---

## 3. Recommended Submission Strategy

1. **If budget or an institutional agreement covers the Gold OA APC (\$2,160 USD):** Submit first to ***IEEE Access*** — strongest thematic continuity with Khan et al. (2025) and Li et al. (2026), fastest turnaround, and highest editorial alignment with soundness-first empirical framework studies.
2. **If a \$0 publication fee is required (or a dedicated security-only venue is preferred):** Submit first to ***Computers & Security*** (after converting LaTeX to `elsarticle` and preparing Elsevier Highlights), framing the cover letter explicitly around leakage-free prequential benchmarking, neural-vs-GBDT adaptive Pareto trade-offs, and honest negative ablations.
3. **Hold *Computer Networks* as a backup option** (or target it only after adding physical ARM gateway profiling and a native IoT protocol capture).
