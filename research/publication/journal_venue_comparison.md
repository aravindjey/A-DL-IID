# Target Journal Venue Comparison & Realistic Recommendation

**Audit Date:** 2026-12-08
**Scope:** Objective evaluation of five candidate peer-reviewed journals for `A-DL-IID` (after executing the Major Revision plan). Policy metrics verified via current 2025–2026 publisher guidelines.

---

## 1. Comparative Journal Evaluation Matrix

| Criterion | **IEEE Access** *(Recommended #1)* | **Journal of Information Security & Applications (JISA, Elsevier)** *(Recommended #2)* | **IEEE Internet of Things Journal (IoT-J)** | **Computers & Security (Elsevier)** | **Expert Systems with Applications (ESWA, Elsevier)** |
|---|---|---|---|---|---|
| **Publisher & Indexing** | IEEE (SCIE, Q2/Q1 eng.) | Elsevier (SCIE, Q1, JIF ~4.4) | IEEE (SCIE, Q1, flagship IoT) | Elsevier (SCIE, Q1, JIF ~6.8) | Elsevier (SCIE, Q1, JIF ~9.4) |
| **Scope Fit for `A-DL-IID`** | **Excellent (Direct match).** Foundational paper (Khan *et al.*, 2025), Komarchesqui *et al.* (2026), and Li *et al.* (2026) were all published in *IEEE Access*. Welcomes thorough empirical, audit, and systems papers. | **Strong.** Practice-driven network/IoT security architectures bridging algorithms and engineering deployments; strong fit once leakage/cooldown fixes & IoT dataset validation are added. | **Moderate–Weak (High Desk-Reject Risk).** Expects IoT-native protocols/hardware testbeds (e.g., MQTT/BLE/Raspberry Pi power/energy measurements), not predominantly UNSW-NB15 & CICIDS2017 tabular CSVs. | **Weak (Explicit AI/ML Moratorium Risk!).** Elsevier's *Computers & Security* enforces a strict policy rejecting papers that apply standard ML/DL pipelines to standard IDS datasets without deep security-system novelty. | **Moderate–Weak (Very Competitive, ~11% acc. rate).** Demands strong methodological/algorithmic novelty in intelligent systems; pure systems integration of standard KS/MMD/replay faces tough novelty pushback. |
| **Expected Novelty Bar** | **Solid engineering + rigorous reproducibility & empirical validity** (explicitly values thorough validation and negative results). | **Strong security engineering + realistic evaluation** (no leakage, fair baselines, practical overhead). | **High IoT-specific systems/protocol + hardware validation.** | **High cybersecurity novelty beyond ML benchmarking.** | **High algorithmic/methodological novelty + broad benchmark suite.** |
| **Publishing Model & APC** | **Gold Open Access Only.** Standard APC: **\$2,160 USD** (~5% IEEE member / ~20% Society member discount; institutional Read & Publish / low-income waivers available). | **Hybrid.** **\$0** (traditional subscription) OR Gold OA (~**\$2,800–\$3,200 USD**). | **Hybrid.** **\$0** up to 8 pages (subscription); **\$175/page mandatory overlength charge** past 8 pages! Gold OA APC ~**\$2,695–\$2,800 USD**. | **Hybrid.** **\$0** (subscription) OR Gold OA (~**\$3,190 USD**). | **Hybrid.** **\$0** (subscription) OR Gold OA (~**\$3,500 USD**). |
| **Format & Length Limits** | IEEE Access double-column template; **no strict page limit / \$0 overlength fee** (recommends <20 pp); requires ORCID, Graphical Abstract on acceptance, and explicit **AI-tool disclosure** in Acknowledgments if applicable. | Elsevier LaTeX/Word; flexible length (typically 12–18 pp); highlights + graphical abstract. | Strict 8-page soft limit (very hard to fit code audit + 7 drift scenarios + 5 ablations + 15 figures without \$1,050+ overlength fees!). | Elsevier Editorial Manager; strict screening against generic ML-IDS papers. | Elsevier Editorial Manager; strict methodological novelty screening. |
| **Realistic Fit Verdict** | **#1 Primary Target** *(if OA APC / institutional deal available)* | **#1 Free-to-Publish Subscription Target** *(if no OA funding)* | **Not Recommended** unless adding live Raspberry Pi/IoT hardware testbed + native IoT dataset | **Not Recommended** (high desk-rejection risk under ML-IDS scope policy) | **Stretch Only** (requires deeper algorithmic novelty beyond heuristic fusion) |

---

## 2. Detailed Strategic Recommendation

1. **Primary Recommendation — *IEEE Access* (Direct Continuity & Best Structural Fit):**
   - **Why:** Both the foundational paper (`DL-IID`, Khan *et al.*, Nov. 2025) and the two closest 2026 concept-drift NIDS benchmarks (`Komarchesqui et al. 2026` survey and `Li et al. 2026` zero-touch prequential NIDS on CICIDS2017) were published in *IEEE Access*. Moreover, *IEEE Access* has **no overlength page fees** (critical for a paper containing a 10-point forensic baseline audit, 7 scenarios, 5 ablations, and rich visualizations) and explicitly evaluates manuscripts on technical soundness, reproducibility, and practical validity rather than subjective hype.
   - **Budget Caveat:** Requires **\$2,160 USD** APC (or an institutional Read & Publish agreement / eligible waiver).
   - **Mandatory Compliance Note:** *IEEE Access* requires an **ORCID ID**, a **Graphical Abstract** upon acceptance, and transparent **disclosure of any AI assistance** in the Acknowledgments section per IEEE publication policy.

2. **Strongest Zero-Fee Alternative — *Journal of Information Security and Applications (JISA, Elsevier)*:**
   - **Why:** If the author does not have Open Access APC funding, *JISA* (Q1, JIF ~4.4) offers a **\$0 subscription publishing track**, welcomes rigorous empirical cybersecurity and intrusion-detection engineering studies, and does not impose *Computers & Security*'s blanket anti-ML-IDS moratorium—provided we fix all Major Revision items (especially adding an IoT-native dataset or clearly bounding scope to edge-gateway NIDS).

3. **Why NOT *Computers & Security*, *IEEE IoT-J*, or *ESWA* (Currently):**
   - **Computers & Security:** High probability of desk rejection under its editorial policy against ML-IDS papers built primarily on standard tabular benchmarks (UNSW-NB15 / CICIDS2017).
   - **IEEE IoT Journal:** High probability of rejection for lacking physical IoT gateway hardware experiments (energy/RAM profiling on Raspberry Pi / Jetson) and IoT-native multi-protocol streaming captures, plus prohibitive **\$175/page** overlength charges beyond 8 pages.
   - **Expert Systems with Applications:** ~11% acceptance rate and high algorithmic novelty bar; reviewers would reject heuristic weighted KS+PSI+MMD+entropy fusion (`0.30/0.20/0.30/0.20`) as insufficiently novel methodologically.

*(Disclaimer: No venue guarantees acceptance; realistic suitability assumes full execution of the Mandatory Major Revisions in `manuscript_revision_plan.md`.)*
