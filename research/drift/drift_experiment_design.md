# Phase 4: Data Drift Experimental Design

## 1. Theoretical Taxonomy of Distribution Shifts

Following Gama et al. (2014) and Lu et al. (2018), let an IoT network flow at stream step $t$ be represented by $(X_t, Y_t) \sim P_t(X, Y) = P_t(Y|X) P_t(X) = P_t(X|Y) P_t(Y)$. Distribution shift occurs whenever $P_t(X, Y) \neq P_{t+\Delta}(X, Y)$. We explicitly distinguish three distinct statistical mechanisms rather than conflating every shift as "concept drift":

1. **Covariate Shift (Virtual Drift):** $P_t(X) \neq P_{t+\Delta}(X)$ while $P_t(Y|X) = P_{t+\Delta}(Y|X)$. Caused in IoT deployments by firmware updates, device onboarding, network congestion, MTU/rate scaling, or background noise changes.
2. **Prior Probability Shift:** $P_t(Y) \neq P_{t+\Delta}(Y)$ while $P_t(X|Y) = P_{t+\Delta}(X|Y)$. Caused by sudden attack surges (e.g., DDoS wave shifting attack prevalence from 25% to 80%) or quiet nighttime windows.
3. **Real Concept Drift:** $P_t(Y|X) \neq P_{t+\Delta}(Y|X)$. Caused by previously unseen attack families, polymorphic payloads, or altered malicious behavioral signatures requiring decision-boundary revision.

---

## 2. Natural vs. Controlled Synthetic Drift Scenarios

We strictly separate **naturally occurring distribution shifts** from **controlled synthetic drift perturbations** (implemented deterministically in `src/drift/drift_simulator.py` and mirrored in `research/drift/drift_generation.py`):

| Scenario ID | Name | Source / Nature | Shift Mechanism | Temporal Pattern | Description |
|---|---|---|---|---|---|
| **S1a** | **CICIDS2017 Multi-Day Natural Stream** | **Natural** (real multi-day capture) | Real concept + covariate + prior shift | Chronological multi-day | Train on Tuesday (FTP/SSH Brute Force) + Wednesday (DoS Hulk/GoldenEye/Slowloris/Heartbleed); stream chronologically through Thursday (Web Attacks) → Friday (DDoS) → Friday (PortScan) |
| **S1b** | **UNSW-NB15 Official Capture Shift** | **Natural** (official train → test split) | Real capture-day covariate + prior shift (68%→55% attack) | Two-stage shift | Train on `UNSW_NB15_training-set.csv` (175,341 rows); evaluate stream over `UNSW_NB15_testing-set.csv` (82,332 rows) |
| **S2** | **Gradual Covariate Shift** | **Controlled synthetic** on UNSW-NB15 | Covariate shift (bounded congestion/timing/rate scaling) | Logistic transition $\alpha(t) = (1 + e^{-1.2(t - t_0 - 1.5)})^{-1}$ | Smoothly shifts alternating flow features without corrupting labels ($x_j' = x_j(1 + 0.35\alpha s_j) + 0.9\alpha s_j + \epsilon$) |
| **S3** | **Sudden Covariate Shift** | **Controlled synthetic** on UNSW-NB15 | Abrupt covariate shift at $t_0 = T/3$ | Step function ($\alpha = 1.5$ for $t \ge t_0$) | Models abrupt network reconfiguration, gateway firmware change, or sudden congestion |
| **S4** | **Incremental Drift** | **Controlled synthetic** on UNSW-NB15 | Slow linear feature aging | Linear ramp $\alpha(t) = 1.8 \frac{t - t_0 + 1}{T - t_0}$ | Models gradual sensor/device aging and progressive traffic growth |
| **S5** | **Recurring Regime Drift** | **Controlled synthetic** on UNSW-NB15 | Alternating Regimes $A \to B \to A \to B$ | Periodic block switching | Directly evaluates **catastrophic forgetting** when Regime A returns after adapting to Regime B |
| **S6** | **Unseen Attack Emergence** | **Semi-natural** on UNSW-NB15 attack taxonomy | **Real concept drift** + subtle benign covariate shift | 3-phase wave: Known → Unseen → Mixed | Train strictly on `Normal + {Generic, Exploits, Fuzzers}`; withhold `{DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms}` completely; introduce withheld attacks at $t_0$ and mixed traffic at $t_1$ |
| **S0** | **Stationary Control Stream** | **Control** on UNSW-NB15 | None ($P_t = P_0$) | Stationary i.i.d. windows | Verifies detector false-alarm rate (FAR) and guarantees adaptation does not harm stationary performance |

---

## 3. Drift Detection Method Selection & Justification

Rather than implementing arbitrary detectors, we select five theoretically grounded methods spanning both deployment-realistic **label-free** and **supervised oracle** regimes (`src/drift/detectors.py`):

1. **Multivariate Kolmogorov–Smirnov (KS) Top-$k$:** Non-parametric two-sample distribution test on input features $P(X)$; distribution-free and effective for heavy-tailed network flows (supported by Chu et al., 2023/2024).
2. **Population Stability Index (PSI) Top-$k$:** Quantile-binned symmetric KL divergence on input features $P(X)$; interpretable industry standard for covariate shift magnitude.
3. **Representation-Space RBF Maximum Mean Discrepancy ($\text{MMD}^2$):** Unbiased two-sample kernel test on the 128-dim penultimate BiLSTM embeddings $z = \phi_\theta(x)$; captures multivariate joint shifts invisible to univariate marginals (Xu et al., 2026).
4. **Predictive Shannon Entropy Shift:** Monitors normalized output uncertainty $\bar{H}(W_t)$ relative to calibrated stationary baseline; sensitive to real concept drift / novel attacks crossing the decision boundary even when marginal feature shifts are mild.
5. **Supervised Error-Rate Oracles (`ADWIN` & `Page-Hinkley` via `river`):** Included strictly as **upper-bound reference detectors** (assuming immediate ground-truth labels) so we can quantitatively measure how closely our label-free hybrid detector approaches oracle performance without assuming live labels.

---

## 4. Reproducible Deliverables

- Simulation engine: `src/drift/drift_simulator.py` and standalone runner `research/drift/drift_generation.py`
- Interactive analysis notebook: `research/drift/drift_analysis.ipynb`
- Logged window-by-window degradation metrics: `results/logs/phase4_drift_degradation.json` and `research/drift/drift_degradation_summary.csv`
