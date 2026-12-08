# Independent Novelty Assessment (`A-DL-IID`)

**Audit Date:** 2026-12-08
**Auditor Role:** Senior ML Research Scientist & Cybersecurity Reviewer
**Scope:** Critical evaluation of all claimed contributions in `research/manuscript/research_paper.md` and `research/manuscript/research_paper.tex` against the 57-paper database (`research/literature/literature_database.csv`) and independent 2024–2026 literature verification.

---

## 1. Executive Novelty Judgment

**`A-DL-IID` does NOT introduce a fundamentally new mathematical algorithm, drift test statistic, neural architecture, or continual learning loss.** Every individual building block—Kolmogorov–Smirnov (KS), Population Stability Index (PSI), unbiased RBF Maximum Mean Discrepancy ($\widehat{\text{MMD}}^2$), normalized predictive entropy, uncertainty-stratified active querying, class-balanced experience replay, proximal $L_2$ weight anchoring, PyTorch INT8 dynamic quantization, LIME, and KernelSHAP—is an **established technique from prior literature**.

Attempting to sell `A-DL-IID` as an *algorithmically novel* deep learning or drift detection method will trigger immediate rejection at top journals (*IEEE IoT Journal*, *Computers & Security*, *ESWA*).

However, **`A-DL-IID` DOES hold a genuine, defensible *empirical, diagnostic, and systems-integration contribution***—provided the manuscript reframes its novelty claims honestly around **four verifiable pillars** rather than inflating algorithmic novelty.

---

## 2. Component-by-Component Novelty Decomposition

| Component in `A-DL-IID` | Classification | Closest Existing Prior Work (Verified) | Independent Assessment |
|---|---|---|---|
| **Forensic code & leakage audit of `DL-IID` (`D1–D10`)** | **Genuinely New Empirical Contribution** | No prior audit of `ahwarkhan/DL-IID` (2025) exists among its 24 citing works; extends methodology critique tradition of Chou & Jiang (2021) and Engelen *et al.* (2021). | **High value.** Exposing UNSW target leakage (`attack_cat`/`id`), CICIDS2017 subset/IP leakage, CICIoMT2024 100% FPR collapse, RF circular K-Means, double-softmax loss floor, and $T=1$ BiLSTM is concrete, reproducible, and immediately useful to the IoT IDS community. |
| **Dual-precision FP32 shadow + INT8 dynamic re-quantization adaptation lifecycle (`94–151 KB`, `<10 ms` swap)** | **Systems / Engineering Contribution (Novel Integration in IoT IDS)** | Static quantized `DNN-BiLSTM` exists in Wang *et al.* (2023), Khan *et al.* (2025), Misrak & Melaku (2025). 2024–2026 adaptive NIDS (`AOC-IDS`, `ReCDA`, `DRIFT-CL`, `GDD-MKA`, `HECATE-IDS`) do not evaluate sub-155 KB INT8 re-quantization lifecycles. Oladipupo *et al.* (2026) uses LoRA on a GRU-AE (anomaly-only, unquantized). | **Defensible systems novelty**, *with an important caveat*: dual-precision shadow training + post-training re-quantization is standard edge-MLOps engineering, and maintaining the FP32 shadow (`319 KB`) + replay buffer (`~672 KB`) requires `~1.1 MB` gateway RAM—meaning it targets Linux IoT gateways, not bare-metal MCUs. |
| **KS + PSI feature-space drift monitoring** | **Existing Technique Adapted** | Standard statistical drift monitors; KS ensembles in IoT streams already published in Chu *et al.* (2024, `EMNCD`, *AIMS Math.*) and Lukats *et al.* (2024). | Not individually novel. |
| **Representation-space RBF-$\widehat{\text{MMD}}^2$ monitoring** | **Existing Technique Adapted** | Gretton *et al.* (2012, JMLR); directly applied to continual NIDS in Xu *et al.* (2026, *Mathematics*, `10.3390/math14142595`). | Not individually novel; directly overlaps Xu *et al.* (2026). |
| **Predictive entropy shift monitoring ($z_H$)** | **Existing Technique Adapted** | Widely used in active/streaming NIDS uncertainty monitoring (e.g., confidence/entropy triggers in `DRIFT-CL`, Saidane *et al.* 2026; active streaming IDS literature). | Not individually novel; furthermore, our audit confirms entropy **fails completely** on overconfident errors (`0` alarms on `CICIDS2017_natural_multiday`). |
| **Stationary-calibrated hybrid multi-signal fusion (`KS + PSI + MMD + Entropy`)** | **Engineering Integration + Genuine Empirical Finding** | Multi-signal unsupervised benchmarking motivated by Lukats *et al.* (2024); cascaded gating in `GDD-MKA` (Fei *et al.*, 2026). | **Mixed.** The fusion formula itself (`0.30/0.20/0.30/0.20` heuristic weights + hardcoded floors) is *ad hoc* engineering, NOT principled theory. However, the **empirical complementarity finding**—that `KS/PSI/MMD` misses UNSW official shift while `Entropy` misses multi-day CICIDS2017—is genuinely illuminating and publishable. |
| **Uncertainty-stratified budgeted querying (60% high-$H$ + 40% random)** | **Existing Technique Adapted** | Standard hybrid uncertainty/random active learning. | **Weakly supported by own ablation!** Ablation 2 shows `Random_Query_B300` *outperforms* `Uncertainty_Stratified` on sudden shift (`89.34%` vs `88.75%`, lower FNR `5.73%` vs `6.81%`), while winning only marginally on recurring (`+0.17 pp`, lower forgetting `0.74%` vs `1.26%`). Cannot be claimed as a breakthrough. |
| **Class-balanced replay (`50% recent + 50% random historical`)** | **Existing Technique Adapted (Misnamed)** | Standard experience replay (Masana *et al.*, 2023); importance-weighted replay in `DRIFT-CL` (2026); DP-Means replay in Guo *et al.* (2025); gradient coresets in Xu *et al.* (2026). | Works measurably (`+1.49 pp` sudden, `+1.13 pp` recurring), **but is NOT Vitter's reservoir sampling** as claimed in the text; it is a 50/50 recency-historical class-balanced buffer. |
| **Proximal $L_2$ weight anchoring ($\lambda = 10^{-3}$)** | **Existing Technique — Empirically Unsupported** | Simplified unweighted version of EWC (Kirkpatrick *et al.*, 2017) / $L_2$-SP. | **Unsupported claim!** Ablation 2 (`No_Proximal_Lambda0`) shows virtually **zero effect**: `88.77%` vs `88.75%` (`+0.02 pp` *better* without proximal!) on sudden shift and `90.35%` vs `90.43%` (`-0.08 pp`, within noise) on recurring. Should NOT be touted as a key contribution unless tuned/validated or removed. |
| **Empirical falsification of static GA pruning, zero-label self-training, and ultra-rare 10-class adaptation** | **Genuinely New Empirical Contribution** | Static GA pruning promoted by Khan *et al.* (2025); pseudo-labeling used in `AOC-IDS` (2024). | **High scientific value.** Showing that offline GA pruning saves only 17.5 KB while costing `-1.58` to `-5.40 pp` under shift, that naive high-confidence pseudo-labeling fails (`-11.89 pp`), and that standard budgeted replay fails on `<0.1%` 10-class attacks (`Worms`) gives actionable guidance to practitioners. |
| **Pre-/post-adaptation LIME & KernelSHAP attribution audit** | **Exploratory (Currently Too Weak for Novelty Claim)** | XAI drift gap noted by Neupane *et al.* (2022) and Gaspar *et al.* (2024). | Conceptually relevant, **but current execution (20 samples, 1 seed, 1 synthetic shift, `nsamples=100` KernelSHAP, mismatched backgrounds, inflated positive cosine) is too underpowered and confounded to stand as a major novelty pillar** without strengthening. |

---

## 3. Competitive Novelty Comparison Table (2023–2026 Literature)

| System / Study | Venue & Year | Backbone & Edge Size | Drift Monitor (Label-Free?) | Adaptation & Forgetting Control | Quantized Lifecycle? | XAI Drift Audit? | Strict Leak-Free Preq. Eval? |
|---|---|---|---|---|---|---|---|
| `DL-BiLSTM` (Wang *et al.*) | *PeerJ CS*, 2023 | Quantized DNN-BiLSTM | None (Static) | None | Static INT8 only | No | No (offline i.i.d.) |
| `DL-IID` (Khan *et al.*) | *IEEE Access*, 2025 | INT8 DNN-BiLSTM + GA (`108–132 KB`) | None (Static) | None | Static INT8 only | Static 1-sample LIME | No (leaks audited `D1–D10`) |
| `AOC-IDS` (Zhang *et al.*) | *IEEE INFOCOM*, 2024 | Contrastive Autoencoder (FP32) | Implicit online | Pseudo-label continual | No | No | Yes |
| `ReCDA` (Yang *et al.*) | *ACM KDD*, 2024 | Deep encoder + classifier (FP32) | Label-scarce shift | 2-stage SSL alignment | No | No | Yes |
| `Li et al.` (Zero-Touch) | *IEEE Access*, 2026 | River streaming trees/linear | **Supervised** DDM/EDDM/ADWIN | Online tree updates | No | No | Yes (5 seeds, CICIDS2017) |
| `DRIFT-CL` (Saidane *et al.*) | *IEEE WCNC*, 2026 | Attention neural IDS (FP32) | **Supervised** loss/acc + conf. | Importance-weighted replay | No | Attention maps | Yes (simulated drift) |
| `GDD-MKA` (Fei *et al.*) | *IEEE SMC*, 2026 | Continual neural IDS + Lite-MCD | Gated stats + adv. classifier | Multi-layer distillation | No | No | Partial |
| `Xu et al.` (MMD Coreset) | *Mathematics*, 2026 | Continual deep NIDS (FP32) | **Label-free** feature MMD | Gradient-matching coresets | No | No | Yes |
| `Oladipupo et al.` | *Computation*, 2026 | LoRA GRU Autoencoder (FP32) | Directional Page-Hinkley (recon.) | LoRA parameter adaptation | No | No | Yes (unsupervised anomaly) |
| `HECATE-IDS` (Javed *et al.*) | *Pervasive Mob. Comput.*, 2026 | Federated sparse graph-transformer | Continual graph memory | Meta-transfer + federated | No (heavy) | Graph XAI | Partial |
| **`A-DL-IID` (This Work)** | *Manuscript, 2026* | **INT8 DNN-BiLSTM (`94–151 KB`, ~1.1 MB gateway RAM)** | **Label-free** KS+PSI+MMD+Entropy *(bugs to fix)* | Budgeted query + class-balanced replay + atomic `<10 ms` INT8 swap | **Yes (Full FP32↔INT8 lifecycle)** | **Preliminary** *(needs fix)* | **Yes on natural shifts** *(fix synthetic UNSW overlap)* |

---

## 4. Unsupported or Overstated Claims to Remove / Soften

1. **Overstated Claim:** *"Reservoir replay"* — Code implements 50% recency / 50% uniform historical eviction, not Vitter's reservoir sampling. Rename accurately to *recency-balanced historical class replay*.
2. **Unsupported Claim:** *"Proximal $L_2$ anchoring mitigates catastrophic forgetting"* — Ablation 2 proves $\lambda = 10^{-3}$ changes Macro-F1 by `-0.02 pp` to `+0.08 pp` (indistinguishable from zero). Either tune/demonstrate a non-trivial regime where $\lambda > 0$ helps or drop it as a claimed core innovation.
3. **Overstated Claim:** *"0.0% stationary false alarms"* — True **only** on synthetic `UNSW_stationary`. On the chronological `Wed_InDist` pre-drift baseline of `CICIDS2017_natural_multiday`, `A-DL-IID` fired at `w = 0` and `w = 1` (600 labels before Thursday); and on `UNSW_gradual_covariate` it fired at `w = 0..5` due to the cooldown reset bug + pre-drift sigmoid tail.
4. **Overstated Claim:** *"Outperforms supervised Oracle ADWIN and Periodic Retrain on CICIDS2017"* — True on Macro-F1 (`+2.91 pp` / `+2.53 pp`), **but omits** that `A-DL-IID` consumed **2,220 labels** vs. **1,860** (`Oracle ADWIN`) and **900** (`Periodic`), and fails global Holm-42 correction against both (`p = 0.206` and `0.427`), surviving only within-scenario Holm-6 (`p = 0.026` / `0.037`).
5. **Overstated Claim:** *"XAI attributions remain stable and improve inter-explainer agreement"* — Based on 20 instances, 1 seed, 1 synthetic shift, undersampled KernelSHAP (`nsamples=100`), mismatched background datasets, and positive-vector cosine similarity while KernelSHAP rank correlation is only $\rho = 0.318$.

---

## 5. Strongest Defensible Contribution Positioning

To maximize acceptance probability at *IEEE Access* or *JISA*, the paper should frame itself explicitly as an **Empirical Audit & Lightweight Systems-Engineering Study** with three defensible contributions:
1. **Forensic Reproducibility Audit (`D1–D10`):** Demonstrating how evaluation shortcuts mask severe non-stationary decay in recent quantized IoT IDS (`DL-IID`), establishing a clean, leak-free multi-day/official-shift benchmark.
2. **Sub-155 KB Adaptive INT8 `DNN-BiLSTM` Lifecycle (`A-DL-IID`):** Demonstrating end-to-end label-free multi-signal monitoring (explaining empirically why feature/representation tests and predictive uncertainty are complementary across distinct natural shifts), budgeted class-balanced replay, and `<10 ms` atomic INT8 re-quantization—with explicit RAM/latency accounting for IoT gateways.
3. **Actionable Negative & Trade-Off Findings:** Quantifying why static offline GA pruning hurts shift adaptability, why naive zero-label pseudo-labeling fails under severe shift, and why ultra-rare `<0.1%` multi-class tail attacks require specialized rare-class sampling beyond standard budgeted replay.
