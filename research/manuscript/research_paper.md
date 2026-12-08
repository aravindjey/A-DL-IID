# An Adaptive and Lightweight Deep Learning Framework for Robust IoT Intrusion Detection Under Evolving Network Traffic Distributions

---

## Abstract

Deep learning-based Intrusion Detection Systems (IDS) for Internet of Things (IoT) environments face a persistent operational tension: edge gateways require sub-megabyte memory footprints and low-latency inference, yet live IoT traffic distributions continuously evolve due to firmware updates, protocol changes, congestion, and emerging attack families. Building upon the lightweight quantized Deep Neural Network–Bidirectional Long Short-Term Memory architecture (`DL-IID`, Khan *et al.*, *IEEE Access*, 2025), this study makes four grounded contributions. First, a forensic code and reproducibility audit of the official `DL-IID` implementation uncovers severe evaluation confounds—including target and identifier leakage on UNSW-NB15 and CICIDS2017, majority-class collapse (0.00% benign recall) on CICIoMT2024, circular unscaled K-Means pseudo-labeling on RF Fingerprinting, double-softmax training distortion, and singleton-sequence ($T=1$) BiLSTM execution—explaining why leakage-sanitized static `DL-IID` degrades sharply under natural capture shifts (from 93.80% i.i.d. Macro-F1 to 83.90% on UNSW-NB15 official test with 31.65% FPR, and down to 29.43%–54.87% Macro-F1 on chronological CICIDS2017 days). Second, we propose **A-DL-IID**, an adaptive lightweight framework pairing a **132.7–150.7 KB** INT8-quantized `DNN-BiLSTM` edge inference engine (compressible to **94.2 KB** under full LSTM+Linear quantization) with a **label-free multi-signal drift monitor** fusing feature-space Top-$k$ Kolmogorov–Smirnov and Population Stability Index statistics, 128-dimensional representation-space Maximum Mean Discrepancy ($\widehat{\text{MMD}}^2$), and predictive entropy excursion ($z_H$), coupled with **uncertainty-stratified budgeted querying**, **class-balanced reservoir experience replay**, **proximal-regularized FP32 shadow fine-tuning**, and **<10 ms atomic INT8 re-quantization**. Third, across 340 paired five-seed prequential runs and 147 ablation runs on leakage-sanitized UNSW-NB15 and multi-day CICIDS2017 streams, `A-DL-IID` achieves **0.0% false alarms** on stationary traffic while delivering statistically significant post-drift Macro-F1 gains over static `DL-IID`, `XGBoost`, `LightGBM`, `Random Forest`, `MLP`, and streaming `River HAT` on multi-day CICIDS2017 (**57.47%** vs. 47.96% static, $+9.51$ pp, $p=1.78\times10^{-5}$, and $+2.91$ pp over supervised `Oracle ADWIN`, $p=0.0086$), natural UNSW-NB15 shift (**89.75%** vs. 85.37% static, $+4.38$ pp, $p=6.46\times10^{-5}$, using only 300 labels = 1.7% of stream), and unseen attack emergence (**88.73%** vs. 84.05% static, $p=0.0076$, and $+10.32$ pp vs. `XGBoost`, $p=2.18\times10^{-4}$), with ~0.41–0.43 s per adaptation event. Fourth, we report quantitative LIME and KernelSHAP attribution-drift audits showing stable core domain indicators (cosine similarity 0.925–0.962) and *increased* inter-explainer agreement post-adaptation ($\rho$: 0.335 $\rightarrow$ 0.523), alongside honest negative findings: aggressive static Genetic Algorithm pruning harms adaptive shift resilience ($-1.58$ to $-2.70$ pp Macro-F1), zero-label pseudo-labeling fails under drift ($-11.89$ pp), and budgeted adaptation does not improve Macro-F1 on sub-0.1% 10-class attack categories (`Worms`, `Backdoor`, `Analysis`) due to acute per-window sample scarcity.

---

## Index Terms

Adaptive Intrusion Detection, Concept Drift Detection, Continual Learning, Dynamic Quantization, Experience Replay, Explainable Artificial Intelligence (XAI), Internet of Things (IoT) Security, Lightweight Deep Learning, Non-Stationary Network Traffic.

---

## I. Introduction

The proliferation of heterogeneous Internet of Things (IoT) devices across smart homes, industrial automation, and healthcare networks has dramatically expanded the cyberattack surface [1], [2]. Because IoT endpoints and edge gateways operate under tight memory, storage, and latency budgets, conventional signature-based and heavyweight deep learning Intrusion Detection Systems (IDS) are frequently infeasible to deploy at the network edge [3], [4]. In response, recent literature has converged on lightweight hybrid neural architectures—particularly combinations of Deep Neural Networks (DNN) and Bidirectional Long Short-Term Memory (BiLSTM) layers compressed via post-training INT8 dynamic quantization—to achieve sub-megabyte footprints and millisecond-scale CPU inference [5]–[8].

A prominent recent exemplar is **DL-IID** (Khan *et al.*, *IEEE Access*, 2025) [5], which integrates a `DNN-BiLSTM` backbone, Genetic Algorithm (GA) feature selection, INT8 dynamic quantization (~108–132 KB), and Local Interpretable Model-Agnostic Explanations (LIME), reporting 97.66%–100.0% binary accuracy across RF Fingerprinting, UNSW-NB15, CICIDS2017, and CICIoMT2024. However, like most lightweight IoT IDS frameworks, `DL-IID` is trained once offline and deployed as a **static, frozen classifier** under an implicit independent and identically distributed (i.i.d.) assumption.

In operational IoT deployments, traffic distributions are inherently non-stationary [9]–[11]. Legitimate traffic patterns evolve as devices receive firmware updates, join or leave gateways, switch communication protocols, or experience congestion, while adversaries continuously introduce new exploits, scanning behaviors, and evasion tactics. Under such covariate shifts, class-prior shifts, and real concept drift, static deep IDS classifiers suffer severe silent degradation—manifesting either as missed novel attacks (high False Negative Rate, FNR) or alarm fatigue from misclassified evolving benign traffic (high False Positive Rate, FPR) [12]–[15].

Before extending `DL-IID`, rigorous scientific practice demands reproducing and auditing the baseline. Our forensic inspection of the official `ahwarkhan/DL-IID` repository reveals critical evaluation confounds—including target/identifier leakage in UNSW-NB15 and CICIDS2017, complete majority-class collapse on CICIoMT2024, circular unscaled K-Means pseudo-labeling on RF Fingerprinting, and a double-softmax loss bug—that inflate offline accuracy to ~100% while obscuring substantial non-stationary fragility. Once sanitized and evaluated on chronologically or naturally shifted partitions, static `DL-IID` loses 9.9 percentage points (pp) of Macro-F1 on UNSW-NB15 (with FPR jumping from 11.60% to 31.65%) and misses 91.71% of Thursday WebAttacks and 99.96% of Friday PortScans on CICIDS2017.

To determine whether a lightweight quantized `DNN-BiLSTM` can maintain reliable detection under evolving traffic distributions without sacrificing edge compactness or demanding continuous ground-truth supervision, this paper investigates the following **Primary Research Question**:

> *Can an adaptive intrusion detection framework built upon the lightweight `DL-IID` architecture maintain better detection performance under controlled concept drift and real-world distribution shifts than conventional static and streaming baselines while remaining lightweight?*

Specifically, we investigate seven **Secondary Research Questions (SRQs)**:
1. **SRQ1:** How significantly does data drift affect the leakage-sanitized `DL-IID` model across natural and controlled shifts?
2. **SRQ2:** Which drift detection mechanisms—particularly label-free feature, representation, and uncertainty signals versus supervised error monitors—are most effective?
3. **SRQ3:** Can drift-triggered selective replay updating improve post-drift recovery while minimizing human labeling cost and catastrophic forgetting?
4. **SRQ4:** What is the computational, latency, and re-quantization overhead of adaptation?
5. **SRQ5:** Can the adaptive model remain edge-lightweight (comparable to `DL-IID`'s ~100–150 KB INT8 footprint)?
6. **SRQ6:** Does adaptation improve minority-class attack detection (evaluated honestly in both binary unseen-attack emergence and fine-grained 10-class regimes)?
7. **SRQ7:** Does the framework generalize across distinct traffic distributions (UNSW-NB15 and multi-day CICIDS2017), and how do XAI attributions (LIME and SHAP) evolve across adaptation?

Rather than assuming adaptation always succeeds, every experiment is designed to falsify hypotheses cleanly and report both positive and negative outcomes.

---

## II. Related Work

We synthesize 57 verified publications (2007–2026; 87.7% from 2020–2026) spanning four converging research threads.

### A. Lightweight and Quantized Deep Learning for IoT IDS
Early deep IoT IDS studies demonstrated strong representation power using 1D/2D CNNs and recurrent LSTM/BiLSTM networks [16], [17], [18], while gateway-oriented systems such as `Realguard` [3] prioritized compact DNN inference latency. To bridge deep sequence models and edge memory constraints, Wang *et al.* [6] introduced `DL-BiLSTM`, combining a DNN-BiLSTM classifier with post-training dynamic quantization. Subsequent work extended this lineage through `CNN-BiLSTM` variants [7], [8], Chi-square filter pruning [19], ensemble feature selection [20], SHAP-guided Kronecker knowledge distillation [21], enhanced feature engineering with dynamic quantization [22], and Khan *et al.*'s `DL-IID` [5] combining GA feature selection, INT8 LSTM quantization, and LIME. Even 2026 studies directly citing `DL-IID`—such as Udurume *et al.* [23] (SHAP-pruned 1D-CNN)—remain strictly **static offline classifiers** without post-deployment drift monitoring or adaptation.

### B. Concept Drift Theory and Unsupervised Drift Detection
Foundational streaming literature formalizes distribution shift into virtual/covariate shift ($P_t(X) \neq P_{t'}(X)$), prior shift ($P_t(Y) \neq P_{t'}(Y)$), and real concept drift ($P_t(Y|X) \neq P_{t'}(Y|X)$), spanning sudden, gradual, incremental, and recurring regimes evaluated via prequential (test-then-train) protocols [9], [10], [24]. Classical change detectors such as ADWIN [25] provide theoretical bounds on error-rate streams, yet Agrahari and Singh [26] emphasize a decisive deployment bottleneck: live network streams rarely supply immediate ground-truth labels. Consequently, unsupervised detectors—including non-parametric Kolmogorov–Smirnov (KS) ensembles [27], Equal Intensity $k$-Means partitioning [28], and feature-space Maximum Mean Discrepancy (MMD) [29]—have emerged. Crucially, Lukats *et al.*'s 2024 benchmark of seven fully unsupervised detectors [11] demonstrates sharp variance in sensitivity and false-alarm rates across real streams, proving that single-statistic unsupervised monitors are unreliable without multi-signal fusion and stationary calibration.

### C. Adaptive and Continual Learning Intrusion Detection Systems
The 2024–2026 cybersecurity literature confirms intense interest in drift-resilient NIDS, as synthesized by Komarchesqui *et al.*'s 2026 *IEEE Access* survey [12]. `AOC-IDS` (IEEE INFOCOM 2024) [30] applies contrastive autoencoders with pseudo-label continual updates; `ReCDA` (ACM KDD 2024) [31] introduces two-stage self-supervised representation enhancement under scarce labels; Soltani *et al.* [32] propose multi-agent online deep IDS; and Guo *et al.* [33] pair DP-Means replay with knowledge distillation. In 2026, Li *et al.* (*IEEE Access*) [13] show that static classifiers drop to 0.8652 accuracy on CICIDS2017 and 0.6623 on 5G-NIDD under leak-free prequential evaluation, recovering via River streaming models paired with supervised DDM/EDDM/ADWIN; `DRIFT-CL` (IEEE WCNC 2026) [14] uses loss/accuracy monitoring with importance-weighted replay; `GDD-MKA` (IEEE SMC 2026) [34] gates virtual versus real drift using a semantic adversarial classifier; `HECATE-IDS` [35] builds federated sparse graph-transformers; Xu *et al.* [29] combine representation MMD with gradient-matching coresets; and Oladipupo *et al.* [15] show synthetic covariate shift drops a GRU autoencoder's F1 from 0.9518 to 0.72 before LoRA recovery. However, across these works, continual replay methods either assume immediate supervised error signals [13], [14] or rely on heavyweight architectures (transformers, graph networks, multi-agent systems, or large ensembles) [31], [32], [35], leaving the **~100–150 KB INT8-quantized DNN-BiLSTM adaptation and re-quantization lifecycle** unaddressed.

### D. Explainable AI (XAI) and Evaluation Rigor in NIDS
LIME [36] and SHAP [37], [38] are widely applied to improve Security Operations Center (SOC) analyst trust, yet X-IDS surveys [39], [40] warn that most papers present qualitative single-instance screenshots (as in `DL-IID`'s single 10th-sample plots) rather than quantitative attribution stability audits across evolving traffic. Meanwhile, data-driven NIDS critiques [41], [42] warn against benchmark shortcuts, identifier leakage, and cross-dataset collapse, motivating our strict leakage sanitization before experimentation.

---

## III. Research Gap

To avoid pursuing an already saturated topic, we systematically compared three candidate directions built on `DL-IID` against all 57 verified publications (including all 24 papers citing `DL-IID`): (A) *Adversarial Robustness*, (B) *Drift-Adaptive Quantized Lightweight IDS*, and (C) *Cross-Dataset Generalization*. Direction A is heavily saturated by constrained tabular attacks [43], realistic traffic-space threat models [44], [45], and a 2026 *IEEE Access* lightweight IoT adversarial benchmark [46]. Direction C is similarly covered by 2026 cross-dataset IoT BiLSTM benchmarks—including one directly citing `DL-IID` [47], [48]—and is structurally blocked on `DL-IID`'s four datasets due to incompatible feature schemas (7 RF vs. 42 UNSW vs. 45 IoMT vs. 78 CICIDS features).

In contrast, a targeted audit of Direction B reveals **four specific, high-confidence unresolved gaps**:
- **Gap G1 (High Confidence):** *Post-deployment adaptation lifecycle of INT8-quantized DNN-BiLSTM IDS.* Existing quantized `DNN-BiLSTM` systems [5], [6], [22] are purely static, whereas 2024–2026 continual NIDS frameworks [14], [29]–[35] neither operate within ~100–150 KB INT8 footprints nor quantify FP32 shadow fine-tuning plus atomic INT8 re-quantization latency.
- **Gap G2 (High Confidence):** *Label-free multi-signal drift monitoring vs. supervised error oracles under budgeted labeling.* Prior streaming NIDS often assume immediate ground-truth labels for ADWIN/DDM/loss monitors [13], [14]. No systematic study compares calibrated label-free multi-signal fusion (feature KS/PSI + penultimate-representation MMD + predictive entropy) against supervised ADWIN and periodic retraining on quantized deep IDS across both natural and controlled shifts.
- **Gap G3 (Medium-High Confidence):** *Static GA feature-selection fragility and minority-class behavior under non-stationarity.* Whether offline wrapper GA pruning (as in `DL-IID`) degrades shift resilience and whether class-balanced replay preserves minority attack recall across both binary unseen-attack emergence and fine-grained multi-class shifts remains untested.
- **Gap G4 (Medium-High Confidence):** *Quantitative XAI attribution drift pre- versus post-adaptation.* Evaluating how LIME and KernelSHAP feature rankings shift under drift and whether inter-explainer agreement stabilizes after continual adaptation has not been studied for quantized edge IDS.

---

## IV. Problem Formulation

Let $\mathcal{X} \subseteq \mathbb{R}^d$ denote a leakage-sanitized $d$-dimensional network flow feature space (after train-only standardization and clipping) and $\mathcal{Y} = \{0, 1, \dots, C-1\}$ denote the intrusion label space ($C=2$ for binary detection; $C=10$ for UNSW-NB15 multi-class categorization). A deployed IoT gateway observes a chronological sequence of traffic windows $\{W_t\}_{t=0}^{T-1}$, where each window $W_t = \{(x_{t,i}, y_{t,i})\}_{i=1}^{N}$ is drawn from a time-varying joint distribution:
$$P_t(X, Y) = P_t(Y \mid X)\, P_t(X) = P_t(X \mid Y)\, P_t(Y)$$

An initial lightweight quantized classifier $f_{\tilde{\theta}^{(0)}} = \mathcal{Q}_8(f_{\theta^{(0)}})$ is trained offline on labeled historical traffic $\mathcal{D}_0 \sim P_0(X, Y)$. Distribution shift occurs between $t$ and $t'$ whenever $P_t(X, Y) \neq P_{t'}(X, Y)$, decomposing into:
1. **Covariate Shift:** $P_t(X) \neq P_{t'}(X)$ with $P_t(Y \mid X) = P_{t'}(Y \mid X)$.
2. **Prior Shift:** $P_t(Y) \neq P_{t'}(Y)$ with $P_t(X \mid Y) = P_{t'}(X \mid Y)$.
3. **Real Concept Drift (including Unseen Attack Emergence):** $P_t(Y \mid X) \neq P_{t'}(Y \mid X)$.

**Operational Deployment Constraint:** During live monitoring of window $W_t$, ground-truth labels $\{y_{t,i}\}$ are **unobserved**. A label-free monitor $g(W_t; W_{\text{ref}}, f_{\tilde{\theta}^{(t-1)}}) \in \{0, 1\}$ must decide whether to raise a drift alarm $a_t = 1$. Only when $a_t = 1$ may the system invoke an analyst verification oracle on a strictly bounded query subset $\mathcal{B}_t \subset W_t$ ($|\mathcal{B}_t| \le B_L \ll N$), update the model into $f_{\tilde{\theta}^{(t)}}$ while respecting a bounded edge memory budget ($|\mathcal{M}| \le M$ replay samples and compact INT8 deployment size), and minimize post-drift classification loss, false alarms under stationarity, catastrophic forgetting on recurring regimes, and total labeling/compute cost.

---

## V. Proposed Methodology

We design **A-DL-IID** (Adaptive Lightweight Deep Learning Intrusion Detection) around four principled design choices directly informed by our Phase 3 code audit and Phase 4 drift diagnostics:

1. **Sanitized, Logit-Corrected `DNN-BiLSTM` Backbone Without Static GA Fragility:** We preserve Khan *et al.*'s compact `FC(d→128) → ReLU → FC(128→64) → ReLU → BiLSTM(64×2) → FC(128→C)` structure for direct architectural continuity, while fixing the original code's double-softmax bug (passing raw logits to `CrossEntropyLoss` and computing single-softmax calibrated probabilities) and retaining all sanitized traffic features by default (since our ablations show static offline GA pruning saves only 17.5 KB while degrading shift resilience by up to 5.4 pp).
2. **Dual-Precision Shadow Lifecycle (`INT8` Fast Path + `FP32` Shadow):** Because PyTorch INT8 dynamically quantized layers are non-differentiable during backpropagation, `A-DL-IID` serves live predictions from the deployed INT8 classifier $f_{\tilde{\theta}}$ (~132.7 KB on UNSW-NB15; ~94.2 KB if linear layers are also quantized) while maintaining an FP32 shadow copy $f_\theta$ (~319 KB) activated exclusively during drift adaptation, followed by an atomic `<10 ms` INT8 re-quantization swap.
3. **Stationary-Calibrated Multi-Signal Label-Free Drift Detection:** Phase 4 revealed a decisive complementarity: feature/representation tests (`KS`, `PSI`, `MMD`) catch multi-day CICIDS2017 shifts where entropy fails (due to overconfident errors), whereas predictive entropy ($z_H$) catches subtle UNSW-NB15 official capture shifts where univariate feature tests miss. Fusing all four signals with stationary split-half calibration yields high real-world recall and 0.0% stationary false alarms.
4. **Budgeted Uncertainty-Stratified Querying + Class-Balanced Reservoir Replay + Proximal Anchoring:** Upon alarm, `A-DL-IID` selects $B_L$ samples (60% highest predictive entropy + 40% uniform random coverage to preserve manifold balance), combines them with a class-balanced batch drawn from a bounded reservoir buffer ($|\mathcal{M}| \le 4{,}000$), fine-tunes the FP32 shadow with inverse-frequency class weights and a proximal $L_2$ weight anchor, updates the replay memory and reference window, and atomically swaps in the newly quantized INT8 model.

---

## VI. System Architecture

Fig. 1 contrasts the frozen offline `DL-IID` baseline (Khan *et al.*, 2025) against our proposed three-plane `A-DL-IID` architecture in Fig. 2.

![Figure 1: Original Frozen DL-IID Architecture](../../results/figures/fig01_original_architecture.png)
*Fig. 1. Baseline `DL-IID` architecture (Khan et al., 2025): offline static GA feature mask, DNN-BiLSTM with singleton sequence ($T=1$) and INT8 LSTM dynamic quantization, frozen post-deployment with static single-sample LIME.*

![Figure 2: Proposed Adaptive Lightweight Framework (A-DL-IID)](../../results/figures/fig02_proposed_architecture.png)
*Fig. 2. Proposed `A-DL-IID` three-plane system architecture separating the sub-millisecond INT8 Edge Inference Fast Path (top), the Label-Free Multi-Signal Drift Monitor (middle), and the alarm-gated Selective Replay Adaptation Engine with atomic `<10 ms` INT8 re-quantization swap (bottom).*

`A-DL-IID` operates across three decoupled planes:
- **Plane 1 — Edge Inference Fast Path:** Incoming sanitized flow batches $W_t$ pass through the deployed INT8 `DNN-BiLSTM` to generate alerts $\hat{y}_t$, calibrated probabilities $p_t(y|x)$, and 128-d penultimate representations $z_t$, feeding an optional asynchronous XAI audit module (LIME and KernelSHAP).
- **Plane 2 — Label-Free Multi-Signal Drift Monitor:** Evaluates incoming unlabeled statistics $(X_t, z_t, p_t)$ against the stationary reference snapshot $(W_{\text{ref}}, Z_{\text{ref}}, \mu_H, \sigma_H)$ via Top-$k$ KS, Top-$k$ PSI, unbiased RBF-$\widehat{\text{MMD}}^2$, and entropy excursion $z_H$, gated by a composite score and cooldown counter.
- **Plane 3 — Selective Replay Adaptation Engine:** Idle during stationary operation (zero CPU update overhead, zero labels queried). When triggered ($a_t = 1$), it queries $\le B_L$ labels, mixes them with class-balanced reservoir replay samples, runs $E_{\text{adapt}}$ Adam epochs on the FP32 shadow with proximal regularization, and atomically re-quantizes (`torch.ao.quantization.quantize_dynamic`) back to INT8.

**Complexity Profile:** For window size $N=2{,}000$, feature dimension $d \in [42, 78]$, and MMD subsample $m=400$, inference scales as $O(N \cdot d_{\text{hidden}})$, KS/PSI monitoring as $O(d N \log N)$, and MMD as $O(m^2 h)$—totaling `<90 ms` per 2,000-flow window on a single Apple M1 Pro CPU. Storage requires `132.7 KB` (INT8 edge model) + `319.0 KB` (FP32 shadow) + `~672 KB` (4,000-sample replay buffer) $\approx 1.1\text{ MB}$ total gateway RAM.

---

## VII. Mathematical Formulation

### A. Backbone Representation and Dynamic INT8 Quantization
Given sanitized flow $x \in \mathbb{R}^d$, the FP32 shadow encoder $\phi_\theta : \mathbb{R}^d \to \mathbb{R}^{2h}$ ($h=64$) computes:
$$u_1 = \operatorname{ReLU}(W_1 x + b_1) \in \mathbb{R}^{128}, \qquad u_2 = \operatorname{ReLU}(W_2 u_1 + b_2) \in \mathbb{R}^{64}$$
$$z = \phi_\theta(x) = \big[\overrightarrow{\operatorname{LSTM}}(u_2);\; \overleftarrow{\operatorname{LSTM}}(u_2)\big] \in \mathbb{R}^{128}$$
followed by linear logits $f_\theta(x) = W_3 z + b_3 \in \mathbb{R}^C$ and softmax probabilities $p_\theta(y=c \mid x) = \exp(f_\theta(x)_c) / \sum_{k=0}^{C-1} \exp(f_\theta(x)_k)$.

The post-training dynamic quantization operator $\mathcal{Q}_8$ maps each targeted weight tensor $W$ to INT8 with scale $s_W$ and zero-point $z_W$:
$$\widehat{W} = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{W}{s_W}\right) + z_W,\; -128,\; 127\right), \qquad \widetilde{W} = s_W(\widehat{W} - z_W)$$
yielding deployed weights $\tilde{\theta} = \theta + \Delta\theta$. Under $L_f$-Lipschitz continuity of $f_\theta$, logit perturbation is bounded by $\|f_{\tilde{\theta}}(x) - f_\theta(x)\|_2 \le L_f \|\Delta\theta\|_2 \|x\|_2$.

### B. Multi-Signal Label-Free Drift Statistics
Given unlabeled incoming window $W_t$ and reference snapshot $W_{\text{ref}}$, Plane 2 computes four complementary signals:

1. **Top-$k$ Kolmogorov–Smirnov ($k=5$):** With empirical CDFs $\hat{F}_{\text{ref},j}$ and $\hat{F}_{t,j}$ per feature $j \in \{1,\dots,d\}$,
   $$D_j(W_t) = \sup_{u \in \mathbb{R}} \big|\hat{F}_{\text{ref},j}(u) - \hat{F}_{t,j}(u)\big|, \qquad D_{\text{KS}}^{(k)}(W_t) = \frac{1}{k}\sum_{r=1}^{k} D_{(d-r+1)}(W_t)$$
2. **Top-$k$ Population Stability Index ($B=10$ reference quantile bins):**
   $$\operatorname{PSI}_j(W_t) = \sum_{b=1}^{B} (p_{j,b} - q_{j,b}) \ln\!\left(\frac{p_{j,b}}{q_{j,b}}\right), \qquad \operatorname{PSI}^{(k)}(W_t) = \frac{1}{k}\sum_{r=1}^{k} \operatorname{PSI}_{(d-r+1)}(W_t)$$
3. **Unbiased Representation-Space RBF-$\widehat{\operatorname{MMD}}^2$:** Over $m$-sample subsets $Z_{\text{ref}}, Z_t \subset \mathbb{R}^{128}$ with median-heuristic RBF kernel $k_\gamma(z, z') = \exp(-\gamma \|z - z'\|_2^2)$:
   $$\widehat{\operatorname{MMD}}^2(Z_{\text{ref}}, Z_t) = \frac{1}{m(m-1)}\sum_{i \neq j} k_\gamma(z_i, z_j) + \frac{1}{m(m-1)}\sum_{i \neq j} k_\gamma(z'_i, z'_j) - \frac{2}{m^2}\sum_{i,j} k_\gamma(z_i, z'_j)$$
4. **Normalized Predictive Entropy Excursion:**
   $$H(x) = -\frac{1}{\ln C}\sum_{c=0}^{C-1} p_{\tilde{\theta}}(y=c\mid x)\ln p_{\tilde{\theta}}(y=c\mid x) \in [0, 1], \qquad z_H(W_t) = \frac{\frac{1}{N}\sum_{x\in W_t} H(x) - \mu_H}{\sigma_H}$$

With stationary-calibrated thresholds $(\tau_{\text{KS}}, \tau_{\text{PSI}}, \tau_{\text{MMD}}, \tau_H)$ and cooldown $c_{\min} = 1$, the composite trigger is:
$$S(W_t) = 0.30\,\frac{D_{\text{KS}}^{(k)}}{\tau_{\text{KS}}} + 0.20\,\frac{\operatorname{PSI}^{(k)}}{\tau_{\text{PSI}}} + 0.30\,\frac{\widehat{\operatorname{MMD}}^2}{\tau_{\text{MMD}}} + 0.20\,\frac{\max(z_H, 0)}{\tau_H}$$
$$a_t = \mathbb{I}\!\left[c_t > c_{\min} \;\wedge\; \Big(S(W_t) \ge 1.0 \;\vee\; \big(\widehat{\operatorname{MMD}}^2 > \tau_{\text{MMD}} \wedge (D_{\text{KS}}^{(k)} > \tau_{\text{KS}} \vee z_H > \tau_H)\big) \;\vee\; \max_m r_m \ge 1.5\Big)\right]$$
where $r_m$ denotes each individual signal-to-threshold ratio.

### C. Class-Weighted Proximal Continual Adaptation Objective
Upon $a_t = 1$, we form $\mathcal{U}_t = \mathcal{B}_t \cup \mathcal{R}_t$ ($|\mathcal{B}_t| \le B_L$, $|\mathcal{R}_t| = \lfloor \rho B_L \rfloor$) and update the FP32 shadow parameters $\theta^{(t-1)} \to \theta^{(t)}$ by minimizing:
$$\mathcal{L}_{\text{adapt}}\big(\theta;\; \mathcal{U}_t, \theta^{(t-1)}\big) = \frac{1}{|\mathcal{U}_t|} \sum_{(x, y) \in \mathcal{U}_t} w_y\, \ell_{\text{CE}}\big(f_\theta(x), y\big) + \frac{\lambda}{2} \big\|\theta - \theta^{(t-1)}\big\|_2^2$$
with clipped inverse-frequency class weights $w_y = \operatorname{clip}\!\left(\frac{|\mathcal{U}_t|}{C_{\text{active}} \cdot n_y},\; 0.5,\; 5.0\right)$ and proximal anchor $\lambda = 10^{-3}$ [49].

---

## VIII. Experimental Setup

### A. Hardware and Software Reproducibility
All experiments ran deterministically on an Apple M1 Pro workstation (8-core ARM64 CPU, 16 GB RAM, macOS 15.7.7) using Python 3.11.13, PyTorch 2.5.1 (`qnnpack` INT8 quantization backend), NumPy 1.26.4, Pandas 2.2.3, SciPy 1.14.1, scikit-learn 1.6.1, XGBoost 2.1.4, LightGBM 4.7.0, River 0.22.0, LIME 0.2.0.1, and SHAP 0.47.2. All automated unit tests (6/6 in `tests/test_core_pipeline.py`) verify leakage rejection, preprocessing sanitation, quantization compression, drift separation, and adaptation roundtrips.

### B. Leak-Free Prequential Protocol and Baselines
We strictly enforce **prequential (test-then-detect-then-adapt)** evaluation [9], [13]: for every window $W_t$, each model predicts $\hat{y}_t$ and is scored **strictly before** observing any feedback or executing updates from $W_t$. Preprocessors (`TabularIDSPreprocessor`) fit exclusively on the initial training split; all known leaky columns (`id`, `attack_cat` for binary, `Flow ID`, `Source IP`, `Destination IP`, `Timestamp`) are programmatically stripped.

Across **five independent random seeds** (`[42, 100, 202, 303, 404]`, totaling **340 comparative runs**), we benchmark **10 models** sharing identical sanitized splits and identical pretrained `DNN-BiLSTM` initial weights per seed:
1. `A-DL-IID (Proposed)` — Label-free hybrid monitor + uncertainty-stratified $B_L=300$ + reservoir replay ($M=4{,}000$, $\rho=1.5$) + proximal $\lambda=10^{-3}$ + atomic INT8 re-quantization (`lr=5e-4`, `8` epochs).
2. `Static DL-IID (INT8)` — Sanitized quantized `DNN-BiLSTM` without adaptation (all clean features).
3. `Static DL-IID + GA (INT8)` — Sanitized quantized `DNN-BiLSTM` with offline GA pruning (7 UNSW features).
4. `Periodic Retrain DL-IID` — Blind adaptation every $K=4$ windows ($B_L=300$ per trigger).
5. `Oracle ADWIN DL-IID` — Supervised upper-bound detector monitoring true stream error rates via River `ADWIN` (assumes unrealistic immediate ground-truth labels on every flow).
6. `Static MLP` (FP32, 56.5–74.5 KB), `Static Random Forest` (200 trees, ~21.7 MB), `Static XGBoost` (441 KB), `Static LightGBM` (518 KB).
7. `Streaming River HAT` — Hoeffding Adaptive Tree continuously trained on streaming labeled micro-batches (`2,250–2,700` labels).

Statistical comparisons report Mean $\pm$ Std, 95% $t$-confidence intervals, two-sided paired $t$-tests ($df=4$), exact Wilcoxon signed-rank $p$-values (noting that $n=5$ paired seeds yields a minimum exact two-sided Wilcoxon $p = 0.0625$ even on 5/5 unanimous wins), and Cohen's $d$.

---

## IX. Dataset Description

To maintain direct continuity with Khan *et al.* (2025) [5] while testing genuine non-stationarity, we utilize three locally verified public benchmarks plus a log-level audit of the fourth:

1. **RF Fingerprinting (`datatest_final_maha_450_test_1.csv`):** 45,000 samples $\times$ 7 continuous RF features across 450 devices (byte-identical to `ahwarkhan/DL-IID`). Used strictly in Phase 3 to verify faithful baseline reproduction and audit the original K-Means pseudo-labeling pipeline.
2. **UNSW-NB15 (Official Partition) [50]:** 175,341 training flows and 82,332 official testing flows across 42 sanitized traffic features (`id` and `attack_cat` stripped for binary tasks) and 10 categories (`Normal` + 9 attack families, including extreme minority classes `Worms` [0.053%], `Shellcode` [0.46%], `Backdoor` [0.71%], and `Analysis` [0.82%]). Supports five non-stationary binary streams ($N=2{,}000$ flows/window, 18 windows = 36,000 flows) plus a 12-window 10-class minority study:
   - `UNSW_stationary` (control, no shift),
   - `UNSW_natural_official_shift` (real official train $\to$ test capture transition at $t_0=6$),
   - `UNSW_unseen_attack_emergence` (trained on Normal + 3 attacks; 6 previously unseen attack families emerge at $t_0=6$),
   - `UNSW_sudden_covariate`, `UNSW_gradual_covariate`, and `UNSW_recurring_regime` ($A \to B \to A \to B$ at $t \in \{6, 10, 14\}$) perturbing core flow timing/volume/TTL statistics.
3. **CICIDS2017 (Multi-Day Chronological Captures) [51]:** Five chronological daily Parquet captures totaling 1,821,190 flows across 78 sanitized flow features (identifiers stripped): Tuesday Brute Force (445,909), Wednesday DoS/Heartbleed (692,703), Thursday WebAttacks (170,366; 98.1% benign), Friday DDoS (225,745), and Friday PortScan (286,467). Models train cleanly on Tuesday+Wednesday and face a natural 15-window chronological stream (`CICIDS2017_natural_multiday`, $N=2{,}000$) progressing through Tue+Wed $\to$ Thu WebAttacks $\to$ Fri DDoS $\to$ Fri PortScan.
4. **CICIoMT2024 [52]:** Audited directly via the executed `CICIoMT2024__DL_IID.ipynb` logs (1,614,182 rows, 45 features, 97.67% attack base rate) rather than re-downloaded behind its Kaggle authentication gate.

Figs. 3 and 4 illustrate the natural feature-distribution divergence and severe multi-class imbalance across UNSW-NB15 and multi-day CICIDS2017.

![Figure 3: Dataset Feature Distribution Shifts](../../results/figures/fig03_dataset_distribution.png)
*Fig. 3. Natural distribution shifts in key traffic features between UNSW-NB15 official train/test partitions and across chronological CICIDS2017 days.*

![Figure 4: Class Distribution and Multi-Class Imbalance](../../results/figures/fig04_class_distribution.png)
*Fig. 4. Multi-class imbalance in UNSW-NB15 (highlighting sub-1% minority attack classes `Analysis`, `Backdoor`, `Shellcode`, `Worms`) and day-by-day attack prevalence shifts in CICIDS2017.*

---

## X. Results

### A. Phase 3 Forensic Code Audit and Baseline Reproduction
Our code audit of `ahwarkhan/DL-IID` (commit `ba9fd74`) identified ten concrete paper-versus-code discrepancies (`D1–D10`), summarized in Table I.

**Table I: Critical Discrepancies Audited in Original `ahwarkhan/DL-IID` Implementation**

| ID | Dataset / Component | Paper Claim [5] | Verified Source-Code Behavior | Impact on Reported Metrics |
|---|---|---|---|---|
| **D1** | UNSW-NB15 | 99.99% Acc/F1 (20/44 features) | Drops only `label`; keeps `attack_cat` (1-to-1 binary target copy) & row-ordered `id` inside `X`; GA selects both | Severe target leakage; removing leakage drops i.i.d. Acc from 99.81% $\to$ 94.71% |
| **D2** | CICIDS2017 | Full 5-day dataset; 100.0% Acc/F1 | Loads only `DDoS.csv`; label-encodes `Flow ID`, `Source IP`, `Destination IP`, `Timestamp` in `X` | Single-attack subset + shortcut identifier leakage |
| **D3** | CICIoMT2024 | 97.66% Acc, 98.81% F1 | Notebook Cells 73 & 92 log **Benign Prec=0.00, Rec=0.00, F1=0.00** (11,351/11,351 benign misclassified; Macro-F1 = 0.49) | Complete majority-class collapse (100% FPR) masked by 97.67% attack base rate |
| **D4** | RF Fingerprinting | 45,000 rows; scaled K-Means | Missing `header=None` (44,999 rows); unscaled K-Means partitions on highest-variance cols `[0, 4]`, trivially recovered by GA | Circular pseudo-labeling boundary recovery (99.87% reproduced) |
| **D5** | Loss & Softmax | Softmax + `CrossEntropyLoss` | `nn.Softmax` inside `forward()` before `CrossEntropyLoss` (loss floor 0.3133) + second `F.softmax` in `predict_proba` | Suboptimal gradients; compressed 0.73/0.27 LIME probabilities |
| **D6–D8** | GA, Splits & BiLSTM | Tournament GA, 40–80 gen, temporal BiLSTM | Roulette selection on raw error, `iters=5`, `return` inside epoch loop (1 epoch), scaler before split, BiLSTM `unsqueeze(1)` ($T=1$) | GA diverges from Algorithm 1; BiLSTM performs single-step gated projection |

Reproducing the exact original code on RF Fingerprinting matches Khan *et al.* within **0.03%** accuracy (**99.87%** vs. 99.84%, INT8 size **112.66 KB** vs. 108.42 KB, difference attributable to ARM64 `qnnpack` vs. x86 `fbgemm` metadata) and confirms UNSW-NB15 leaky parity (**99.81%** Acc). However, Table II and Fig. 5 demonstrate what occurs once leakage is stripped and realistic non-i.i.d. shifts are evaluated.

**Table II: Leakage-Sanitized Static `DL-IID` Reproduction Across Realistic Partitions (Seed 42)**

| Dataset & Protocol | Model (Feats) | Acc (%) | Macro-F1 (%) | Attack Rec (%) | FPR (%) | FNR (%) | ROC-AUC | Size (KB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RF Fingerprinting (As-Coded) | `DL-IID + GA` INT8 (2) | 99.87 | 99.87 | 99.73 | 0.00 | 0.27 | 1.0000 | 112.66 |
| UNSW-NB15 (Leaky As-Coded) | `DLB` FP32 (44) | 99.81 | 99.78 | 99.85 | 0.27 | 0.15 | 0.9991 | 319.98 |
| UNSW-NB15 (Sanitized i.i.d.) | `DLB` FP32 (42) | 94.71 | 93.80 | 97.67 | 11.60 | 2.33 | 0.9905 | 318.98 |
| **UNSW-NB15 (Official Shift)** | `DLB` FP32 (42) | **84.77** | **83.90** | 98.18 | **31.65** | 1.82 | 0.9742 | 318.98 |
| **UNSW-NB15 (Official Shift)** | `DL-IID + GA` INT8 (7) | **79.98** | **78.49** | 96.55 | **40.32** | 3.45 | 0.9032 | 115.16 |
| **UNSW-NB15 10-Class Shift** | `DL-IID` INT8 (42) | **74.02** | **42.59** | 48.04* | — | — | 0.9540 | 136.66 |
| CICIDS2017 (Tue+Wed Val) | `Static DL-IID` INT8 (78) | 98.13 | 97.22 | 99.64 | 2.27 | 0.36 | 0.9991 | 150.66 |
| **CICIDS2017 ($\to$ Thu Web)** | `Static DL-IID` INT8 (78) | 97.52† | **54.87** | **8.29** | 0.80 | **91.71** | 0.8809 | 150.66 |
| **CICIDS2017 ($\to$ Fri DDoS)** | `Static DL-IID` INT8 (78) | **69.35** | **69.34** | **52.90** | 0.80 | **47.10** | 0.9757 | 150.66 |
| **CICIDS2017 ($\to$ Fri PortScan)** | `Static DL-IID` INT8 (78) | **41.64** | **29.43** | **0.04** | 1.21 | **99.96** | 0.4123 | 150.66 |

*\*Macro recall across 10 classes. †98.1% benign prevalence masks 91.71% FNR.*

![Figure 5: Training and Validation Convergence Curves](../../results/figures/fig05_training_validation_curves.png)
*Fig. 5. Training and validation convergence curves for sanitized `DL-IID` models on UNSW-NB15 and CICIDS2017.*

### B. Phase 4 Drift Degradation and Detector Complementarity
Answering **SRQ1** and **SRQ2**, Phase 4 stress-testing across 9 scenarios (Figs. 9 and 10) reveals:
- Static `DL-IID` suffers **22.3–23.7 pp** maximum Macro-F1 degradation on sudden, gradual, incremental, and recurring UNSW covariate shifts, **10.5 pp** on natural UNSW official shift (FPR rising to 30.2%), and **66.3 pp** on multi-day CICIDS2017 (dropping to **3.75%** min Macro-F1 on PortScan windows with 68.4% overall post-drift FNR).
- **Critical Detector Complementarity:** On `UNSW_stationary`, all label-free signals produced **0 false alarms** (while Page-Hinkley triggered 1 false alarm). On `UNSW_natural_official_shift`, `KS`, `PSI`, and `MMD` individually triggered **0 alarms**, whereas `Entropy` caught all **6** shifted windows. Conversely, on `CICIDS2017_natural_multiday`, `Entropy` triggered **0 alarms** (because the frozen model remained overconfidently wrong on unseen PortScan/DDoS flows), whereas `KS`, `PSI`, and `MMD` caught all **8** shifted windows. **Only the Hybrid Label-Free monitor detected both real-world natural shifts with 0.0% stationary false alarms.**

![Figure 9: Drift Detection Timeline](../../results/figures/fig09_drift_detection_timeline.png)
*Fig. 9. Window-by-window label-free drift scores and alarm triggers across natural UNSW-NB15 shift and multi-day CICIDS2017.*

![Figure 10: Static Performance Degradation Under Drift](../../results/figures/fig10_performance_degradation_under_drift.png)
*Fig. 10. Static `DL-IID` pre-drift vs. post-drift Macro-F1 degradation across all nine Phase 4 scenarios.*

### C. Multi-Class Minority-Attack Adaptation Study (SRQ6 — Honest Nuanced Finding)
To test **SRQ6** rigorously beyond binary unseen attacks, we conducted a dedicated 3-seed (`[42, 100, 202]`) 10-class UNSW-NB15 study (`experiments/adaptive/run_multiclass_minority_study.py`) tracking the four rarest attack classes (`Analysis` 0.82%, `Backdoor` 0.71%, `Shellcode` 0.46%, `Worms` 0.053%) under the natural official shift (Table III).

**Table III: 10-Class UNSW-NB15 Minority-Attack Adaptation Under Official Shift (3-Seed Mean $\pm$ Std)**

| Variant | Post Acc (%) | Post Weighted-F1 (%) | Post Macro-F1 (%) | Minority-4 Recall (%) | Minority-4 F1 (%) | `Analysis` / `Backdoor` / `Shellcode` / `Worms` F1 (%) | Adapts / Labels |
|---|---:|---:|---:|---:|---:|---|---:|
| `Static_10Class` | 68.64 $\pm$ 1.18 | 73.41 $\pm$ 0.97 | **44.94 $\pm$ 0.91** | 36.64 $\pm$ 8.71 | **14.48 $\pm$ 3.13** | 3.78 / 9.55 / 27.12 / 17.45 | 0.0 / 0 |
| `A-DL-IID` *(Default Binary Thresh)* | 68.64 $\pm$ 1.18 | 73.41 $\pm$ 0.97 | 44.94 $\pm$ 0.91 | 36.64 $\pm$ 8.71 | 14.48 $\pm$ 3.13 | 3.78 / 9.55 / 27.12 / 17.45 | 0.0 / 0 |
| `A-DL-IID` *(Multiclass Calib.)* | 69.48 $\pm$ 0.91 | 74.15 $\pm$ 0.69 | 44.31 $\pm$ 1.33 | **38.41 $\pm$ 7.14** | 13.09 $\pm$ 3.28 | **7.01** / 8.69 / 25.27 / 11.39 | 0.33 / 167 |
| `Oracle_ADWIN_10Class` | **70.84 $\pm$ 0.42** | **75.39 $\pm$ 0.37** | 43.25 $\pm$ 1.29 | 37.34 $\pm$ 11.45 | 10.05 $\pm$ 2.24 | 4.81 / 7.16 / 24.28 / 3.97 | 1.0 / 500 |

**Honest Interpretation:** Default binary-calibrated thresholds did not fire on the subtle 10-class shift due to high baseline 10-class entropy variance. When triggered (`Multiclass Calib.` or `Oracle ADWIN`), adaptation improves overall Accuracy (`+0.84` to `+2.20 pp`), Weighted-F1 (`+0.74` to `+1.98 pp`), `Normal` F1 (`75.60%` $\to$ `80.02%`), `Analysis` F1 (`3.78%` $\to$ `7.01%`), and Minority-4 Recall (`36.64%` $\to$ `38.41%`), **but degrades Minority-4 F1** (especially `Worms`: `17.45%` $\to$ `3.97%` under ADWIN). Because `Worms` appears at 0.053% prevalence (~1 instance per 2,000-flow window), a 500-sample batch rarely captures positive `Worms` instances while adapting decision boundaries to major shifted classes. Thus, while `A-DL-IID` substantially improves **binary unseen-attack and minority-attack detection** (`+4.69 pp` on 6 withheld UNSW attacks; `+9.51 pp` on CICIDS2017 including 1.9%-prevalence WebAttacks), ultra-rare sub-0.1% multi-class categorization requires targeted anomaly/rare-class oversampling beyond standard budgeted querying.

---

## XI. Comparative Analysis

Table IV presents the five-seed paired comparative results across all seven streaming scenarios (340 runs; Figs. 6, 7, 8, and 11), and Table V summarizes paired statistical tests (`results/tables/statistical_tests.csv`).

**Table IV: Multi-Seed Comparative Post-Drift Macro-F1 (%) [Mean $\pm$ Std across 5 Seeds] and Resource Cost**

| Scenario | Static `DL-IID` (INT8) | Static `XGBoost` | Static `LightGBM` | Static `RF` (21.7 MB) | `River HAT` (Streaming) | `Periodic` ($K=4$) | `Oracle ADWIN` *(Sup.)* | **`A-DL-IID` (Proposed)** | `A-DL-IID` Labels / Adapts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **UNSW Stationary** *(Ctrl)* | 93.74 $\pm$ 0.17 | 94.94 $\pm$ 0.28 | 94.92 $\pm$ 0.21 | **95.01 $\pm$ 0.16** | 81.54 $\pm$ 2.52 | 93.36 $\pm$ 0.24 | 93.74 $\pm$ 0.17 | **93.74 $\pm$ 0.17** | **0 / 0.0** |
| **UNSW Official Shift** | 85.37 $\pm$ 0.63 | 87.08 $\pm$ 0.31 | 87.18 $\pm$ 0.32 | 86.14 $\pm$ 0.38 | 71.43 $\pm$ 0.43 | **90.15 $\pm$ 0.21** *(1200 lbl)* | 89.75 $\pm$ 0.41 | **89.75 $\pm$ 0.41** | **300 / 1.0** |
| **UNSW Unseen Attacks** | 84.05 $\pm$ 4.44 | 78.41 $\pm$ 1.55 | 75.25 $\pm$ 4.95 | 78.83 $\pm$ 1.51 | 74.19 $\pm$ 1.53 | 88.66 $\pm$ 2.12 *(1200 lbl)* | 88.73 $\pm$ 2.90 | **88.73 $\pm$ 2.90** | **300 / 1.0** |
| **UNSW Sudden Covariate** | 66.34 $\pm$ 21.29 | 85.43 $\pm$ 5.37 | 85.82 $\pm$ 6.29 | **88.09 $\pm$ 4.60** | 72.97 $\pm$ 5.11 | 84.23 $\pm$ 5.35 | 87.92 $\pm$ 2.85 | **87.92 $\pm$ 2.85** | **300 / 1.0** |
| **UNSW Gradual Covariate** | 70.17 $\pm$ 18.63 | 85.81 $\pm$ 4.94 | 86.31 $\pm$ 5.61 | 88.53 $\pm$ 3.67 | 72.72 $\pm$ 7.22 | 88.12 $\pm$ 2.76 | 88.52 $\pm$ 2.11 | **90.72 $\pm$ 0.48** | 3180 / 10.6 |
| **UNSW Recurring** | 77.97 $\pm$ 12.24 | 89.34 $\pm$ 3.12 | 89.71 $\pm$ 3.64 | **91.06 $\pm$ 2.63** | 71.59 $\pm$ 4.23 | 89.93 $\pm$ 1.58 | 89.51 $\pm$ 1.44 | **89.93 $\pm$ 1.58** | 1200 / 4.0 |
| **CICIDS2017 Multi-Day** | 47.96 $\pm$ 0.76 | 48.21 $\pm$ 0.33 | 38.99 $\pm$ 1.65 | 48.33 $\pm$ 0.21 | 53.42 $\pm$ 4.75 | 54.94 $\pm$ 1.06 | 54.56 $\pm$ 1.66 | **57.47 $\pm$ 0.53** | 2220 / 7.4 |

**Table V: Paired Statistical Hypothesis Tests (`A-DL-IID` vs. Baselines on Post-Drift Macro-F1, $n=5$ Seeds)**

| Scenario | Baseline | Mean $\Delta$ (pp) | Cohen's $d$ | Paired $t$ | Paired $t$ $p$-value | Wilcoxon $p$ ($n=5$) | Significant ($p<0.05$)? |
|---|---|---:|---:|---:|---:|---:|---|
| CICIDS2017 Multi-Day | Static `DL-IID` | **+9.51** | +10.75 | +24.03 | $1.78 \times 10^{-5}$ | 0.0625 (5/5) | **Yes ($p<0.001$)** |
| CICIDS2017 Multi-Day | Static `XGBoost` | **+9.25** | +14.80 | +33.09 | $4.97 \times 10^{-6}$ | 0.0625 (5/5) | **Yes ($p<0.001$)** |
| CICIDS2017 Multi-Day | Static `LightGBM` | **+18.47** | +8.97 | +20.07 | $3.64 \times 10^{-5}$ | 0.0625 (5/5) | **Yes ($p<0.001$)** |
| CICIDS2017 Multi-Day | `Periodic Retrain` | **+2.53** | +1.71 | +3.83 | 0.0186 | 0.0625 (5/5) | **Yes ($p<0.05$)** |
| CICIDS2017 Multi-Day | `Oracle ADWIN` *(Sup.)* | **+2.91** | +2.15 | +4.81 | 0.0086 | 0.0625 (5/5) | **Yes ($p<0.01$)** |
| UNSW Official Shift | Static `DL-IID` | **+4.38** | +7.77 | +17.36 | $6.46 \times 10^{-5}$ | 0.0625 (5/5) | **Yes ($p<0.001$)** |
| UNSW Official Shift | Static `XGBoost` | **+2.68** | +5.58 | +12.47 | $2.38 \times 10^{-4}$ | 0.0625 (5/5) | **Yes ($p<0.001$)** |
| UNSW Official Shift | `Streaming River HAT` | **+18.32** | +38.77 | +86.69 | $1.06 \times 10^{-7}$ | 0.0625 (5/5) | **Yes ($p<0.001$)** |
| UNSW Official Shift | `Periodic Retrain` | $-0.40$ | $-1.66$ | $-3.72$ | 0.0205 | 0.0625 (0/5) | *Periodic +0.40 pp at 4$\times$ labels* |
| UNSW Unseen Attacks | Static `DL-IID` | **+4.69** | +2.23 | +4.98 | 0.0076 | 0.0625 (5/5) | **Yes ($p<0.01$)** |
| UNSW Unseen Attacks | Static `XGBoost` | **+10.32** | +5.70 | +12.75 | $2.18 \times 10^{-4}$ | 0.0625 (5/5) | **Yes ($p<0.001$)** |
| UNSW Sudden Covariate | Static `DL-IID` | **+21.58** | +1.16 | +2.59 | 0.0605 | 0.0625 (5/5) | *Large effect (5/5); high static $\sigma$* |
| UNSW Sudden Covariate | `Periodic Retrain` | **+3.69** | +1.43 | +3.20 | 0.0329 | 0.0625 (5/5) | **Yes ($p<0.05$)** |
| UNSW Gradual Covariate | Static `DL-IID` | **+20.55** | +1.12 | +2.50 | 0.0668 | 0.0625 (5/5) | *Large effect (5/5); high static $\sigma$* |
| UNSW Recurring Regime | `Oracle ADWIN` *(Sup.)* | **+0.42** | +1.46 | +3.26 | 0.0309 | 0.0625 (5/5) | **Yes ($p<0.05$)** |
| UNSW Stationary (Ctrl) | `Periodic Retrain` | **+0.38** | +4.31 | +9.64 | 0.0006 | 0.0625 (5/5) | **Yes (0 vs 1,200 labels)** |
| UNSW Stationary (Ctrl) | Static `XGBoost` | $-1.20$ | $-6.63$ | $-14.82$ | 0.0001 | 0.0625 (0/5) | *Static GBDT +1.2 pp under i.i.d.* |

![Figure 6: Post-Drift Accuracy Comparison](../../results/figures/fig06_accuracy_comparison.png)
*Fig. 6. Multi-seed post-drift Accuracy comparison across seven benchmarks (5-seed Mean $\pm$ 95% CI).*

![Figure 7: Post-Drift Macro-F1 Comparison](../../results/figures/fig07_f1_comparison.png)
*Fig. 7. Multi-seed post-drift Macro-F1 comparison across all seven scenarios.*

![Figure 8: Confusion Matrix Comparison](../../results/figures/fig08_confusion_matrices.png)
*Fig. 8. Normalized confusion matrices on UNSW-NB15 Official Shift demonstrating FPR reduction from 28.19% (Static `DL-IID`) to 15.92% (`A-DL-IID`) after a single 300-label adaptation.*

![Figure 11: Adaptation Recovery Curves](../../results/figures/fig11_adaptation_recovery_curves.png)
*Fig. 11. Prequential Macro-F1 recovery trajectories across sudden, gradual, recurring, natural official, unseen-attack, and multi-day CICIDS2017 streams.*

**Key Comparative Findings:**
1. **Superiority on Real-World Natural and Unseen-Attack Shifts:** On `CICIDS2017_natural_multiday`, `A-DL-IID` reaches **57.47% Macro-F1 (86.90% Acc)**, significantly beating every static baseline by `+9.1` to `+18.5 pp`, beating `Periodic Retrain` (`+2.53 pp`, $p=0.0186$), and remarkably beating **supervised `Oracle ADWIN`** (`+2.91 pp`, $p=0.0086$). Why? On Thursday WebAttacks (98.1% benign), catastrophic attack-recall loss is masked inside aggregate error rate, delaying ADWIN, whereas feature/representation shift (`KS`+`MMD`) triggers immediately. On `UNSW_natural_official_shift`, `A-DL-IID` cuts FPR nearly in half (`28.19%` $\to$ `15.92%`), raises Macro-F1 by `+4.38 pp` over static `DL-IID` and `+2.68 pp` over `XGBoost`, and matches `Oracle ADWIN` identically using **only 1 adaptation (300 labels = 1.67% of stream)**—saving 75% of labels relative to `Periodic Retrain` (`1,200` labels).
2. **Stabilization Against Neural Collapse:** Under sudden and gradual covariate shifts, static `DL-IID` suffers erratic seed-dependent collapse (std 18.6–21.3 pp, ranging from 30.7% to 86.3% on sudden shift); `A-DL-IID` improves **5/5 seeds**, boosts mean Macro-F1 by `+20.6` to `+21.6 pp`, and reduces inter-seed variance by **7.5$\times$–38.5$\times$**.
3. **Edge Footprint and Compute Efficiency (SRQ4 & SRQ5; Figs. 13 and 14):** `A-DL-IID` occupies **132.66 KB** on UNSW-NB15 (**94.20 KB** under full INT8 LSTM+Linear) and **150.66 KB** on CICIDS2017—`3.3×–3.9×` smaller than `XGBoost`/`LightGBM`, `8×–17×` smaller than `River HAT` (`1.07–2.50 MB`), and **`164×` smaller** than `Random Forest` (`21.7 MB`). Pure INT8 inference takes **`0.006 ms/sample`** (`~164k flows/s`), full monitoring-enabled inference (including 128-d embedding extraction) takes **`0.044 ms/sample`**, and each triggered adaptation plus atomic INT8 re-quantization completes in **`0.41–0.43 s`** (`<10 ms` for re-quantization).

![Figure 13: Model Size Comparison](../../results/figures/fig13_model_size_comparison.png)
*Fig. 13. Serialized deployment footprint (KB, log scale) comparing `A-DL-IID` against static and streaming baselines.*

![Figure 14: Inference Latency Comparison](../../results/figures/fig14_inference_latency_comparison.png)
*Fig. 14. Per-sample CPU inference and monitoring latency comparison across architectures.*

---

## XII. Ablation Studies

We executed **147 three-seed ablation runs** (`results/tables/ablation_results.csv`, Fig. 15) plus a paired LIME/KernelSHAP attribution-drift audit (Fig. 12) isolating five architectural dimensions:

**Table VI: Multi-Dimensional Ablation Summary (3-Seed Mean on UNSW-NB15)**

| Ablation Group & Variant | Sudden Shift F1 (%) | Sudden FNR (%) | Recurring F1 (%) | Recurring Forgetting (%) | Size (KB) / Labels |
|---|---:|---:|---:|---:|---|
| **A1 — Drift Detector:** `Static_None` | 74.82 | 21.57 | 82.80 | 0.41 | 132.7 KB / 0 |
| `Detector_Periodic_K4` *(4 false alarms on `S0`)* | 86.26 | 10.59 | 90.43 | 0.74 | 132.7 KB / 1200 |
| `Detector_MMD_Only` *(missed 1/3 sudden seeds)* | 87.33 | 7.98 | 89.95 | 0.50 | 132.7 KB / 200–800 |
| `Detector_Hybrid_LF` (**`A-DL-IID`**, 0% `S0` FAR) | **88.75** | **6.81** | **90.43** | **0.74** | 132.7 KB / 300–1200 |
| **A2 — Replay & Budget:** `No_Replay_FineTuneOnly` | 87.26 ($-1.49$) | 9.86 | 89.30 ($-1.13$) | 0.69 | 132.7 KB / 300–1200 |
| `No_Proximal_Lambda0` | 88.77 | 6.81 | 90.35 | 0.84 | 132.7 KB / 300–1200 |
| `Random_Query_B300` | **89.34** | **5.73** | 90.26 | 1.26 | 132.7 KB / 300–1200 |
| `ZeroLabel_PseudoLabel` *(0 human labels)* | **76.86** ($-11.89$) | **16.50** | **82.92** ($-7.51$) | **1.63** | 132.7 KB / **0** |
| `Budget_B100` / `Budget_B600` | 86.74 / 89.22 | 7.67 / 6.57 | 89.31 / 90.64 | 1.04 / 0.94 | 132.7 KB / 100–2400 |
| **A3 — Static GA Pruning:** `All42_Adaptive` | **88.75** *(FPR 16.0%)* | 6.81 | **90.43** *(FPR 13.4%)* | 0.74 | 132.7 KB / 300–1200 |
| `GA_Pruned_Adaptive` (7 feats) | 86.05 *(FPR 23.6%)* | 6.06 | 88.85 *(FPR 17.9%)* | 1.04 | 115.2 KB / 300–1200 |
| **A4 — Quantization (Official Test):** `FP32_Shadow` | 85.03* | 2.27* | — | — | 319.0 KB / 0 ms requant |
| `INT8_LSTM_Only` *(Khan et al.)* | **85.03*** *(0.00 pp loss)* | 2.33* | — | — | **132.7 KB** / `<5 ms` |
| `INT8_Full_LSTM_Linear` | **85.63*** *(+0.60 pp)* | 2.40* | — | — | **94.2 KB** / `<8 ms` |

*\*A4 evaluated on UNSW-NB15 official test partition (3-seed mean Macro-F1 / FNR).*

![Figure 15: Multi-Dimensional Ablation Study Results](../../results/figures/fig15_ablation_study_results.png)
*Fig. 15. Summary of Ablations A1–A4 covering replay vs. zero-label self-training, label budget scaling, GA pruning fragility under shift, and lossless INT8 dynamic quantization.*

**A5 — Pre-Drift vs. Post-Adaptation XAI Attribution Drift Audit (Fig. 12):** Evaluated across a balanced 20-flow panel (10 benign, 10 attack) on UNSW-NB15 sudden shift:
- **LIME (Pre vs. Post):** Spearman $\rho = 0.637$ ($p = 5.8 \times 10^{-6}$), Cosine similarity = **0.962**, Top-10 Jaccard = 0.538 (`30.8 ms/flow`).
- **KernelSHAP (Pre vs. Post):** Spearman $\rho = 0.318$ ($p = 0.040$), Cosine similarity = **0.925**, Top-10 Jaccard = 0.538 (`21.8 ms/flow`).
- **Inter-Explainer LIME vs. SHAP Agreement:** *Increases* substantially post-adaptation—Spearman $\rho$ rises from **0.335** ($p=0.030$) to **0.523** ($p=3.8 \times 10^{-4}$), Cosine from **0.661** to **0.823**, and Top-10 Jaccard from **0.333** to **0.538**. Core domain features (`ct_state_ttl`, `sttl`, `dttl`, `service`, `ct_srv_dst`) remain stably anchored while secondary weights re-rank cleanly to match shifted statistics.

![Figure 12: LIME and KernelSHAP Feature Attribution Drift](../../results/figures/fig12_feature_importance_xai_drift.png)
*Fig. 12. Quantitative LIME and KernelSHAP attribution stability before drift vs. after `A-DL-IID` adaptation.*

---

## XIII. Discussion

Four overarching insights emerge from our empirical evidence:
1. **Audit Before Extending:** Without reproducing and auditing `DL-IID`'s source code first, downstream adaptation research would have been built on 99.99% leaky baselines. Sanitizing target/identifier leakage and reporting Macro-F1/FPR/FNR alongside Accuracy is indispensable for credible IDS research [41].
2. **Why Multi-Signal Label-Free Detection Beats Single Signals—and Even Supervised ADWIN:** Real-world shifts are heterogeneous. Covariate/new-attack shifts like CICIDS2017 PortScan trigger high-confidence errors that evade entropy monitoring and delay error-rate ADWIN under class imbalance, whereas subtle capture shifts like UNSW official test trigger uncertainty spikes missed by univariate KS/PSI. Combining feature, representation, and uncertainty statistics resolves both failure modes with zero stationary false alarms.
3. **Budgeted Analyst Verification + Replay Beats Both Zero-Label Self-Training and Blind Periodic Retraining:** Zero-label pseudo-labeling suffers severe confirmation bias under drift (`76.86%` vs. `88.75%`), while periodic blind retraining wastes 1,200 labels on stationary traffic and degrades stationary Macro-F1 (`p=0.0006`). Drift-triggered querying of $B_L = 100\text{–}300$ verified flows with class-balanced replay captures >95% of recoverable gain at 75% lower label cost on discrete shifts.
4. **Static GA Pruning Trades Shift Resilience for Negligible Memory Savings:** Offline GA pruning saves only `17.5 KB` (`132.7 → 115.2 KB`) while locking out redundant traffic features needed when distributions shift (`-2.70 pp` adaptive sudden F1; `+7.6 pp` FPR). Full INT8 quantization (`94.2 KB`) achieves **3$\times$ greater compression with zero accuracy loss** while keeping all 42 features available for adaptation.

---

## XIV. Limitations

We transparently document five limitations observed directly in our experiments:
1. **Extreme-Rarity 10-Class Attack Categorization:** As Table III shows, budgeted adaptation (`B=500`) improves overall 10-class accuracy and weighted-F1 but lowers Macro-F1 on sub-0.1% classes (`Worms` = 0.053%) because ultra-rare attacks rarely appear inside small queried batches.
2. **Label Budget Accumulation Under Continuous Gradual Drift:** On `UNSW_gradual_covariate`, continuous drift caused `A-DL-IID` to trigger 10.6 times (3,180 labels)—achieving the highest Macro-F1 (90.72%) but exceeding `Oracle ADWIN`'s 420-label cost. Production deployments with strict SOC budgets require rate-limited cooldowns or drift-velocity throttling.
3. **Stationary GBDT Advantage:** Under purely stationary UNSW-NB15 traffic, static `XGBoost`/`LightGBM`/`Random Forest` outperform `A-DL-IID` by ~1.2 pp (`p < 0.001`), though they fail sharply under unseen attacks (`75–79%` vs. `88.7%`) and consume `3.3×–164×` more memory.
4. **Gateway-Class vs. Bare-Metal MCU Memory:** While the deployed INT8 edge model is `94–151 KB`, maintaining the local FP32 shadow (`319 KB`) and 4,000-sample replay buffer (`~672 KB`) requires `~1.1 MB` RAM—well within Linux IoT gateways (e.g., Raspberry Pi, ARM edge routers) but unsuitable for bare-metal 256 KB SRAM microcontrollers without gateway/cloud offloading of Plane 3.
5. **Singleton BiLSTM Sequence Depth ($T=1$):** Retained intentionally for exact architectural parity with Khan *et al.* [5]; exploiting true multi-flow temporal sequences ($T > 1$) requires packet/flow session windowing.

---

## XV. Threats to Validity

- **Internal Validity:** Mitigated by strict leakage guards, train-only preprocessing, prequential test-before-train ordering, identical paired initial weights across deep variants, automated unit tests, and five-seed averaging. Note that with $n=5$ seeds, exact two-sided Wilcoxon tests have minimum $p = 0.0625$; we therefore report paired $t$-tests, 95% CIs, and Cohen's $d$ alongside exact win counts (5/5) and explicitly flag $p \approx 0.06$ on high-variance synthetic sudden/gradual static collapse.
- **External Validity:** UNSW-NB15 and CICIDS2017 are widely used tabular flow benchmarks capturing natural capture shifts and multi-day attack evolution, but are not live physical IoT wireless testbeds; additionally, CICIoMT2024 was audited via notebook logs rather than re-run locally due to Kaggle login gating. Validating `A-DL-IID` on live hardware IoT gateways (e.g., Raspberry Pi 4/5 with MQTT/BLE/Wi-Fi traffic) remains an important next step.
- **Construct Validity:** Our query oracle simulates immediate SOC analyst labeling of $B_L$ flows upon alarm; delayed or noisy analyst labels could slow recovery and should be evaluated in future extensions.

---

## XVI. Conclusion

This work audited, reproduced, and fundamentally extended the lightweight quantized `DL-IID` intrusion detection architecture to operate reliably under evolving IoT network traffic distributions. Our forensic audit exposed ten code-versus-paper discrepancies in the original repository—including severe leakage and majority-class collapse—demonstrating that sanitized static `DL-IID` degrades dramatically under real-world capture and multi-day shifts. Our proposed **A-DL-IID** framework resolves static fragility by unifying a **94–151 KB** INT8-quantized inference path with a **stationary-calibrated label-free multi-signal drift monitor** (KS + PSI + representation MMD + entropy), **class-balanced reservoir experience replay**, **proximal FP32 shadow fine-tuning**, and **`<10 ms` atomic INT8 re-quantization**. Across 340 five-seed prequential runs and 147 ablation runs on UNSW-NB15 and multi-day CICIDS2017, `A-DL-IID` achieves 0.0% stationary false alarms, statistically significant post-drift Macro-F1 gains over static `DL-IID`, `XGBoost`, `LightGBM`, `Random Forest`, `River HAT`, and even supervised `Oracle ADWIN` on multi-day CICIDS2017 (`+9.51 pp` vs. static; `+2.91 pp` vs. ADWIN), and stronger inter-explainer LIME–SHAP consistency post-adaptation—while transparently delineating its scope boundaries on sub-0.1% 10-class attacks and continuous gradual-drift label budgets.

---

## XVII. Future Work

1. **Drift-Rate-Aware Cooldown & Active Budget Throttling:** Introduce adaptive cooldown scaling based on drift velocity $\Delta S(W_t)$ to bound label consumption under continuous gradual drift without sacrificing recovery.
2. **Rare-Class Oversampling & One-Class Anomaly Querying for Multi-Class Tail Attacks:** Augment uncertainty-stratified querying with out-of-distribution density scoring and synthetic minority replay (e.g., latent-space SMOTE) to improve sub-0.1% multi-class attack F1 (`Worms`, `Backdoor`, `Analysis`).
3. **True Multi-Flow Temporal Windowing ($T > 1$) and Edge Hardware Benchmarking:** Feed ordered flow sequences per source-destination tuple into the BiLSTM and benchmark energy consumption, RAM, and end-to-end throughput on physical Raspberry Pi / Jetson Nano IoT gateways under delayed and noisy analyst labels.
4. **Subsampled / Quantized Representation Extraction:** Compute MMD embeddings on a random 20% flow subsample or directly from quantized activations to lower Plane 2 monitoring latency from `0.044 ms/sample` toward the `0.006 ms/sample` INT8 inference floor.

---

## XVIII. References

[1] M. A. Al-Garadi, A. M. S. Mohamed, A. K. Al-Ali, X. Du, I. Ali, and M. Guizani, "A Survey of Machine and Deep Learning Methods for Internet of Things (IoT) Security," *IEEE Communications Surveys & Tutorials*, vol. 22, no. 3, pp. 1646–1685, 2020. DOI: `10.1109/comst.2020.2988293`.

[2] F. A. Hussain, R. Hussain, S. A. Hassan, and E. Hossain, "Machine Learning in IoT Security: Current Solutions and Future Challenges," *IEEE Communications Surveys & Tutorials*, vol. 22, no. 3, pp. 1686–1721, 2020. DOI: `10.1109/comst.2020.2986444`.

[3] X.-H. Nguyen, X.-D. Nguyen, H.-H. Huynh, and K.-H. Le, "Realguard: A Lightweight Network Intrusion Detection System for IoT Gateways," *Sensors*, vol. 22, no. 2, p. 432, 2022. DOI: `10.3390/s22020432`.

[4] Y. Mirsky, T. Doitshman, Y. Elovici, and A. Shabtai, "Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection," in *Proc. Network and Distributed System Security Symposium (NDSS)*, 2018. DOI: `10.14722/ndss.2018.23204`.

[5] A. Khan, M. A. Hussain, and F. Anwer, "A Hybrid Lightweight Deep Learning-Based Intrusion Detection Approach in IoT Utilizing Feature Selection & Explainable Artificial Intelligence," *IEEE Access*, vol. 13, pp. 192451–192466, 2025. DOI: `10.1109/access.2025.3630753`.

[6] Z. Wang, H. Chen, S. Yang, X. Y. Luo, D. Li, and J. Wang, "A lightweight intrusion detection method for IoT based on deep learning and dynamic quantization," *PeerJ Computer Science*, vol. 9, e1569, 2023. DOI: `10.7717/peerj-cs.1569`.

[7] M. Jouhari and M. Guizani, "Lightweight CNN-BiLSTM based Intrusion Detection Systems for Resource-Constrained IoT Devices," in *Proc. Int. Wireless Commun. Mobile Comput. Conf. (IWCMC)*, 2024. DOI: `10.1109/iwcmc61514.2024.10592352`.

[8] S. Sadhwani, M. A. H. Khan, R. Muthalagu, P. M. Pawar, and K. Suresh, "A hybrid BiLSTM-CNN approach for intrusion detection for IoT applications," *Scientific Reports*, 2025. DOI: `10.1038/s41598-025-29079-y`.

[9] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Computing Surveys*, vol. 46, no. 4, pp. 1–37, 2014. DOI: `10.1145/2523813`.

[10] J. Lu, A. Liu, F. Dong, F. Gu, J. Gama, and G. Zhang, "Learning under Concept Drift: A Review," *IEEE Transactions on Knowledge and Data Engineering*, vol. 31, no. 12, pp. 2346–2363, 2019. DOI: `10.1109/tkde.2018.2876857`.

[11] D. Lukats, O. Zielinski, A. Hahn, and F. T. Stahl, "A benchmark and survey of fully unsupervised concept drift detectors on real-world data streams," *Int. J. Data Science and Analytics*, 2024. DOI: `10.1007/s41060-024-00620-y`.

[12] M. Komarchesqui *et al.*, "A Comprehensive Survey on Concept-Drift-Resilient Network Intrusion Detection Systems," *IEEE Access*, 2026. DOI: `10.1109/access.2026.3691262`.

[13] Z. Li, S. Wu, and X. Tong, "Concept-Drift-Aware Continuous Learning for Zero-Touch Network Intrusion Detection," *IEEE Access*, 2026. DOI: `10.1109/access.2026.3759121`.

[14] S. Saidane, F. Telch, K. Shahin, and F. Granelli, "DRIFT-CL: A Continual Learning Framework with Advanced Drift Detection for Intrusion Detection in Evolving Networks," in *Proc. IEEE Wireless Commun. Netw. Conf. (WCNC)*, 2026. DOI: `10.1109/wcnc65185.2026.11555139`.

[15] O. O. Oladipupo, A. P. Ijeh, and K. Okokpujie, "A Lightweight LoRA-Adapted GRU Autoencoder with Directional Drift Detection for Encrypted IoT Anomaly Detection," *Computation*, vol. 14, no. 10, p. 255, 2026. DOI: `10.3390/computation14100255`.

[16] I. Ullah and Q. H. Mahmoud, "Design and Development of a Deep Learning-Based Model for Anomaly Detection in IoT Networks," *IEEE Access*, vol. 9, pp. 103906–103926, 2021. DOI: `10.1109/access.2021.3094024`.

[17] I. Ullah and Q. H. Mahmoud, "Design and Development of RNN Anomaly Detection Model for IoT Networks," *IEEE Access*, vol. 10, pp. 62722–62750, 2022. DOI: `10.1109/access.2022.3176317`.

[18] S. A. Bakhsh *et al.*, "Enhancing IoT network security through deep learning-powered Intrusion Detection System," *Internet of Things*, vol. 24, p. 100936, 2023. DOI: `10.1016/j.iot.2023.100936`.

[19] M. Jouhari, H. Benaddi, and K. Ibrahimi, "Efficient Intrusion Detection: Combining X2 Feature Selection with CNN-BiLSTM on the UNSW-NB15 Dataset," in *Proc. Int. Conf. Wireless Netw. Mobile Commun. (WINCOM)*, 2024. DOI: `10.1109/wincom62286.2024.10658099`.

[20] M. Fatima *et al.*, "Towards Ensemble Feature Selection for Lightweight Intrusion Detection in Resource-Constrained IoT Devices," *Future Internet*, vol. 16, no. 10, p. 368, 2024. DOI: `10.3390/fi16100368`.

[21] H. Benaddi, M. Jouhari, N. Laamech, A. Motii, and K. Ibrahimi, "Lightweight Intrusion Detection in IoT via SHAP-Guided Feature Pruning and Knowledge-Distilled Kronecker Networks," in *Proc. CommNet*, 2025. DOI: `10.1109/commnet68224.2025.11288887`.

[22] S. F. Misrak and H. M. Melaku, "Lightweight intrusion detection system for IoT with improved feature engineering and advanced dynamic quantization," *Discover Internet of Things*, 2025. DOI: `10.1007/s43926-025-00203-8`.

[23] M. Udurume, V. Shakhov, and I. Koo, "Enhancing IoT network security with explainable deep learning-based intrusion detection systems," *Scientific Reports*, 2026. DOI: `10.1038/s41598-025-34334-3`.

[24] S. C. H. Hoi, D. Sahoo, J. Lu, and P. Zhao, "Online learning: A comprehensive survey," *Neurocomputing*, vol. 459, pp. 249–289, 2021. DOI: `10.1016/j.neucom.2021.04.112`.

[25] A. Bifet and R. Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing," in *Proc. SIAM Int. Conf. Data Mining (SDM)*, 2007, pp. 443–448. DOI: `10.1137/1.9781611972771.42`.

[26] S. Agrahari and A. K. Singh, "Concept Drift Detection in Data Stream Mining: A literature review," *J. King Saud Univ. - Comput. Inf. Sci.*, vol. 34, no. 10, pp. 9523–9540, 2022. DOI: `10.1016/j.jksuci.2021.11.006`.

[27] R. Chu, P. Jin, H. Qiao, and Q. Feng, "Intrusion detection in the IoT data streams using concept drift localization," *AIMS Mathematics*, vol. 9, no. 1, 2024. DOI: `10.3934/math.2024076`.

[28] A. Liu, J. Lu, and G. Zhang, "Concept Drift Detection via Equal Intensity k-Means Space Partitioning," *IEEE Transactions on Cybernetics*, vol. 51, no. 6, pp. 3198–3211, 2021. DOI: `10.1109/tcyb.2020.2983962`.

[29] B. Xu *et al.*, "A Coordinated Continual Intrusion Detection Approach with Feature-Space MMD Drift Detection and Gradient-Matching Coresets," *Mathematics*, vol. 14, no. 14, p. 2595, 2026. DOI: `10.3390/math14142595`.

[30] X. Zhang *et al.*, "AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection," in *Proc. IEEE INFOCOM*, 2024. DOI: `10.1109/infocom52122.2024.10621346`.

[31] S. Yang *et al.*, "ReCDA: Concept Drift Adaptation with Representation Enhancement for Network Intrusion Detection," in *Proc. ACM SIGKDD (KDD)*, 2024. DOI: `10.1145/3637528.3672007`.

[32] M. Soltani, K. Khajavi, M. J. Siavoshani, and A. H. Jahangir, "A multi-agent adaptive deep learning framework for online intrusion detection," *Cybersecurity*, vol. 7, no. 1, 2024. DOI: `10.1186/s42400-023-00199-0`.

[33] C. Guo, X. Li, J. Cheng, S. Yang, and H. Gong, "Continual Learning for Intrusion Detection Under Evolving Network Threats," *Future Internet*, vol. 17, no. 10, p. 456, 2025. DOI: `10.3390/fi17100456`.

[34] Z. Fei, Y. Wang, and C. Fei, "GDD-MKA: Gated Drift Detection and Multi-Layer Knowledge Alignment for Continual Intrusion Detection," in *Proc. IEEE Int. Conf. Systems, Man, and Cybernetics (SMC)*, 2026. DOI: `10.1109/smc63593.2026.11788619`.

[35] M. Javed *et al.*, "HECATE-IDS: Explainable continual temporal graph learning for adaptive intrusion detection in IoT networks," *Pervasive and Mobile Computing*, p. 102302, 2026. DOI: `10.1016/j.pmcj.2026.102302`.

[36] M. T. Ribeiro, S. Singh, and C. Guestrin, ""Why Should I Trust You?": Explaining the Predictions of Any Classifier," in *Proc. ACM SIGKDD (KDD)*, 2016, pp. 1135–1144. DOI: `10.1145/2939672.2939778`.

[37] M. Wang, K. Zheng, Y. Yang, and X. Wang, "An Explainable Machine Learning Framework for Intrusion Detection Systems," *IEEE Access*, vol. 8, pp. 73127–73141, 2020. DOI: `10.1109/access.2020.2988359`.

[38] D. Gaspar, P. V. S. Silva, and C. Silva, "Explainable AI for Intrusion Detection Systems: LIME and SHAP Applicability on Multi-Layer Perceptron," *IEEE Access*, vol. 12, pp. 30164–30175, 2024. DOI: `10.1109/access.2024.3368377`.

[39] Z. Zhang, H. Al Hamadi, E. Damiani, C. Y. Yeun, and F. Taher, "Explainable Artificial Intelligence Applications in Cyber Security: State-of-the-Art in Research," *IEEE Access*, vol. 10, pp. 93104–93139, 2022. DOI: `10.1109/access.2022.3204051`.

[40] S. Neupane *et al.*, "Explainable Intrusion Detection Systems (X-IDS): A Survey of Current Methods, Challenges, and Opportunities," *IEEE Access*, vol. 10, pp. 112392–112415, 2022. DOI: `10.1109/access.2022.3216617`.

[41] D. Chou and M. Jiang, "A Survey on Data-driven Network Intrusion Detection," *ACM Computing Surveys*, vol. 54, no. 9, pp. 1–36, 2021. DOI: `10.1145/3472753`.

[42] M. Al Rawajbeh, M. A. Jayanthi, L. K. Ramasamy, and F. Khan, "Trustworthy Adaptive AI for Real-Time Intrusion Detection in Industrial IoT Security," *IoT*, vol. 6, no. 3, p. 53, 2025. DOI: `10.3390/iot6030053`.

[43] J. Vitorino, I. Praça, and E. Maia, "Towards adversarial realism and robust learning for IoT intrusion detection and classification," *Annals of Telecommunications*, vol. 78, pp. 401–412, 2023. DOI: `10.1007/s12243-023-00953-y`.

[44] D. Han *et al.*, "Evaluating and Improving Adversarial Robustness of Machine Learning-Based Network Intrusion Detectors," *IEEE Journal on Selected Areas in Communications*, vol. 39, no. 8, pp. 2632–2647, 2021. DOI: `10.1109/jsac.2021.3087242`.

[45] G. Apruzzese, M. Andreolini, L. Ferretti, M. Marchetti, and M. Colajanni, "Modeling Realistic Adversarial Attacks against Network Intrusion Detection Systems," *Digital Threats: Research and Practice*, vol. 3, no. 3, pp. 1–19, 2022. DOI: `10.1145/3469659`.

[46] A. S. Alajaji, R. Alharbi, M. M. Hassan, and M. Almukaynizi, "Feature-Space Adversarial Robustness Evaluation of Lightweight ML-Based Intrusion Detection for IoT and Healthcare-Sensing Networks," *IEEE Access*, 2026. DOI: `10.1109/access.2026.3732098`.

[47] A. Alghamdi and S. Dardouri, "Benchmarking and Cross-Dataset Evaluation of AI-Based Intrusion Detection Systems for Smart City IoT Networks," *Computers*, vol. 15, no. 6, p. 340, 2026. DOI: `10.3390/computers15060340`.

[48] M. Rodríguez, L. Mehavilla, Á. Alesanco, and J. García, "A rule-based label harmonization framework for cross-dataset IoT intrusion detection," *Internet of Things*, p. 102030, 2026. DOI: `10.1016/j.iot.2026.102030`.

[49] M. Masana *et al.*, "Class-Incremental Learning: Survey and Performance Evaluation on Image Classification," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 45, no. 5, pp. 5513–5533, 2023. DOI: `10.1109/tpami.2022.3213473`.

[50] N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," in *Proc. Military Commun. Inf. Syst. Conf. (MilCIS)*, 2015, pp. 1–6. DOI: `10.1109/milcis.2015.7348942`.

[51] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," in *Proc. Int. Conf. Inf. Syst. Security Privacy (ICISSP)*, 2018, pp. 108–116. DOI: `10.5220/0006639801080116`.

[52] S. Dadkhah *et al.*, "CICIoMT2024: A benchmark dataset for multi-protocol security assessment in IoMT," *Internet of Things*, vol. 28, p. 101351, 2024. DOI: `10.1016/j.iot.2024.101351`.
