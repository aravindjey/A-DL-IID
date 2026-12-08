# A Model-Agnostic Framework for Drift Detection and Selective Adaptation in Lightweight Network Intrusion Detection Systems

**Author(s):** *[Author Name(s) and Affiliation(s) to be inserted prior to submission]*  
**Target Venues:** *IEEE Access* / *Computers & Security* (Elsevier)  
**Authoritative Experimental Release:** Frozen v2 Corrected Dataset (`results/v2_corrected/`, `code_hash = 029fe4e5bad65c99`, `1,287` verified runs)

---

## Abstract

Lightweight network intrusion detection systems (NIDS) increasingly rely on compact neural models or compressed tree ensembles to operate under tight memory and latency budgets. However, static models trained offline degrade substantially when network traffic distributions evolve across capture sessions, device behaviors, or emerging attack families, while practical deployments rarely supply immediate ground-truth labels for supervised drift monitoring. This paper presents a **model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework** that decouples distribution-shift detection and continual model updating from the underlying classifier backbone. The framework combines stationary-calibrated input-space (Kolmogorov–Smirnov and Population Stability Index), representation-space (unbiased RBF-kernel Maximum Mean Discrepancy, where latent embeddings exist), and output-space (predictive entropy) signals inside a cooldown-gated trigger that queries a bounded annotation budget ($B = 300$ flows per alarm) and updates the backbone using a class-balanced experience-replay reservoir. We evaluate the framework across **1,287 prequential runs** (10 random seeds × 8 non-stationary and stationary scenarios × 12 models, plus 320 unconfounded ablations, 6 controlled 100-flow explainability audits, and an isolated 9-component latency profile) on UNSW-NB15 and CICIDS2017 under programmatically verified five-way disjoint splits (`100 / 100` zero-overlap, zero-duplication certificates). Rather than claiming universal neural superiority, our results establish an explicit **size–labels–accuracy Pareto frontier**: integrating our framework with an INT8-quantized DNN-BiLSTM backbone (`A-DL-IID`, `132.7–150.7 KB`) yields unanimous 10/10-seed gains over static neural baselines across all seven drift scenarios (`+1.50` to `+32.42 pp`), achieves `0.0%` stationary false alarms, and matches or leads all competitors on unseen-attack regimes (`94.81%` pure unseen; `93.52%` unseen+covariate) using `300` labels; simultaneously, applying the exact same framework to gradient-boosted trees (`Adaptive XGBoost`, `170.8–250.8 KB`; `Adaptive LightGBM`, `379.3–408.4 KB`) significantly outperforms `A-DL-IID` on heterogeneous tabular multi-day and official capture shifts (`+7.63` to `+8.66 pp` on CICIDS2017; `+2.91` to `+2.93 pp` on UNSW official, global Holm-88 $p \le 0.00485$) at `1.3×–3.0×` larger binary footprint and `1.8×–2.6×` higher UNSW annotation budgets. Unconfounded ablations further reveal that (i) hybrid monitoring's value lies in eliminating single-detector blind spots rather than dominating every scenario individually, (ii) class-balanced replay drives stability on covariate and recurring shifts while proximal L2 regularization ($\lambda = 10^{-3}$) contributes `< 0.1 pp` (non-significant), (iii) static genetic-algorithm feature pruning degrades shift robustness across all eight scenarios (`-0.16` to `-13.74 pp`), (iv) zero-label pseudo-labeling collapses (`5/5` seeds across all ablated shifts), and (v) LIME and KernelSHAP retain strong within-explainer stability after adaptation ($\rho = 0.910\text{--}0.963$) yet exhibit low cross-explainer rank agreement ($\rho = 0.384\text{--}0.412$). We explicitly bound our claims to enterprise/mixed tabular flow benchmarks and Apple M1 Pro ARM64 profiling, noting native IoT protocol captures and physical low-power gateway testing as required future work.

**Index Terms—** Concept drift, network intrusion detection, lightweight machine learning, dynamic quantization, gradient boosted decision trees, label-free drift detection, experience replay, explainable artificial intelligence.

---

## I. Introduction

Machine learning (ML) and deep learning (DL) have become central to modern network intrusion detection systems (NIDS) tasked with identifying malicious flows in high-throughput enterprise, edge, and resource-constrained network environments [1], [12], [42]. To meet strict memory and latency ceilings on edge routers and gateways, recent studies have prioritized compact architectures—including quantized hybrid deep neural network–bidirectional long short-term memory (`DNN-BiLSTM`) classifiers [1]–[3], lightweight convolutional-recurrent hybrids [4]–[6], compact gateway neural networks [8], and pruned or distilled models [10], [11]. For example, Khan *et al.* [1] recently introduced `DL-IID`, pairing genetic-algorithm (GA) feature selection, a compact `DNN-BiLSTM`, post-training INT8 dynamic quantization (`~108–151 KB`), and LIME explainability.

Despite impressive static test accuracy, offline-trained NIDS suffer from a well-documented operational vulnerability: **network traffic is inherently non-stationary** [15], [16], [30], [31]. Firmware updates, application churn, routing changes, day-to-day workload shifts, and emerging attack families continually alter both the input feature distribution $P_t(X)$ (covariate or virtual drift) and the conditional threat boundary $P_t(Y \mid X)$ (real concept drift). When static models are deployed without adaptation, post-drift Macro-F1 degrades sharply—by `4.7` to `32.4 pp` on neural models and up to `22.9 pp` on static tree ensembles in our controlled and multi-day evaluations.

Closing this gap in practical NIDS deployments introduces four coupled constraints that existing literature rarely resolves simultaneously:

1. **Label Scarcity During Monitoring:** Classical streaming detectors such as ADWIN [17] or DDM rely on continuous, immediate ground-truth error feedback [20], [31]. In real Security Operations Centers (SOCs), analyst verification is expensive and delayed, making label-free monitoring mandatory for drift triggering.
2. **Blind Spots of Single Unsupervised Statistics:** Benchmark studies of unsupervised drift detectors show that no single statistic reliably captures every shift modality [22]. Feature-marginal tests miss subtle joint or capture-level shifts, whereas output-confidence statistics fail when a miscalibrated classifier remains overconfident on unseen attacks or shifted covariates.
3. **Backbone Dependence and Unfair Evaluation:** Most adaptive NIDS proposals tightly couple drift adaptation to a single heavy architecture (e.g., contrastive autoencoders [24], representation alignment [25], or graph transformers [30], [32]) while omitting strong adaptive tabular baselines such as gradient-boosted decision trees (GBDTs) [43], [44] or under-training streaming tree baselines [47], [48]. Furthermore, synthetic stream evaluations frequently suffer from data leakage between reference calibration buffers, replay buffers, and overlapping evaluation windows [30], [39].
4. **Unverified Operational Overhead and Explainability:** Lightweight NIDS papers often cite single-flow inference latency while overlooking windowed drift-monitoring overhead, CPU thread contention, adaptation and re-quantization cost, and whether post-hoc explanations (LIME [36] and KernelSHAP [45]) remain faithful or mutually consistent after model updates [37], [38].

To address these challenges rigorously, we re-evaluate and extend the lightweight `DL-IID` lineage [1] into a **model-agnostic, label-free drift-monitoring and selective-adaptation framework** capable of driving multiple lightweight NIDS backbones—specifically an INT8-quantized `DNN-BiLSTM` (`A-DL-IID`), `Adaptive XGBoost`, and `Adaptive LightGBM`. Rather than advocating a single winning classifier, we conduct a strictly leakage-free, 10-seed empirical investigation (`1,287` total verified runs) that quantifies the exact trade-offs among post-drift Macro-F1, serialized model size, annotation budget, stationary false-alarm rate, and per-component latency.

---

## II. Related Work

### A. Lightweight and Quantized Network Intrusion Detection
Resource-constrained NIDS research has focused heavily on compressing deep models via structural pruning, knowledge distillation, or post-training quantization. Early gateway systems such as Kitsune [18] and Realguard [8] demonstrated that compact autoencoders and feedforward networks can inspect flows at millisecond latencies. Subsequent studies paired recurrent and convolutional layers (`CNN-BiLSTM`, `DNN-BiLSTM`, `GRU`) to capture nonlinear feature interactions on UNSW-NB15 and IoT benchmarks [4]–[7], [12]–[14]. Wang *et al.* [2] introduced post-training dynamic quantization for `DNN-BiLSTM` intrusion detection, followed by Misrak and Melaku [3] and Khan *et al.* [1], who integrated wrapper GA feature selection and LIME explanations into an INT8 `DNN-BiLSTM` (`DL-IID`). More recently, Benaddi *et al.* [10] and Udurume *et al.* [11] investigated SHAP-guided feature pruning and Kronecker distillation. Crucially, all of these lightweight systems assume stationary traffic distributions after offline training; none monitors distribution shift or evaluates whether static feature pruning survives covariate or capture drift [5], [9].

### B. Concept Drift Detection and Continual Adaptation in NIDS
Gama *et al.* [15] and Lu *et al.* [16] formalized the distinction between virtual covariate shift ($P_t(X)$ change) and real concept drift ($P_t(Y \mid X)$ change), alongside prequential test-then-train evaluation. Supervised error monitors such as ADWIN [17] and Hoeffding Adaptive Trees (HAT) [47] provide theoretical false-alarm bounds but assume continuous access to ground-truth labels [19], [20]. Recent NIDS surveys emphasize that immediate ground-truth labeling is unrealistic in SOC workflows [30]. Li *et al.* [31] recently established a leak-free multi-seed prequential benchmark on CICIDS2017 using River streaming classifiers [48], confirming severe static degradation, but relied on supervised error detectors (`DDM`/`EDDM`/`ADWIN`).

To reduce label dependence, recent work explores unsupervised statistical tests—such as Equal-Intensity $k$-Means [21], Kolmogorov–Smirnov ensembles [27], and Gaussian-kernel Maximum Mean Discrepancy (MMD) [35], [46]—as well as continual adaptation via contrastive autoencoders (`AOC-IDS` [24]), representation alignment (`ReCDA` [25]), multi-agent online deep learning [26], gated virtual-vs-real drift filtering (`GDD-MKA` [33]), LoRA-adapted recurrent autoencoders [34], and importance-weighted experience replay (`DRIFT-CL` [32], Guo *et al.* [28]). Experience replay is consistently found to outperform pure parameter regularization in continual learning surveys [23]. Yet existing adaptive NIDS frameworks are overwhelmingly tied to a single neural architecture, rarely compare against equivalently adapted GBDTs (`XGBoost` [43], `LightGBM` [44]), and seldom dissect individual drift-signal blind spots or per-component latency.

### C. Explainable NIDS Under Dynamic Traffic
Post-hoc explainers—chiefly LIME [36] and SHAP [45]—are widely adopted to aid SOC alert triage [37], [38]. Gaspar *et al.* [37] documented variance and runtime trade-offs between LIME and SHAP on static MLP intrusion classifiers, while Al Rawajbeh *et al.* [29] paired adaptive ensembles with SHAP on IIoT benchmarks. However, as Neupane *et al.* [38] noted, most X-IDS evaluations rely on small, static qualitative snapshots (e.g., single-instance LIME plots in [1]) and do not test whether feature rankings remain faithful after model adaptation or whether LIME and KernelSHAP agree on identical drifted traffic.

---

## III. Research Gap and Contributions

### A. Identified Research Gaps
Synthesizing the literature reveals four concrete empirical and methodological gaps:
1. **Absence of Backbone-Independent, Label-Free Drift Adaptation Benchmarks:** Existing drift-resilient NIDS papers couple adaptation mechanisms to a single neural model and omit fair comparisons against equivalently equipped adaptive GBDTs and fully trained streaming trees.
2. **Unquantified Blind Spots of Individual Label-Free Drift Signals:** While unsupervised drift benchmarks warn that no single detector dominates universally [22], NIDS studies rarely test KS, PSI, MMD, and predictive entropy side-by-side across both natural multi-day/capture shifts and de-confounded unseen-attack shifts under identical false-alarm calibration.
3. **Evaluation Leakage and Confounded Experimental Designs:** Synthetic NIDS drift benchmarks frequently reuse held-out evaluation pools for reference/replay initialization, duplicate flows across windows, confound unseen-attack emergence with synthetic covariate shifts, or conflate replay and regularization in ablations [30], [39].
4. **Incomplete Systems and Explainability Auditing:** Compact NIDS studies rarely isolate end-to-end window-monitoring latency (including CPU thread contention and re-quantization swap time) or quantify LIME-vs-SHAP rank agreement and deletion faithfulness on identical post-drift flows.

### B. Revised Contributions (Methodological vs. Systems/Engineering)
We explicitly distinguish our **methodological/analytical contributions** from our **systems/engineering contributions**. We do *not* claim that Kolmogorov–Smirnov tests, PSI, RBF-kernel MMD, predictive entropy, or reservoir replay are individually new algorithms, nor that combining existing detectors is inherently novel on its own.

**Methodological and Analytical Contributions:**
1. **Model-Agnostic Label-Free Monitoring & Selective-Adaptation Formulation:** We formalize a stationary-calibrated, cooldown-gated hybrid monitoring and selective replay-adaptation loop that interfaces cleanly with heterogeneous lightweight backbones (quantized `DNN-BiLSTM`, `XGBoost`, and `LightGBM`) under identical prequential label budgets.
2. **Empirical Proof of Detector Complementarity & Size–Labels–Accuracy Pareto Frontier:** Across 10 seeds and 8 cleanly separated scenarios (`960` comparative runs + `200` detector ablations), we demonstrate that (a) every individual label-free statistic suffers critical blind spots on at least one realistic shift whereas stationary-calibrated hybrid fusion eliminates blind spots at `0.0%` stationary FAR, and (b) adaptive GBDTs outperform quantized neural backbones on heterogeneous tabular shifts (`+2.9` to `+8.7 pp`) while `A-DL-IID` defines the ultra-compact (`132.7 KB`), minimum-UNSW-label (`300` labels) corner of the Pareto frontier.
3. **Unconfounded Negative and Mechanistic Findings:** Through strictly isolated ablations (`120` component runs + `6` controlled 100-flow XAI audits), we establish that static GA feature pruning degrades robustness across all 8 scenarios, zero-label pseudo-labeling consistently collapses, proximal L2 anchoring ($\lambda = 10^{-3}$) is statistically negligible once replay is present, and LIME vs. KernelSHAP exhibit low cross-explainer agreement despite high individual post-adaptation stability.

**Systems and Engineering Contributions:**
4. **Programmatically Verified Zero-Leakage Prequential Harness:** We engineer a five-way stratified disjoint splitting protocol (`train`, `val`, `ref_cal`, `replay_init`, `stream_pool`) with global 64-bit `sample_ids` and runtime assertions verified across `100 / 100` certificates (`0` split overlaps, `0` inter-window duplicates), correcting critical cooldown-reset and entropy-recalibration defects.
5. **Isolated Nine-Component Latency & Atomic-Swap Profile:** We instrument and profile every stage of the inference, monitoring, fine-tuning, and INT8 re-quantization swap pipeline separately on ARM64 CPU, exposing SciPy KS and PyTorch/SciPy thread contention as the true window-level bottlenecks.

---

## IV. Problem Formulation

Consider a discrete stream of non-overlapping network-flow windows $\{\mathcal{W}_w\}_{w=0}^{W-1}$, where window $\mathcal{W}_w = \{(\mathbf{x}_{w,i}, y_{w,i})\}_{i=1}^{N_w}$ contains $N_w$ standardized tabular flow records $\mathbf{x}_{w,i} \in \mathbb{R}^d$ and binary labels $y_{w,i} \in \{0, 1\}$ (`0` = Benign, `1` = Attack). At deployment time ($w \ge 0$), true labels $\{y_{w,i}\}$ are **unobserved** during inference and drift detection.

Let $f_{\theta_w}: \mathbb{R}^d \to \Delta^1$ denote the active classifier backbone parameterized by $\theta_w$, outputting class probabilities $\mathbf{p}_{w,i} = f_{\theta_w}(\mathbf{x}_{w,i})$ and hard predictions $\hat{y}_{w,i} = \arg\max_c p_{w,i,c}$. Under **strict prequential (test-then-adapt) evaluation** [15]:
1. **Test First:** Every flow in $\mathcal{W}_w$ is classified by $f_{\theta_w}$ before any drift check or parameter update occurs, yielding unbiased window metrics (primary metric: Macro-F1, alongside Accuracy, FPR, and FNR).
2. **Label-Free Drift Check:** A drift monitor $D(\mathcal{W}_w^{\text{unlbl}}, \mathcal{R}_w) \in \{0, 1\}$ inspects only unlabeled inputs $\mathbf{X}_w$, optional latent embeddings $\mathbf{Z}_w$, and predicted probabilities $\mathbf{P}_w$ against reference state $\mathcal{R}_w$.
3. **Budget-Constrained Adaptation:** Only when $D = 1$ and the cooldown constraint is satisfied may the system request oracle labels for a bounded subset $\mathcal{Q}_w \subset \mathcal{W}_w$ with $|\mathcal{Q}_w| \le B$, update its bounded class-balanced replay reservoir $\mathcal{M}_w$ ($|\mathcal{M}_w| \le M$), and produce an updated deployment model $\theta_{w+1}$ for subsequent windows.

Our objective is to characterize the multi-objective trade-off across backbones $\mathcal{B} \in \{\text{INT8 DNN-BiLSTM}, \text{XGBoost}, \text{LightGBM}\}$ over: (i) post-drift Macro-F1 across stationary, natural capture/multi-day, unseen-attack, and covariate shifts; (ii) total queried labels $\sum_w |\mathcal{Q}_w|$; (iii) stationary false-alarm rate (adaptations when $P_w = P_0$); (iv) serialized model size (KB); and (v) window-processing and adaptation latencies (ms).

---

## V. Proposed Methodology and Mathematical Formulation

![Model-Agnostic Label-Free Drift Monitoring & Selective Adaptation Framework](final_figures/fig01_framework_architecture.png)
*Fig. 1. Architecture of the model-agnostic label-free drift-monitoring and selective-adaptation framework. The inline path executes test-first inference and stationary-calibrated monitoring with zero labels; the alarm-gated path updates any pluggable backbone (INT8 `DL-IID`, `XGBoost`, or `LightGBM`) using bounded querying and class-balanced replay; post-hoc XAI runs strictly offline.*

### A. Strictly Disjoint Calibration and Backbone-Independent Interface
Prior to stream deployment, available training-capture records are partitioned into five strictly disjoint stratified subsets: $\mathcal{D}_{\text{train}}$ (fitting the preprocessor and base model $\theta_0$), $\mathcal{D}_{\text{val}}$ (early stopping only), $\mathcal{D}_{\text{ref}}$ (unlabeled drift-detector calibration), $\mathcal{D}_{\text{rep}}$ (seeding the initial class-balanced replay buffer $\mathcal{M}_0$), and $\mathcal{D}_{\text{stream}}$ (non-overlapping evaluation windows).

Any classifier exposing three standard primitives integrates into the framework without altering the monitor or replay logic:
- `predict_proba(X)` returning $\mathbf{P}_w \in [0, 1]^{N_w \times 2}$;
- optional `extract_embeddings(X)` returning penultimate representations $\mathbf{Z}_w \in \mathbb{R}^{N_w \times h}$ (used for neural backbones; gracefully omitted for tree backbones);
- `adapt(X_mix, y_mix)` updating model parameters from the combined queried-and-replay batch.

We instantiate the framework on three lightweight backbones:
1. **`A-DL-IID` (Quantized DNN-BiLSTM):** Preserving the compact architecture of [1] (`FC(d→128) → ReLU → Dropout(0.2) → FC(128→64) → ReLU → BiLSTM(64×2) → FC(128→2)`, corrected to output raw logits for numerically stable cross-entropy training), trained in FP32 and dynamically quantized to INT8 (`torch.ao.quantization.quantize_dynamic` on `nn.LSTM` via `qnnpack`, `132.7–150.7 KB`).
2. **`Adaptive XGBoost`:** Gradient-boosted trees (`max_depth=6`, `n_estimators=150`, `learning_rate=0.1`) [43] updated on alarm via warm-start refitting over the combined replay and queried batch (`170.8–250.8 KB` under drift).
3. **`Adaptive LightGBM`:** Histogram-based GBDT (`num_leaves=31`, `n_estimators=150`, `learning_rate=0.1`) [44] updated identically (`379.3–408.4 KB` under drift).

### B. Stationary-Calibrated Hybrid Label-Free Drift Monitor
At window $w$, the monitor computes up to four complementary label-free statistics comparing the incoming window against the reference state $\mathcal{R}_w$:

1. **Input-Space Kolmogorov–Smirnov (KS) Statistic:** For each feature $j \in \{1, \dots, d\}$, we compute the two-sample KS distance $D_{\text{KS}}^{(j)} = \sup_x |F_{\text{ref},j}(x) - F_{w,j}(x)|$ and summarize shift intensity via the top-$k$ mean ($k = \min(5, d)$):
   $$s_{\text{KS}}(w) = \frac{1}{k} \sum_{r=1}^{k} D_{\text{KS}}^{((r))}$$
2. **Input-Space Population Stability Index (PSI):** Using decile bin edges fitted on $\mathcal{D}_{\text{ref}}$ with Laplace smoothing $\epsilon = 10^{-6}$,
   $$\text{PSI}_j = \sum_{b=1}^{10} (q_{w,j,b} - p_{\text{ref},j,b}) \ln\left(\frac{q_{w,j,b} + \epsilon}{p_{\text{ref},j,b} + \epsilon}\right), \qquad s_{\text{PSI}}(w) = \frac{1}{k} \sum_{r=1}^{k} \text{PSI}_{((r))}$$
3. **Representation-Space Unbiased RBF-Kernel MMD$^2$ [46] (Neural Backbones):** Subsampling $m = 300$ latent embeddings $\mathbf{Z}_{\text{ref}}$ and $\mathbf{Z}_w$ with median-heuristic bandwidth $\sigma$:
   $$s_{\text{MMD}}(w) = \widehat{\text{MMD}}^2_u(\mathbf{Z}_{\text{ref}}, \mathbf{Z}_w)$$
4. **Output-Space Predictive Entropy Shift:** Let $\bar{H}_w = \frac{1}{N_w} \sum_{i=1}^{N_w} \left(-\sum_{c} p_{w,i,c} \ln(p_{w,i,c} + \epsilon)\right)$ denote mean Shannon entropy. Its standardized excursion from the reference mean $\mu_H$ is
   $$s_{\text{Ent}}(w) = \frac{|\bar{H}_w - \mu_H|}{\sigma_H + 10^{-4}}$$

**Stationary Bootstrap Calibration:** To guarantee consistent false-alarm control across datasets and backbones without hand-tuning thresholds per stream, we draw $B_{\text{cal}} = 20$ disjoint stationary sub-windows from $\mathcal{D}_{\text{ref}}$ prior to deployment, estimate the stationary distribution of each statistic $m \in \{\text{KS}, \text{PSI}, \text{MMD}, \text{Ent}\}$, and set each threshold $\tau_m$ at a conservative stationary upper bound ($\mu_m^{\text{cal}} + \kappa \sigma_m^{\text{cal}}$ with calibrated floor). The normalized hybrid composite score is the max-fusion across active signals:
$$S_w = \max_{m \in \mathcal{A}} \left(\frac{s_m(w)}{\tau_m}\right)$$
where $\mathcal{A} = \{\text{KS}, \text{PSI}, \text{MMD}, \text{Ent}\}$ for neural backbones and $\mathcal{A} = \{\text{KS}, \text{PSI}, \text{Ent}\}$ for GBDT backbones.

**Cooldown Gate & Reference Refresh Integrity:** An adaptation alarm fires if and only if $S_w > 1.0$ **and** $c_w \ge L_{\text{cd}}$ ($L_{\text{cd}} = 2$ windows), where $c_w$ counts windows elapsed since the last adaptation. Critically, after adapting on window $w$ and refreshing $\mathcal{R}_{w+1}$ to the newly adapted regime, we enforce `reset_cooldown=False` (keeping $c_{w+1} = 0$) and `preserve_calibrated_ent_std=True` (retaining the stationary-calibrated scale $\sigma_H$ rather than collapsing it onto a single post-adaptation window). This prevents post-adaptation trigger storms and guarantees zero consecutive adaptations.

### C. Selective Querying, Class-Balanced Replay, and Atomic Swap
When an alarm fires, the framework selects $B = 300$ flows from $\mathcal{W}_w$ via **uncertainty-stratified querying** (70% highest predictive entropy near the decision boundary, 30% uniform random coverage; compared directly against 100% uniform random querying and zero-label high-confidence pseudo-labeling $\tau_{\text{pseudo}} = 0.90$ in Ablation 2). Queried labeled pairs $\mathcal{Q}_w$ are inserted into a fixed-capacity **class-balanced reservoir replay buffer** $\mathcal{M}$ ($M = 4,000$, maintaining separate benign/attack reservoirs of capacity $M/2$ each).

For model updating, we draw $\lfloor r B \rfloor$ replay flows ($r = 1.5$, i.e., $450$ replay flows alongside $300$ newly queried flows) and form $\mathcal{U}_w = \mathcal{Q}_w \cup \mathcal{M}_{\text{batch}}$:
- **Neural Backbone (`A-DL-IID`):** The shadow FP32 copy is fine-tuned for 6 epochs (Adam, $\eta = 5 \times 10^{-4}$, batch size 64) minimizing cross-entropy plus optional proximal L2 anchoring $\frac{\lambda}{2} \|\theta - \theta_{\text{prev}}\|_2^2$ ($\lambda = 10^{-3}$; isolated against $\lambda = 0$ in Ablation 2), then dynamically re-quantized to INT8 and atomically swapped into the live inference slot.
- **GBDT Backbones (`Adaptive XGBoost`, `Adaptive LightGBM`):** The tree ensemble is refitted over the full current replay buffer enriched with up-weighted newly queried flows $\mathcal{Q}_w$, preserving identical trigger timings, replay capacity, and annotation budgets.

### D. Offline Explainability Audit Protocol
Because post-hoc perturbation explainers cannot run inline at flow rates, we treat LIME [36] and KernelSHAP [45] strictly as **offline SOC audit tools**. To avoid sample-mismatch artifacts, Static and Adapted models are audited on the **exact same 100 class-balanced unseen post-drift flows** (window $w = 8$, 50 benign + 50 attack) using the **exact same `ref_cal[:1000]` background**, evaluated via Spearman $\rho$, Kendall $\tau$, mean-centered Pearson $r$ (avoiding positive-orthant cosine inflation), Top-10 Jaccard overlap, and **Top-5 deletion faithfulness** (mean predicted-class confidence drop when masking the top-5 attributed features to background means).

---

## VI. Experimental Setup

### A. Authoritative Datasets, Five-Way Disjoint Splits, and Leakage Verification
All experiments use two widely studied public NIDS benchmarks—**UNSW-NB15** [40] (`42` clean numeric/encoded features after removing `id`, `label`, and `attack_cat`) and **CICIDS2017** [41] (`78` clean flow features across chronological Tuesday–Friday captures after stripping identifiers/timestamps). We emphasize that UNSW-NB15 and CICIDS2017 are **enterprise/mixed network benchmarks**, not native IoT-protocol captures (e.g., MQTT/CoAP/Modbus); our scope is explicitly bounded accordingly (Section IX).

Every raw flow receives a globally unique 64-bit `sample_id`. Preprocessors (`TabularIDSPreprocessor`) are fitted strictly on `train` only. Table I summarizes our five-way disjoint partitions, validated at runtime by `100 / 100` zero-overlap, zero-duplication certificates (`results/v2_corrected/leakage_audit_v2.json`).

**TABLE I — Strictly Disjoint Five-Way Partitions and Stream Verification (10 Seeds; 100/100 Certificates PASS)**

| Dataset Partition | Total Flows | `train` | `val` | `ref_cal` | `replay_init` | `stream_pool` | Windows (Flows) | Overlaps / Dupes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :---: |
| UNSW-NB15 (Full) | 175,341 | 105,204 (60%) | 17,534 (10%) | 8,767 (5%) | 8,767 (5%) | 35,069 (20%) + 82,332 official test | 18 × 1,500 (27,000) | **0 / 0** |
| UNSW-NB15 (Known/Unseen) | 147,577 + 27,764 unseen | 88,545 (60%) | 14,758 (10%) | 7,379 (5%) | 7,379 (5%) | 29,516 known + 27,764 same-capture unseen | 18 × 1,200 (21,600) | **0 / 0** |
| CICIDS2017 (Multi-Day) | 76,499 init + 85,501 future | 53,549 (70%) | 10,710 (14%) | 6,120 (8%) | 6,120 (8%) | Wed tail (3w), Thu WebAtk (4w), Fri DDoS (4w), Fri PortScan (4w) | 15 × 2,000 (30,000) | **0 / 0** |

### B. Eight Cleanly Separated Evaluation Scenarios
To eliminate confounding between unseen attacks, capture shifts, and synthetic feature drifts, we evaluate **eight distinct scenarios**:
1. **`UNSW_stationary`:** Non-overlapping in-distribution stream from `stream_pool` (measures false-alarm rate).
2. **`UNSW_natural_official_shift`:** Windows `w=0..5` from `stream_pool` (`UNSW_NB15_training-set.csv`); `w=6..17` from `UNSW_NB15_testing-set.csv` (natural inter-capture shift).
3. **`CICIDS2017_natural_multiday`:** Trained on Tuesday + first 70% of Wednesday; evaluated chronologically across Wednesday final 30% (`Wed_InDist`, `w=0..2`), Thursday WebAttacks (`w=3..6`), Friday DDoS (`w=7..10`), and Friday PortScan (`w=11..14`).
4. **`UNSW_pure_unseen_attacks`:** Trained only on `Normal` + 5 known families (`Generic`, `Exploits`, `Fuzzers`, `DoS`, `Reconnaissance`); `w=6..17` inject 4 held-out families (`Analysis`, `Backdoor`, `Shellcode`, `Worms`) drawn from the **same training capture** with **zero synthetic covariate shift** (`cov=0.0`).
5. **`UNSW_unseen_plus_covariate`:** Same de-confounded unseen-attack split paired explicitly with a `0.55`-intensity covariate shift at `w=6` (compound shift).
6. **`UNSW_pure_sudden_covariate`:** Abrupt feature-scale and location shift at `w=6` across non-overlapping `stream_pool` windows.
7. **`UNSW_gradual_covariate`:** Strictly `0.0` intensity for all $w < 6$, ramping via a smooth raised-cosine curve across `w=6..12`.
8. **`UNSW_recurring_regime`:** Alternating regimes $A \to B \to A \to B$ every 4 windows to measure backward forgetting.

### C. Twelve Models, Statistical Protocol, and Hardware Disclosure
We evaluate **12 models** across **10 independent random seeds** (`42, 100, 202, 303, 404, 505, 606, 707, 808, 909`, yielding `960 / 960` completed runs): our three framework-integrated backbones (`A_DL_IID_Proposed`, `Adaptive_XGBoost`, `Adaptive_LightGBM`), two neural adaptation baselines (`Oracle_ADWIN_DL_IID` with oracle error feedback, `Periodic_Retrain_DL_IID` every $K=4$ windows), a fully trained online streaming tree (`Streaming_River_HAT` [47], [48] trained on **100% of `train`** with `150` online labels/window), and six static baselines (`Static_DL_IID_INT8`, `Static_DL_IID_GA_INT8` across all 8 scenarios, `Static_MLP`, `Static_RandomForest`, `Static_XGBoost`, `Static_LightGBM`).

All **88 paired comparisons** (`A_DL_IID_Proposed` vs. all 11 baselines × 8 scenarios) report paired Student's $t$-test ($df=9$), exact two-sided Wilcoxon signed-rank test (minimum exact $p = 2/2^{10} = 0.001953$), Shapiro–Wilk normality diagnostics, bias-corrected Hedges' $g_z$, within-scenario Holm–Bonferroni (`Holm-11`) [49], global Holm–Bonferroni (`Holm-88`), and global Benjamini–Hochberg FDR $q$-values [50]. Whenever Shapiro–Wilk rejects normality ($p < 0.05$, observed in `14 / 88` comparisons due to static-model collapse tails), exact Wilcoxon serves as the primary valid inference.

**Hardware & Software Environment:** All experiments and isolated latency measurements were executed on an **Apple M1 Pro (8-core ARM64 CPU, 16 GB RAM, macOS 15.7.7)** running Python 3.11.13, PyTorch 2.5.1 (`qnnpack` INT8 backend), XGBoost 2.1.4, LightGBM 4.7.0, River 0.22.0, LIME 0.2.0.1, and SHAP 0.47.2. We explicitly do **not** claim physical Raspberry Pi or Jetson edge-gateway measurements.

---

## VII. Experimental Results

All results in this section are drawn exclusively from the frozen v2 dataset (`results/v2_corrected/`, `1,287 / 1,287` runs `ok`, `0` consecutive-adaptation violations).

### A. Main Comparative Benchmark: Model-Agnostic Gains and Adaptive GBDT Advantage

Table II and Fig. 2 report post-drift Macro-F1 across all 12 models and 8 scenarios; Table IV summarizes the corrected 10-seed hypothesis tests.

**TABLE II — Post-Drift Macro-F1 (%) Across 12 Models and 8 Scenarios (10 Seeds, Mean ± SD)**

| Model | `CICIDS2017` Natural | `UNSW` Official | `UNSW` Pure Unseen | `UNSW` Unseen+Cov | `UNSW` Sudden Cov | `UNSW` Gradual Cov | `UNSW` Recurring | `UNSW` Stationary |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A-DL-IID (Ours, INT8)` | 56.12 ± 2.77 | 89.41 ± 0.69 | 94.81 ± 0.15 | **93.52 ± 0.58** | 87.64 ± 3.49 | 89.29 ± 2.62 | 89.63 ± 2.08 | 93.71 ± 0.14 |
| `Adaptive XGBoost (Ours)` | 63.75 ± 1.27 | 92.32 ± 0.39 | **94.85 ± 0.35** | 93.23 ± 1.45 | **90.73 ± 0.77** | 90.63 ± 0.78 | 91.05 ± 0.36 | 94.97 ± 0.26 |
| `Adaptive LightGBM (Ours)` | **64.77 ± 0.81** | **92.34 ± 0.56** | 94.61 ± 0.29 | 93.50 ± 1.04 | 90.57 ± 0.75 | **90.93 ± 0.46** | 90.99 ± 0.36 | **95.00 ± 0.24** |
| `Oracle ADWIN (DL-IID)` | 54.92 ± 2.12 | 89.41 ± 0.69 | 93.31 ± 0.54 | 92.35 ± 0.73 | 87.64 ± 3.49 | 87.43 ± 3.09 | 89.31 ± 2.12 | 93.71 ± 0.14 |
| `Periodic K=4 (DL-IID)` | 55.62 ± 0.90 | 89.71 ± 0.38 | 94.53 ± 0.19 | 92.79 ± 0.59 | 83.86 ± 5.66 | 87.32 ± 4.29 | 89.63 ± 2.08 | 93.16 ± 0.23 |
| `Streaming River HAT` | 55.81 ± 3.66 | 83.96 ± 1.60 | 91.04 ± 1.12 | 86.60 ± 2.05 | 79.27 ± 9.02 | 82.26 ± 6.57 | 80.73 ± 6.76 | 92.31 ± 0.48 |
| `Static RandomForest` | 48.36 ± 0.20 | 86.04 ± 0.40 | 94.56 ± 0.25 | 89.62 ± 1.17 | 89.16 ± 2.72 | 89.77 ± 2.16 | **91.68 ± 1.45** | 94.94 ± 0.19 |
| `Static XGBoost` | 45.54 ± 3.40 | 86.99 ± 0.39 | 94.72 ± 0.22 | 84.35 ± 12.24 | 87.04 ± 4.96 | 87.96 ± 4.17 | 90.47 ± 2.77 | 94.97 ± 0.26 |
| `Static LightGBM` | 41.85 ± 3.54 | 87.04 ± 0.43 | 94.83 ± 0.21 | 83.07 ± 8.74 | 86.82 ± 4.39 | 87.64 ± 3.70 | 90.39 ± 2.38 | 95.00 ± 0.24 |
| `Static MLP` | 48.61 ± 0.45 | 84.72 ± 0.50 | 93.31 ± 0.25 | 89.25 ± 1.87 | 72.11 ± 18.04 | 75.80 ± 15.19 | 81.47 ± 10.32 | 93.73 ± 0.23 |
| `Static DL-IID (INT8)` | 48.46 ± 0.37 | 84.70 ± 0.99 | 93.31 ± 0.54 | 90.29 ± 1.05 | 68.96 ± 19.32 | 73.20 ± 16.19 | 79.50 ± 10.94 | 93.71 ± 0.14 |
| `Static DL-IID + GA` | 42.01 ± 2.66 | 84.54 ± 1.29 | 90.23 ± 0.34 | 88.20 ± 3.66 | 55.22 ± 25.32 | 60.80 ± 21.60 | 71.46 ± 14.45 | 93.01 ± 0.16 |

![Post-Drift Macro-F1 with 95% CIs Across All 8 Scenarios](final_figures/fig02_comparative_macro_f1_ci.png)
*Fig. 2. Post-drift Macro-F1 (%) with 95% confidence intervals across all eight v2 scenarios ($n = 10$ seeds; `*` denotes models driven by our label-free hybrid monitoring and selective replay framework).*

Five substantive empirical findings stand out immediately:

1. **Adaptive GBDTs Outperform `A-DL-IID` on Heterogeneous Tabular Shifts:** Equipping `XGBoost` and `LightGBM` with our exact label-free Hybrid monitor and class-balanced replay boosts them dramatically over their static versions (`+18.21 pp` / `+22.92 pp` on `CICIDS2017`; `+5.33 pp` / `+5.30 pp` on `UNSW_natural_official_shift`; `+8.88 pp` / `+10.43 pp` on `UNSW_unseen_plus_covariate`) and yields **statistically significant superiority over `A-DL-IID`** on `CICIDS2017_natural_multiday` (`63.75%` and `64.77%` vs. `56.12%`, 0/10 wins for `A-DL-IID`, global Holm-88 $p = 0.00485$ and $0.00014$) and `UNSW_natural_official_shift` (`92.32%` and `92.34%` vs. `89.41%`, global Holm-88 $p = 0.00014$ and $0.00036$). On `UNSW_pure_sudden_covariate`, `Adaptive XGBoost` leads `A-DL-IID` by `+3.09 pp` (Wilcoxon Holm-11 $p = 0.0273$, BH $q = 0.0256$), while differences on `UNSW_gradual_covariate` (`-1.35` to `-1.64 pp`) and `UNSW_recurring_regime` (`-1.37` to `-1.42 pp`) are non-significant after Holm correction.
2. **Mechanistic Diagnosis of the CICIDS2017 Gap (`Fri_PortScan` & Minority-Attack FNR):** Inspecting the Seed-42 chronological trajectory (Fig. 4b) reveals *why* adaptive GBDTs pull ahead on CICIDS2017. On `Thu_WebAttacks` (rare minority attacks where Accuracy is `98.35%` yet FNR remains `52.2–55.0%`), `A-DL-IID` (`61.33%`) slightly edges `Adaptive XGBoost` (`59.93%`) and `Adaptive LightGBM` (`60.30%`). On `Fri_DDoS`, `A-DL-IID` (`79.44%`, FNR `9.6%`) nearly matches both adaptive GBDTs (`80.39–80.50%`). The entire `-7.6` to `-8.7 pp` aggregate gap originates on **`Fri_PortScan`**, where axis-aligned tree splits rapidly isolate ultra-short scan flows from `B = 300` queried samples (`51.6–51.9%`, FNR `74.4–75.0%`), whereas 6 epochs of low-learning-rate neural fine-tuning mixed `1.5:1` with historical replay fail to shift the `DNN-BiLSTM` boundary (`27.2%`, FNR `100%`). Furthermore, all three label-free adaptive models trigger `2.0` times on `Wed_InDist` (final 30% of Wednesday, where `Oracle_ADWIN` also triggers `0.5` times), reflecting genuine intra-day non-stationarity between Tuesday/early Wednesday and late Wednesday.
3. **Strong Neural Recovery and Unseen-Attack Label Efficiency of `A-DL-IID`:** Within the neural family, `A-DL-IID` defeats `Static_DL_IID_INT8`, `Static_DL_IID_GA_INT8`, and `Static_MLP` on **10/10 seeds across all seven non-stationary scenarios** (`+1.50` to `+32.42 pp`, all significant via exact Wilcoxon Holm-11 $p = 0.0215$). On `UNSW_pure_unseen_attacks` (Fig. 5a), `A-DL-IID` (`94.81%`) ties `Adaptive XGBoost` (`94.85%`, $p=0.760$) and `Static LightGBM` (`94.83%`, $p=0.888$) while significantly defeating `Oracle_ADWIN_DL_IID` (`93.31%`, global Holm-88 $p = 0.00059$, because `ADWIN` fires `0.0` times across all 10 seeds!), cutting FPR from `10.56%` to `5.99%` using half the labels of adaptive GBDTs (`300` vs. `600–780`). On compound `UNSW_unseen_plus_covariate`, static GBDTs collapse (`84.35%` / `83.07%`), while `A-DL-IID` (`93.52%`) matches or slightly leads all 12 models using `300` labels vs. `600–660` for adaptive GBDTs.
4. **Honest Disclosure of Non-Significant Comparisons on CICIDS2017:** On `CICIDS2017_natural_multiday`, `A-DL-IID` (`56.12%`) does **not** statistically outperform `Oracle_ADWIN_DL_IID` (`54.92%`, $p=0.145$), `Periodic_Retrain_DL_IID` (`55.62%`, $p=0.594$), or full-train `Streaming_River_HAT` (`55.81%`, $p=0.763$). On all seven UNSW scenarios, however, `A-DL-IID` significantly beats full-train `River HAT` (`+1.40` to `+8.90 pp`) while being **`45×–68×` smaller** (`132.7 KB` vs. `6.77–9.11 MB`).
5. **Fixed Gradual Shift & Zero Stationary False Alarms:** With the cooldown bug and pre-drift gradual tail corrected (Fig. 5b), `A-DL-IID` records **`0.0` pre-drift adaptations** on all seven UNSW scenarios, **`0.0%` false alarms** on `UNSW_stationary`, and only `3.0` adaptations (`900` labels) on `UNSW_gradual_covariate`, significantly outperforming `Oracle_ADWIN_DL_IID` (`+1.86 pp`, 10/10 wins, global Holm-88 $p = 0.00493$).

![Natural Shift Trajectories](final_figures/fig04_stream_trajectories_natural.png)
*Fig. 4. Seed-42 prequential Macro-F1 trajectories on natural capture/temporal shifts: (a) `UNSW_natural_official_shift` and (b) `CICIDS2017_natural_multiday` (illustrating Thursday WebAttacks minority FNR and Friday PortScan divergence between neural and GBDT backbones).*

![De-confounded Unseen Attacks and Fixed Gradual Shift](final_figures/fig05_unseen_deconfounded_and_gradual.png)
*Fig. 5. Controlled diagnostic regimes: (a) De-confounded `UNSW_pure_unseen_attacks` (`cov=0.0`) versus compound `UNSW_unseen_plus_covariate` (`cov=0.55`, 10-seed means with 95% CIs); (b) Fixed `UNSW_gradual_covariate` showing zero pre-drift triggers before $w = 6$ and clean tracking along the raised-cosine ramp.*

### B. Model Size, Annotation Budget, and Predictive Performance Pareto Frontier

Table III and Fig. 3 synthesize the core systems-vs-accuracy trade-off across all 12 models.

**TABLE III — Model Size, Label Budget, Stationary Stability, and Detection Performance Trade-Offs (10 Seeds)**

| Model | Size (KB) | Mean Non-Stat F1 (%) [7 Drift] | Mean Natural F1 (%) [CICIDS+UNSW] | Stationary F1 (%) | Mean Drift Labels | Stationary Adapts | Mean Adapt Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A-DL-IID (Ours, INT8)` | **132.7–150.7** | 85.77 | 72.76 | 93.71 | **759** | **0.0** | 1.16 |
| `Adaptive XGBoost (Ours)` | 170.8–250.8 | 88.08 | 78.03 | 94.97 | 926 | **0.0** | 1.18 |
| `Adaptive LightGBM (Ours)` | 379.3–408.4 | **88.23** | **78.56** | **95.00** | 973 | **0.0** | 1.89 |
| `Oracle ADWIN (DL-IID)` | 132.7–150.7 | 84.82 | 72.17 | 93.71 | 484 | 0.0 | 0.44 |
| `Periodic K=4 (DL-IID)` | 132.7–150.7 | 85.08 | 72.66 | 93.16 | 1,157 | 4.0 (wasted) | 1.09 |
| `Streaming River HAT` | 5,486–9,106 | 79.96 | 69.88 | 92.31 | 2,636 | 18.0 (wasted) | 1.26 |
| `Static RandomForest` | 2,807–19,221 | 84.11 | 67.20 | 94.94 | 0 | 0.0 | 0.00 |
| `Static XGBoost` | 260.6–437.4 | 81.44 | 66.26 | 94.97 | 0 | 0.0 | 0.00 |
| `Static LightGBM` | 515.9–525.8 | 80.37 | 64.45 | 95.00 | 0 | 0.0 | 0.00 |
| `Static MLP` | **56.5–74.5** | 77.87 | 66.67 | 93.73 | 0 | 0.0 | 0.00 |
| `Static DL-IID (INT8)` | 132.7–150.7 | 76.96 | 66.58 | 93.71 | 0 | 0.0 | 0.00 |
| `Static DL-IID + GA` | 115.7–126.7 | 70.35 | 63.28 | 93.01 | 0 | 0.0 | 0.00 |

![Size vs F1 and Labels vs F1 Pareto Frontier](final_figures/fig03_pareto_size_labels_f1.png)
*Fig. 3. Three-way Pareto trade-off across all 12 models: (a) serialized model size (KB, log scale) versus mean non-stationary Macro-F1 across 7 drift scenarios; (b) mean annotation budget versus mean Macro-F1 across the two natural shifts (`CICIDS2017` + `UNSW Official`).*

The Pareto frontier is unmistakable: `Static MLP` (`56.5–74.5 KB`) defines the zero-label minimum-size corner (`77.87%` non-stat F1); **`A-DL-IID` (`132.7–150.7 KB`, `759` mean drift labels, `300` on discrete UNSW shifts)** lifts non-stationary F1 to `85.77%` (`+8.81 pp` over `Static DL-IID`) with `0.0` stationary adaptations; **`Adaptive XGBoost` (`170.8–250.8 KB`, `926` mean labels)** advances non-stationary F1 to `88.08%` (`78.03%` natural shifts) at just `1.7×` the neural footprint; and **`Adaptive LightGBM` (`379.3–408.4 KB`, `973` mean labels)** reaches `88.23%` (`78.56%` natural shifts). Both `Streaming River HAT` (`5.5–9.1 MB`, `2,636` labels, `79.96%`) and `Static RandomForest` (`2.8–19.2 MB`, `84.11%`) are strictly Pareto-dominated in size and accuracy.

**TABLE IV — Selected Paired Statistical Tests (`A-DL-IID` vs. Baselines, $n = 10$ Seeds; Full 88-Test Matrix in `statistical_tests_v2.csv`)**

| Scenario | Baseline | $\Delta$ F1 (pp) | Hedges' $g_z$ | W/T/L | Raw $t$ $p$ | Exact Wilc. $p$ | Holm-11 ($t$ / W) | Global Holm-88 ($t$) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `CICIDS2017 Natural` | `Adaptive LightGBM` | **-8.66** | -3.13 | 0/0/10 | 1.84e-6 | 0.00195 | **1.8e-5 / 0.0215** | **0.00014** | Loss (Global Holm) |
| `CICIDS2017 Natural` | `Adaptive XGBoost` | **-7.63** | -1.94 | 0/0/10 | 8.66e-5 | 0.00195 | **0.0003 / 0.0215** | **0.00485** | Loss (Global Holm) |
| `CICIDS2017 Natural` | `Oracle ADWIN` / `River HAT` | +1.20 / +0.31 | +0.46 / +0.09 | 7/0/3 ; 6/0/4 | 0.145 / 0.763 | 0.131 / 0.695 | 0.436 / 1.000 | 1.000 | NS |
| `CICIDS2017 Natural` | `Static DL-IID` / `Static XGB` | **+7.66 / +10.57** | +2.48 / +2.52 | 10/0/0 | 1.2e-5 / 1.1e-5 | 0.00195 | **7.8e-5 / 0.0215** | **0.00075 / 0.00067** | Win (Global Holm) |
| `UNSW Official` | `Adaptive LightGBM` / `XGB` | **-2.93 / -2.91** | -2.76 / -3.13 | 0/0/10 | 5.2e-6 / 1.8e-6 | 0.00195 | **3.2e-5 / 0.0215** | **0.00036 / 0.00014** | Loss (Global Holm) |
| `UNSW Official` | `Static DL-IID` / `Static XGB` | **+4.71 / +2.42** | +5.92 / +2.80 | 10/0/0 | 7.4e-9 / 4.6e-6 | 0.00195 | **8.1e-8 / 0.0215** | **6.3e-7 / 0.00033** | Win (Global Holm) |
| `UNSW Pure Unseen` | `Oracle ADWIN` / `Static DL-IID` | **+1.50** | +2.59 | 10/0/0 | 8.87e-6 | 0.00195 | **7.1e-5 / 0.0215** | **0.00059** | Win (Global Holm) |
| `UNSW Pure Unseen` | `Static XGBoost` / `Adaptive XGB` | +0.10 / -0.04 | +0.32 / -0.09 | 5/0/5 | 0.302 / 0.760 | 0.492 / 1.000 | 0.905 / 1.000 | 1.000 | NS (Tie) |
| `UNSW Unseen+Cov` | `Static DL-IID` / `Static XGB` `SW*` | **+3.23 / +9.17** | +3.45 / +0.68 | 10/0/0 | 8.0e-7 / 0.043 | 0.00195 | **8.8e-6 / 0.0215** | **6.2e-5** / 1.000 | Win (Holm-88 / Wilc.) |
| `UNSW Gradual Cov` | `Oracle ADWIN` / `Static DL-IID` `SW*` | **+1.86 / +16.08** | +1.93 / +1.07 | 10/0/0 | 9.0e-5 / 0.0049 | 0.00195 | **0.0010 / 0.0215** | **0.00493** / 0.206 | Win (Holm-88 / Wilc.) |

*(`SW*` denotes Shapiro–Wilk $p < 0.05$ on paired differences, where exact Wilcoxon is the primary valid inference.)*

### C. Ablation 1: Complementary Behavior and Limitations of Hybrid Drift Monitoring

Table V and Fig. 6 evaluate each individual drift detector across 5 seeds and 5 scenarios (including both natural shifts).

**TABLE V — Ablation 1: Multi-Seed Drift Detector Complementarity — Macro-F1 (%) and Mean Adaptations (5 Seeds)**

| Detector | `UNSW Stationary` | `UNSW Official` | `UNSW Pure Unseen` | `UNSW Sudden Cov` | `CICIDS2017 Natural` | Primary Failure / Blind Spot |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Hybrid_LF` (Proposed)** | **93.74% (0.0)** | **89.55% (1.0)** | **94.85% (1.0)** | **88.87% (1.0)** | 56.00% (6.6) | None (lags `MMD_Only` on CICIDS by `-1.61 pp`, NS) |
| `KS_Only` | 93.74% (0.0) | **84.74% (0.0)** | 94.85% (1.0) | 88.87% (1.0) | 54.61% (6.6) | Completely misses `UNSW Official` (`-4.82 pp`, $p=0.0004$) |
| `PSI_Only` | 93.74% (0.0) | **84.74% (0.0)** | 94.85% (1.0) | 88.87% (1.0) | 54.09% (7.0) | Completely misses `UNSW Official` (`-4.82 pp`, $p=0.0004$) |
| `MMD_Only` | 93.74% (0.0) | **85.68% (0.2)** | 94.60% (1.0) | 87.50% (0.8) | **57.61% (6.0)** | Misses 4/5 `UNSW Official` seeds (`-3.87 pp`, $p=0.0078$) |
| `Entropy_Only` | 93.74% (0.0) | 89.60% (1.2) | **93.88% (0.6)** | **75.47% (0.6)** | **51.56% (0.8)** | Misses 2/5 unseen/sudden & under-triggers CICIDS |
| `Oracle_ADWIN` | 93.74% (0.0) | 89.55% (1.0) | **93.37% (0.0)** | 88.87% (1.0) | 54.90% (6.0) | Misses `UNSW Pure Unseen` (`-1.47 pp`, $p=0.0006$) |
| `Periodic_K4` | 93.22% (4.0) | 89.80% (4.0) | 94.47% (4.0) | 84.71% (4.0) | 56.64% (3.0) | Wastes `1,200` stationary labels (`-0.52 pp`, $p=0.0033$) |
| `Static_None` | 93.74% (0.0) | 84.74% (0.0) | 93.37% (0.0) | 70.32% (0.0) | 48.75% (0.0) | No adaptation |

![Ablation 1 Detector Complementarity Heatmap](final_figures/fig06_detector_complementarity_heatmap.png)
*Fig. 6. Ablation 1 heatmap (5 seeds) demonstrating cross-scenario detector complementarity: every single-statistic detector has at least one severe blind spot (red/orange cells), whereas `Hybrid_LF` is the only label-free monitor covering all five scenarios with zero stationary false alarms.*

The ablation demonstrates **coverage complementarity rather than universal per-scenario dominance**: `KS_Only`, `PSI_Only`, and `MMD_Only` fail on `UNSW_natural_official_shift` (losing `3.87–4.82 pp`, 5/5 seeds, $p \le 0.0078$), while `Entropy_Only` catches `UNSW_natural_official_shift` (`89.60%`) yet fails on `UNSW_pure_sudden_covariate` (`75.47%`), `UNSW_pure_unseen_attacks` (`93.88%`, $p=0.0183$), and `CICIDS2017` (`51.56%`). Conversely, `Hybrid_LF` carries two honest limitations: (i) on `CICIDS2017`, `MMD_Only` slightly leads (`57.61%` vs. `56.00%`, NS $p=0.240$) using slightly fewer triggers (`6.0` vs. `6.6`), and (ii) running KS alongside PSI and MMD adds substantial CPU latency (`74.4 ms` for KS alone; Section VII.F), suggesting that a leaner `PSI + Entropy` (or `PSI + MMD + Entropy`) subset is a promising latency-optimization avenue.

### D. Ablation 2 & Negative Feature-Selection Findings

Table VI and Fig. 7 present the strictly unconfounded component isolation (`5` seeds × `3` scenarios = `120` runs) alongside the 10-seed GA feature-selection comparison.

**TABLE VI — Ablation 2: Unconfounded Isolation of Replay, Proximal Regularization, Query Strategy, and Budget (5 Seeds)**

| Variant | `UNSW Official` F1 (%) | `UNSW Sudden Cov` F1 (%) | `UNSW Recurring` F1 (%) | Recurring Forgetting (%) | Paired Delta vs. `Full` ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Full_Replay_Prox_Unc_B300` | 89.55 ± 0.57 | 88.87 ± 2.24 | 90.06 ± 1.98 | 0.43 | Reference (`Replay=Y, lam=1e-3, Unc, B=300`) |
| `No_Replay_KeepProx_B300` | 89.70 ± 0.70 | **87.60 ± 2.68** | **88.41 ± 3.37** | 0.70 | Pure Replay: `-0.15` (NS), **`+1.27` ($p=0.0258$)**, `+1.65` ($p=0.0623$, 5/5) |
| `KeepReplay_NoProx_B300` | 89.53 ± 0.55 | 88.89 ± 2.23 | 89.97 ± 2.02 | 0.51 | Pure Proximal: **`+0.02`, `-0.02`, `+0.09 pp` (ALL NS, $p \ge 0.17$)** |
| `NoReplay_NoProx_B300` | 89.71 ± 0.70 | 87.59 ± 2.67 | 88.34 ± 3.45 | 0.59 | Matches `No_Replay_KeepProx` (confirms Replay drives stability) |
| `Random_Query_B300` | 89.55 ± 0.44 | 88.54 ± 2.40 | 89.52 ± 2.10 | 1.15 | Unc vs. Random: `0.00`, `+0.33`, `+0.54 pp` (ALL NS, $p \ge 0.055$) |
| `ZeroLabel_PseudoLabel` | **87.64 ± 0.92** | **69.79 ± 24.36** | **79.42 ± 13.71** | 1.30 | **Collapses 5/5 seeds in all 3 scenarios** (`-1.91` to `-19.08 pp`) |
| `Budget_B100` | 88.39 ± 0.85 | 86.76 ± 4.75 | 88.42 ± 3.90 | 0.66 | `-1.16` to `-2.11 pp` vs. `B=300` |
| `Budget_B600` | **90.46 ± 0.45** | **89.17 ± 2.49** | **90.20 ± 2.01** | 0.77 | `+0.91 pp` ($p=0.0208$) on official; `+0.14–0.30 pp` (NS) elsewhere |

![Ablation 2 Component Isolation and Negative GA Finding](final_figures/fig07_ablation_components_and_ga.png)
*Fig. 7. (a) Unconfounded component isolation (5 seeds): experience replay drives covariate/recurring stability, proximal $\lambda=10^{-3}$ is negligible, and zero-label pseudo-labeling collapses; (b) Negative feature-selection finding (10 seeds): static GA pruning degrades Macro-F1 across all 8 scenarios.*

Four critical negative and nuanced findings emerge:
- **Experience Replay vs. Proximal Regularization:** Isolating replay (`Full` vs. `No_Replay_KeepProx`) confirms real gains on covariate (`+1.27 pp`, 5/5 wins, $p=0.0258$) and recurring shifts (`+1.65 pp`, 5/5 wins, $p=0.0623$, reducing recurring forgetting `0.70% → 0.43%`), while offering no advantage (`-0.15 pp`, NS) on permanent one-way capture shift (`UNSW_official`). Conversely, removing proximal L2 regularization (`KeepReplay_NoProx`) changes Macro-F1 by less than `0.1 pp` (`-0.02` to `+0.09 pp`, all $p \ge 0.17$), proving that **proximal anchoring at $\lambda = 10^{-3}$ provides negligible marginal value once replay is active**.
- **Uncertainty-Stratified vs. Random Querying:** Uncertainty-stratified selection provides at most a modest, non-significant edge (`0.00` to `+0.54 pp`, $p \ge 0.055$) over uniform random querying at $B = 300$, though it reduces recurring forgetting (`0.43%` vs. `1.15%`).
- **Pseudo-Labeling Collapse:** High-confidence self-training (`ZeroLabel_PseudoLabel`, $\tau = 0.90$) loses on **5/5 seeds in every scenario**, catastrophically collapsing under covariate shift (`69.79% ± 24.36%`) due to confirmation bias on miscalibrated predictions—demonstrating why modest ground-truth querying remains essential.
- **Negative Finding on Static GA Feature Pruning:** Across all 8 scenarios (`10` seeds, Fig. 7b), GA-pruned `Static_DL_IID_GA_INT8` (`9` features on UNSW Full, `8` on UNSW Known, `30` on CICIDS) underperforms full-feature `Static_DL_IID_INT8` everywhere (`-0.16` to `-13.74 pp`, including `-6.45 pp` on CICIDS2017 and `-13.74 pp` on sudden covariate). Aggressive offline pruning removes redundant features that otherwise buffer classifiers against feature-specific covariate drift.

### E. Ablation 3: Controlled 100-Flow XAI Audit (LIME vs. KernelSHAP Divergence)

Table VII and Fig. 8 report our unconfounded XAI audit across 3 seeds on identical 100-flow post-drift evaluation panels and identical `ref_cal[:1000]` backgrounds.

**TABLE VII — Ablation 3: Controlled 100-Flow XAI Attribution Stability, Cross-Explainer Agreement, and Faithfulness (3 Seeds)**

| Scenario | Comparison | Spearman $\rho$ | Kendall $\tau$ | Centered Pearson $r$ | Top-10 Jaccard | Top-5 Del. Drop (Stat → Adap) | Runtime / 100 Flows |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `UNSW Official` | LIME (Static vs. Adapted) | `0.963 ± 0.007` | `0.857 ± 0.018` | `0.991 ± 0.009` | `0.778 ± 0.192` | `0.127 → 0.215` | `6.47 ± 0.89 s` |
| `UNSW Official` | SHAP (Static vs. Adapted) | `0.936 ± 0.017` | `0.810 ± 0.027` | `0.989 ± 0.003` | `0.768 ± 0.087` | `0.227 → 0.246` | `19.11 ± 1.34 s` |
| `UNSW Official` | **LIME vs. SHAP (Adapted)** | **`0.412 ± 0.206`** | **`0.309 ± 0.138`** | **`0.443 ± 0.084`** | **`0.470 ± 0.118`** | — | — |
| `UNSW Sudden` | LIME (Static vs. Adapted) | `0.953 ± 0.054` | `0.862 ± 0.086` | `0.992 ± 0.004` | `0.768 ± 0.087` | `0.198 → 0.291` | `11.58 ± 8.62 s` |
| `UNSW Sudden` | SHAP (Static vs. Adapted) | `0.910 ± 0.037` | `0.772 ± 0.051` | `0.961 ± 0.012` | `0.768 ± 0.087` | `0.212 → 0.299` | `23.38 ± 11.34 s` |
| `UNSW Sudden` | **LIME vs. SHAP (Adapted)** | **`0.384 ± 0.093`** | **`0.266 ± 0.075`** | **`0.500 ± 0.119`** | **`0.508 ± 0.137`** | — | — |

![XAI Stability, Disagreement, and Deletion Faithfulness](final_figures/fig08_xai_stability_and_faithfulness.png)
*Fig. 8. Controlled 100-flow XAI audit (3 seeds): (a) high within-explainer stability after adaptation contrasted with weak-to-moderate cross-explainer LIME-vs-SHAP agreement; (b) Top-5 feature deletion faithfulness improves after adaptation for both explainers.*

While adaptation preserves each explainer's internal feature-importance hierarchy ($\rho = 0.910\text{--}0.963$, centered on header/state signals `dttl`, `sttl`, `ct_state_ttl`, `swin`, `is_sm_ips_ports`) and strengthens Top-5 deletion faithfulness (`+0.019` to `+0.093` confidence drop), **LIME and KernelSHAP disagree markedly with one another** ($\rho = 0.384\text{--}0.412$, Top-10 Jaccard `0.470–0.508`), reflecting structural differences between LIME's discretized local linear perturbations and KernelSHAP's Shapley coalition averages. Moreover, explaining 100 flows requires `6.5–11.6 s` (LIME) or `19.1–23.4 s` (KernelSHAP), confirming that post-hoc XAI is strictly an **offline SOC audit workflow**, not an inline packet-path component.

### F. Isolated Nine-Component Latency Profile

Table VIII and Fig. 9 report isolated warm-up-stabilized latency measurements on Apple M1 Pro ARM64 (`20` warm-up runs; `30–200` timed trials).

**TABLE VIII — Isolated Nine-Component Latency Profile on Apple M1 Pro ARM64 (PyTorch 2.5.1 `qnnpack`)**

| Component | Trials | Mean (ms) | Median (ms) | SD (ms) | p95 (ms) | p99 (ms) | ms / Flow | Flows / s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1a. INT8 Inference (LSTM-only, $N=1,500$) | 30 | 10.58 | 7.99 | 8.61 | 19.60 | 42.51 | 0.0071 | 141,726 |
| 1c. INT8 Single-Flow Inference ($N=1$) | 200 | 0.40 | 0.36 | 0.10 | 0.57 | 0.84 | 0.3986 | 2,509 |
| 2. FP32 Representation Extraction ($N=1,500$) | 30 | 8.81 | 7.22 | 5.16 | 19.28 | 23.99 | 0.0059 | 170,356 |
| 3. KS Drift Monitoring (`42` features) | 30 | **74.40** | 74.41 | 0.97 | 75.65 | 76.83 | 0.0496 | 20,162 |
| 4. PSI Drift Monitoring (`42` features) | 30 | 15.90 | 15.82 | 0.41 | 16.57 | 16.85 | 0.0106 | 94,360 |
| 5. MMD Drift Monitoring ($m=300$) | 30 | 12.41 | 9.57 | 10.04 | 26.25 | 47.61 | 0.0083 | 120,845 |
| 6. Entropy Monitoring ($N=1,500$) | 30 | 0.04 | 0.03 | 0.02 | 0.08 | 0.09 | 0.00003 | 35,409,795 |
| **7. Complete Window Processing ($N=1,500$)** | 30 | **231.71** | 232.55 | 29.33 | 277.31 | 292.05 | **0.1545** | **6,474** |
| 8. Adaptation Fine-Tuning ($B=300$, 6 epochs) | 12 | 281.91 | 272.83 | 36.09 | 339.31 | 367.43 | — | — |
| 9a. Re-Quantization & Atomic Swap (INT8) | 12 | **6.62** | 6.61 | 1.04 | 8.15 | 8.43 | — | — |
| **9c. Total Adaptation + Atomic Swap** | 12 | **288.52** | 279.19 | 35.58 | 344.87 | 372.98 | — | — |

![Isolated Nine-Component Latency Breakdown](final_figures/fig09_latency_breakdown.png)
*Fig. 9. Isolated nine-component latency profile on Apple M1 Pro ARM64: (a) per-window processing (`231.7 ms` end-to-end, dominated by SciPy KS and thread contention); (b) single-flow classification (`0.40 ms`) versus background adaptation (`281.9 ms`) and atomic INT8 swap (`6.62 ms`).*

Isolated instrumentation uncovers a major systems insight: pure batched INT8 classification takes only `10.58 ms` (`0.0071 ms/flow`), and the arithmetic sum of isolated components (`1a + 2 + 3 + 4 + 5 + 6`) is `122.14 ms`. Yet end-to-end sequential window processing requires **`231.71 ms` (`0.1545 ms/flow`, `6,474 flows/s`)**—revealing `74.40 ms` from SciPy's per-feature KS loop plus `~109.6 ms` of OpenMP/GCD CPU thread-pool contention when PyTorch and SciPy alternate inside a single process. Running drift monitoring asynchronously on a dedicated telemetry thread (or replacing KS with PSI + Entropy for GBDT deployments) immediately decouples monitoring overhead from the `0.40 ms` single-flow alert path, while shadow fine-tuning (`281.91 ms`) incurs only **`6.62 ms`** of atomic model-swap latency.

---

## VIII. Discussion and Operational Guidance

Our v2 findings shift practical guidance for deploying drift-resilient lightweight NIDS in four concrete ways:

1. **Choose the Backbone by Deployment Constraint Along the Pareto Frontier:**
   - **Ultra-constrained footprint (`< 160 KB`) or minimal UNSW annotation budget (`300` labels on discrete/unseen shifts):** Deploy **`A-DL-IID` (`132.7–150.7 KB`)**. It delivers substantial recovery over static neural baselines, avoids `ADWIN`'s blind spot on pure unseen attacks, and keeps model swap latency to `6.62 ms`.
   - **Highest tabular Macro-F1 (`+2.9` to `+8.7 pp` higher on heterogeneous multi-day and capture shifts) with `170–410 KB` available:** Pair our exact same label-free Hybrid monitor and class-balanced replay buffer with **`Adaptive XGBoost` (`170.8–250.8 KB`)** or **`Adaptive LightGBM` (`379.3–408.4 KB`)**. Because GBDTs do not require FP32 embedding extraction for MMD, their inline inference (`0.005–0.011 ms/flow`) is also faster than quantized `DNN-BiLSTM`.
2. **Avoid Static Wrapper Feature Pruning Under Non-Stationary Traffic:** Offline GA pruning saved `~16–24 KB` (`132.7 → 116.2 KB`) but degraded Macro-F1 across all 8 scenarios by up to `-13.74 pp`. Keeping the full standardized feature vector is overwhelmingly preferable for shift resilience.
3. **Prioritize Class-Balanced Replay Over Regularization Complexity:** Unconfounded ablations prove that class-balanced replay delivers the stability benefit on covariate and recurring shifts, whereas proximal L2 regularization ($\lambda = 10^{-3}$) is redundant and uncertainty-stratified querying yields only marginal gains over random sampling at $B = 300$. Conversely, zero-label pseudo-labeling is operationally unsafe under distribution shift.
4. **Decouple Drift Monitoring and XAI From the Inline Packet Path:** Both windowed KS monitoring (`74.4 ms` + thread contention) and post-hoc XAI (`6.5–23.4 s / 100 flows`) belong on asynchronous monitoring/SOC threads, never inline with per-flow forwarding. Moreover, analysts must treat LIME and KernelSHAP rankings as complementary heuristic views rather than interchangeable ground truth given their low cross-explainer correlation ($\rho = 0.384\text{--}0.412$).

---

## IX. Limitations and Threats to Validity

To maintain strict scientific transparency, we explicitly document the scope boundaries and validity threats of this study:

1. **Absence of Native IoT-Protocol Benchmarks (External Validity):** Although motivated by lightweight edge/IoT NIDS literature [1]–[3], our v2 experiments evaluate **UNSW-NB15** and **CICIDS2017**—enterprise and general network-flow benchmarks. We do **not** claim comprehensive validation on native IoT protocol telemetry (e.g., MQTT, CoAP, Zigbee, or Modbus in `TON_IoT` or `Edge-IIoTset`). Extending our exact 5-way disjoint pipeline to native IoT captures is an essential next step.
2. **Absence of Physical Low-Power Edge Hardware Testing (External Validity):** All latency profiles (`0.40 ms` single-flow, `231.7 ms` full window, `288.5 ms` adaptation) were measured on an Apple M1 Pro ARM64 workstation CPU, **not** on a Raspberry Pi, Jetson Nano, or microcontroller-class gateway. Absolute latencies on `5 W` Cortex-A53/A72 hardware will scale higher and require direct hardware-in-the-loop benchmarking.
3. **Minority-Class and Multi-Class Detection Limitations (Construct Validity):** Our frozen v2 benchmark evaluates binary intrusion detection (`Benign` vs. `Attack`), where rare/distinct attack families already expose high FNR (`52.2–55.0%` on CICIDS2017 `Thu_WebAttacks`; `74.4–100%` on `Fri_PortScan`). Multi-class 10-family minority-attack tracking (`Worms`, `Shellcode`, `Backdoor`, `Analysis`) was not re-executed under v2's 5-way disjoint splits and adaptive GBDT baselines and remains an explicit limitation.
4. **Immediate Oracle Labeling Assumption (Ecological Validity):** Upon alarm, queried labels ($B = 300$) are assumed to arrive accurately before the next window begins. Real SOC workflows experience verification lag and analyst label noise; robustness under delayed or noisy feedback requires dedicated evaluation.
5. **Adversarial and Slow-Drip Drift Evasion:** Our stationary-calibrated thresholds target natural and benign/malicious distribution shifts, not adaptive adversaries intentionally throttling shift velocity below detection thresholds to poison the monitor or evade alarms.
6. **Dataset Artifacts and Seed-42 GA Mask Reuse (Internal Validity):** While our global `sample_id` verification guarantees zero record-level overlap across all 5 splits and all stream windows (`100 / 100` certificates), public UNSW-NB15 and CICIDS2017 CSVs contain inherent duplicate feature rows and known flow-extraction quirks [39], [41]. Additionally, GA feature masks for the `Static_DL_IID_GA_INT8` baseline were selected on seed 42's isolated `train`/`val` splits and reused across seeds 100–909; because `Static_DL_IID_GA_INT8` consistently underperforms all full-feature baselines, this cannot inflate any proposed-method result.

---

## X. Conclusion

This paper presented a **model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework** for lightweight network intrusion detection, rigorously evaluated across `1,287` programmatically verified zero-leakage runs on UNSW-NB15 and CICIDS2017. By correcting subtle cooldown, calibration, baseline-fairness, and split-leakage defects, our empirical evidence establishes a transparent, reviewer-defensible picture: rather than any single model dominating universally, the proposed stationary-calibrated hybrid monitor and class-balanced replay loop generalizes cleanly across both quantized neural (`A-DL-IID`, `132.7–150.7 KB`) and gradient-boosted tree (`Adaptive XGBoost`, `170.8–250.8 KB`; `Adaptive LightGBM`, `379.3–408.4 KB`) backbones—delivering `0.0%` stationary false alarms, eliminating individual drift-detector blind spots, and defining an actionable **model-size versus annotation-budget versus Macro-F1 Pareto frontier**. Equally important, our unconfounded ablations establish clear negative design lessons regarding static GA feature pruning, zero-label pseudo-labeling, proximal L2 regularization, and LIME-vs-SHAP disagreement. Future work will extend this leakage-free framework to native IoT protocol datasets, physical low-power ARM gateway hardware, multi-class minority-attack tracking, and delayed/noisy SOC labeling regimes.

---

## XI. References

[1] A. Khan, M. A. Hussain, and F. Anwer, "A Hybrid Lightweight Deep Learning-Based Intrusion Detection Approach in IoT Utilizing Feature Selection & Explainable Artificial Intelligence," *IEEE Access*, vol. 13, pp. 192451–192466, 2025. DOI: `10.1109/access.2025.3630753`.

[2] Z. Wang, H. Chen, S. Yang, X. Y. Luo, D. Li, and J. Wang, "A lightweight intrusion detection method for IoT based on deep learning and dynamic quantization," *PeerJ Computer Science*, vol. 9, e1569, 2023. DOI: `10.7717/peerj-cs.1569`.

[3] S. F. Misrak and H. M. Melaku, "Lightweight intrusion detection system for IoT with improved feature engineering and advanced dynamic quantization," *Discover Internet of Things*, 2025. DOI: `10.1007/s43926-025-00203-8`.

[4] M. Jouhari and M. Guizani, "Lightweight CNN-BiLSTM based Intrusion Detection Systems for Resource-Constrained IoT Devices," in *Proc. IEEE IWCMC*, 2024. DOI: `10.1109/iwcmc61514.2024.10592352`.

[5] M. Jouhari, H. Benaddi, and K. Ibrahimi, "Efficient Intrusion Detection: Combining X2 Feature Selection with CNN-BiLSTM on the UNSW-NB15 Dataset," in *Proc. IEEE WINCOM*, 2024. DOI: `10.1109/wincom62286.2024.10658099`.

[6] S. Sadhwani, M. A. H. Khan, R. Muthalagu, P. M. Pawar, and K. Suresh, "A hybrid BiLSTM-CNN approach for intrusion detection for IoT applications," *Scientific Reports*, 2025. DOI: `10.1038/s41598-025-29079-y`.

[7] C. Zhang, J. Li, N. Wang, and D. Zhang, "Research on Intrusion Detection Method Based on Transformer and CNN-BiLSTM in Internet of Things," *Sensors*, vol. 25, no. 9, p. 2725, 2025. DOI: `10.3390/s25092725`.

[8] X.-H. Nguyen, X.-D. Nguyen, H.-H. Huynh, and K.-H. Le, "Realguard: A Lightweight Network Intrusion Detection System for IoT Gateways," *Sensors*, vol. 22, no. 2, p. 432, 2022. DOI: `10.3390/s22020432`.

[9] M. Fatima, O. M. H. Rehman, I. M. H. Rahman, A. Ajmal, and S. J. Park, "Towards Ensemble Feature Selection for Lightweight Intrusion Detection in Resource-Constrained IoT Devices," *Future Internet*, vol. 16, no. 10, p. 368, 2024. DOI: `10.3390/fi16100368`.

[10] H. Benaddi, M. Jouhari, N. Laamech, A. Motii, and K. Ibrahimi, "Lightweight Intrusion Detection in IoT via SHAP-Guided Feature Pruning and Knowledge-Distilled Kronecker Networks," in *Proc. IEEE CommNet*, 2025. DOI: `10.1109/commnet68224.2025.11288887`.

[11] M. Udurume, V. Shakhov, and I. Koo, "Enhancing IoT network security with explainable deep learning-based intrusion detection systems," *Scientific Reports*, 2026. DOI: `10.1038/s41598-025-34334-3`.

[12] I. Ullah and Q. H. Mahmoud, "Design and Development of a Deep Learning-Based Model for Anomaly Detection in IoT Networks," *IEEE Access*, vol. 9, pp. 103906–103926, 2021. DOI: `10.1109/access.2021.3094024`.

[13] I. Ullah and Q. H. Mahmoud, "Design and Development of RNN Anomaly Detection Model for IoT Networks," *IEEE Access*, vol. 10, pp. 62722–62750, 2022. DOI: `10.1109/access.2022.3176317`.

[14] S. A. Bakhsh *et al.*, "Enhancing IoT network security through deep learning-powered Intrusion Detection System," *Internet of Things*, vol. 24, p. 100936, 2023. DOI: `10.1016/j.iot.2023.100936`.

[15] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Computing Surveys*, vol. 46, no. 4, pp. 1–37, 2014. DOI: `10.1145/2523813`.

[16] J. Lu, A. Liu, F. Dong, F. Gu, J. Gama, and G. Zhang, "Learning under Concept Drift: A Review," *IEEE Transactions on Knowledge and Data Engineering*, vol. 31, no. 12, pp. 2346–2363, 2019. DOI: `10.1109/tkde.2018.2876857`.

[17] A. Bifet and R. Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing," in *Proc. SIAM Int. Conf. Data Mining (SDM)*, 2007, pp. 443–448. DOI: `10.1137/1.9781611972771.42`.

[18] Y. Mirsky, T. Doitshman, Y. Elovici, and A. Shabtai, "Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection," in *Proc. NDSS*, 2018. DOI: `10.14722/ndss.2018.23204`.

[19] S. C. H. Hoi, D. Sahoo, J. Lu, and P. Zhao, "Online learning: A comprehensive survey," *Neurocomputing*, vol. 459, pp. 249–289, 2021. DOI: `10.1016/j.neucom.2021.04.112`.

[20] S. Agrahari and A. K. Singh, "Concept Drift Detection in Data Stream Mining: A literature review," *J. King Saud Univ. - Comput. Inf. Sci.*, vol. 34, no. 10, pp. 9523–9540, 2022. DOI: `10.1016/j.jksuci.2021.11.006`.

[21] A. Liu, J. Lu, and G. Zhang, "Concept Drift Detection via Equal Intensity k-Means Space Partitioning," *IEEE Transactions on Cybernetics*, vol. 51, no. 6, pp. 3198–3211, 2021. DOI: `10.1109/tcyb.2020.2983962`.

[22] D. Lukats, O. Zielinski, A. Hahn, and F. T. Stahl, "A benchmark and survey of fully unsupervised concept drift detectors on real-world data streams," *Int. J. Data Science and Analytics*, 2024. DOI: `10.1007/s41060-024-00620-y`.

[23] M. Masana *et al.*, "Class-Incremental Learning: Survey and Performance Evaluation on Image Classification," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 45, no. 5, pp. 5513–5533, 2023. DOI: `10.1109/tpami.2022.3213473`.

[24] X. Zhang *et al.*, "AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection," in *Proc. IEEE INFOCOM*, 2024. DOI: `10.1109/infocom52122.2024.10621346`.

[25] S. Yang *et al.*, "ReCDA: Concept Drift Adaptation with Representation Enhancement for Network Intrusion Detection," in *Proc. ACM SIGKDD (KDD)*, 2024. DOI: `10.1145/3637528.3672007`.

[26] M. Soltani, K. Khajavi, M. J. Siavoshani, and A. H. Jahangir, "A multi-agent adaptive deep learning framework for online intrusion detection," *Cybersecurity*, vol. 7, no. 1, 2024. DOI: `10.1186/s42400-023-00199-0`.

[27] R. Chu, P. Jin, H. Qiao, and Q. Feng, "Intrusion detection in the IoT data streams using concept drift localization," *AIMS Mathematics*, vol. 9, no. 1, 2024. DOI: `10.3934/math.2024076`.

[28] C. Guo, X. Li, J. Cheng, S. Yang, and H. Gong, "Continual Learning for Intrusion Detection Under Evolving Network Threats," *Future Internet*, vol. 17, no. 10, p. 456, 2025. DOI: `10.3390/fi17100456`.

[29] M. Al Rawajbeh, M. A. Jayanthi, L. K. Ramasamy, and F. Khan, "Trustworthy Adaptive AI for Real-Time Intrusion Detection in Industrial IoT Security," *IoT*, vol. 6, no. 3, p. 53, 2025. DOI: `10.3390/iot6030053`.

[30] M. Komarchesqui *et al.*, "A Comprehensive Survey on Concept-Drift-Resilient Network Intrusion Detection Systems," *IEEE Access*, 2026. DOI: `10.1109/access.2026.3691262`.

[31] Z. Li, S. Wu, and X. Tong, "Concept-Drift-Aware Continuous Learning for Zero-Touch Network Intrusion Detection," *IEEE Access*, 2026. DOI: `10.1109/access.2026.3759121`.

[32] S. Saidane, F. Telch, K. Shahin, and F. Granelli, "DRIFT-CL: A Continual Learning Framework with Advanced Drift Detection for Intrusion Detection in Evolving Networks," in *Proc. IEEE WCNC*, 2026. DOI: `10.1109/wcnc65185.2026.11555139`.

[33] Z. Fei, Y. Wang, and C. Fei, "GDD-MKA: Gated Drift Detection and Multi-Layer Knowledge Alignment for Continual Intrusion Detection," in *Proc. IEEE SMC*, 2026. DOI: `10.1109/smc63593.2026.11788619`.

[34] O. O. Oladipupo, A. P. Ijeh, and K. Okokpujie, "A Lightweight LoRA-Adapted GRU Autoencoder with Directional Drift Detection for Encrypted IoT Anomaly Detection," *Computation*, vol. 14, no. 10, p. 255, 2026. DOI: `10.3390/computation14100255`.

[35] B. Xu *et al.*, "A Coordinated Continual Intrusion Detection Approach with Feature-Space MMD Drift Detection and Gradient-Matching Coresets," *Mathematics*, vol. 14, no. 14, p. 2595, 2026. DOI: `10.3390/math14142595`.

[36] M. T. Ribeiro, S. Singh, and C. Guestrin, ""Why Should I Trust You?": Explaining the Predictions of Any Classifier," in *Proc. ACM SIGKDD (KDD)*, 2016, pp. 1135–1144. DOI: `10.1145/2939672.2939778`.

[37] D. Gaspar, P. V. S. Silva, and C. Silva, "Explainable AI for Intrusion Detection Systems: LIME and SHAP Applicability on Multi-Layer Perceptron," *IEEE Access*, vol. 12, pp. 30164–30175, 2024. DOI: `10.1109/access.2024.3368377`.

[38] S. Neupane *et al.*, "Explainable Intrusion Detection Systems (X-IDS): A Survey of Current Methods, Challenges, and Opportunities," *IEEE Access*, vol. 10, pp. 112392–112415, 2022. DOI: `10.1109/access.2022.3216617`.

[39] D. Chou and M. Jiang, "A Survey on Data-driven Network Intrusion Detection," *ACM Computing Surveys*, vol. 54, no. 9, pp. 1–36, 2021. DOI: `10.1145/3472753`.

[40] N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," in *Proc. MilCIS*, 2015, pp. 1–6. DOI: `10.1109/milcis.2015.7348942`.

[41] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," in *Proc. ICISSP*, 2018, pp. 108–116. DOI: `10.5220/0006639801080116`.

[42] M. A. Al-Garadi *et al.*, "A Survey of Machine and Deep Learning Methods for Internet of Things (IoT) Security," *IEEE Communications Surveys & Tutorials*, vol. 22, no. 3, pp. 1646–1685, 2020. DOI: `10.1109/comst.2020.2988293`.

[43] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. ACM SIGKDD (KDD)*, 2016, pp. 785–794. DOI: `10.1145/2939672.2939785`.

[44] G. Ke *et al.*, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017. DOI: `10.5555/3294996.3295074`.

[45] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017. DOI: `10.48550/arXiv.1705.07874`.

[46] A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, and A. Smola, "A Kernel Two-Sample Test," *Journal of Machine Learning Research (JMLR)*, vol. 13, pp. 723–773, 2012. DOI: `10.5555/2503308.2188410`.

[47] A. Bifet and R. Gavaldà, "Adaptive Learning from Evolving Data Streams," in *Advances in Intelligent Data Analysis VIII (IDA)*, LNCS vol. 5772, pp. 249–260, 2009. DOI: `10.1007/978-3-642-03915-7_22`.

[48] J. Montiel *et al.*, "River: machine learning for streaming data in Python," *Journal of Machine Learning Research (JMLR)*, vol. 22, no. 110, pp. 1–8, 2021.

[49] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[50] Y. Benjamini and Y. Hochberg, "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing," *Journal of the Royal Statistical Society: Series B*, vol. 57, no. 1, pp. 289–300, 1995. DOI: `10.1111/j.2517-6161.1995.tb02031.x`.
