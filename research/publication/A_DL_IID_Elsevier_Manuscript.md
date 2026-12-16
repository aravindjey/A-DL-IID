# A model-agnostic framework for drift detection and selective adaptation in lightweight network intrusion detection systems

[Author 1 Full Name]<sup>a,*</sup>, [Author 2 Full Name]<sup>a</sup>, [Author 3 Full Name]<sup>a</sup>  
*<sup>a</sup> [Department, Institution, City, Postal Code, Country]*  
* Corresponding author. E-mail addresses: [author1@institution.edu] ([Author 1]), [author2@institution.edu] ([Author 2]). ORCID: [0000-0000-0000-0000].

## Abstract

Lightweight network intrusion detection systems (NIDS) increasingly rely on quantized neural models or compact tree ensembles to fit within tight gateway memory and latency budgets. When deployed as static models, however, these detectors lose accuracy as network traffic shifts across capture sessions, daily workloads, and newly emerging attack families. Security operations centers also rarely receive immediate ground-truth labels on live streams, limiting classical error-driven drift detectors. This study presents a model-agnostic, label-free drift-monitoring and selective-adaptation framework that separates shift detection and continual updating from the underlying classifier. The monitor combines stationary-calibrated input statistics (top-k Kolmogorov–Smirnov distance and Population Stability Index), unbiased RBF-kernel Maximum Mean Discrepancy on neural embeddings where available, and output predictive entropy inside a cooldown-gated trigger. Once drift is confirmed, the system requests a bounded label budget (B = 300 flows per alarm) and updates the classifier using a class-balanced experience-replay buffer. Across 1,287 prequential runs on UNSW-NB15 and CICIDS2017 under verified five-way disjoint splits (100/100 zero-overlap certificates), our results define an explicit size, label-budget, and accuracy Pareto frontier. An INT8 DNN-BiLSTM backbone (A-DL-IID, 132.7–150.7 KB) beats static neural baselines on all 10 seeds across seven drift regimes (+1.50 to +32.42 percentage points), maintains 0.0% stationary false alarms, and matches or leads all competitors on unseen attacks (94.81%). Under the same monitor and replay loop, Adaptive XGBoost (170.8–250.8 KB) and Adaptive LightGBM (379.3–408.4 KB) outperform A-DL-IID on heterogeneous multi-day and official capture shifts (+7.63 to +8.66 points on CICIDS2017; +2.91 to +2.93 on UNSW official). Unconfounded ablations verify detector complementarity and expose negative effects from offline genetic-algorithm pruning, zero-label pseudo-labeling, redundant L2 anchoring, and LIME-versus-KernelSHAP disagreement.

**Keywords:** Concept drift; Network intrusion detection; Lightweight machine learning; Dynamic quantization; Label-free drift detection; Experience replay; Explainable artificial intelligence


## 1. Introduction

Enterprise, campus, and edge networks carry an expanding mix of traffic from workstations, cloud microservices, and resource-constrained connected devices [1,12,42]. Signature-based intrusion detection remains dependable against known exploits, yet it struggles to keep up with polymorphic malware, novel reconnaissance scans, and changing service topologies. Machine learning (ML) and deep learning (DL) network intrusion detection systems (NIDS) have therefore become a common layer of defence for flagging malicious traffic from packet- and flow-level telemetry.

Because edge routers and gateway appliances operate under strict memory and latency ceilings, recent work has focused heavily on compact classifiers. Representative designs include quantized hybrid deep neural network and bidirectional long short-term memory (DNN-BiLSTM) models [1–3], lightweight convolutional-recurrent networks [4–6], compact gateway neural detectors [8], and pruned or distilled architectures [10,11]. One widely cited example is DL-IID by Khan et al. [1], which pairs wrapper genetic-algorithm (GA) feature selection with a compact DNN-BiLSTM, post-training INT8 dynamic quantization (roughly 108–151 KB), and Local Interpretable Model-Agnostic Explanations (LIME) [36]. Together with systems such as Kitsune [18] and Realguard [8], these models reach high accuracy on static offline splits. Yet almost all of them rely on a fragile operational assumption: that network traffic remains statistically stationary after training.

In production networks, traffic stationarity rarely holds for more than a few days [15,16,30,31]. Software patches, shifting workloads, routing changes, and newly released attack tools continually alter both the input feature distribution P<sub>t</sub>(X) (virtual or covariate drift) and the conditional threat boundary P<sub>t</sub>(Y | X) (real concept drift). When a compact model trained offline stays frozen under such changes, detection quality degrades quietly. In our streaming benchmarks, a static INT8 DNN-BiLSTM loses between 4.7 and 18.7 percentage points (pp) of Macro-F1 across UNSW-NB15 drift regimes and falls to 48.46% on chronological CICIDS2017 traffic. Static gradient-boosted decision trees (GBDTs) lose up to 22.9 pp under the same conditions.

Closing this gap requires resolving several coupled deployment constraints that prior work often treats in isolation. Classical streaming monitors such as Adaptive Windowing (ADWIN) [17] and Hoeffding Adaptive Trees (HAT) [47] expect immediate, continuous ground-truth error feedback [19,20,31]. In real SOC operations, analyst labelling is costly and delayed [30]. Meanwhile, empirical surveys of unsupervised drift detectors show that no single label-free statistic catches every kind of shift [22]. Marginal tests such as Kolmogorov–Smirnov (KS) [27] or Population Stability Index (PSI) can miss subtle joint capture shifts, whereas output-confidence signals fail when a miscalibrated model remains overconfident on unfamiliar flows.

Recent continual-learning NIDS have made progress through contrastive autoencoders (AOC-IDS [24]), representation alignment (ReCDA [25]), multi-agent online deep learning [26], gated virtual-versus-real filtering (GDD-MKA [33]), LoRA-adapted recurrent autoencoders [34], and replay-based neural frameworks (DRIFT-CL [32], Guo et al. [28]). However, these studies tie adaptation tightly to one neural architecture and seldom test equivalently adapted tabular tree ensembles [43,44] under the same budgets. Evaluation leakage across calibration buffers, replay pools, and test streams also remains a documented concern [30,39]. In addition, lightweight IDS papers rarely isolate end-to-end window-monitoring latency, CPU thread contention, and re-quantization swap time, or check quantitatively whether post-hoc LIME [36] and KernelSHAP [45] explanations stay faithful and mutually consistent after updates [29,37,38].

To address these open gaps, this study investigates three interrelated research questions:

> **RQ1:** *Can a stationary-calibrated, label-free hybrid drift monitor paired with bounded experience-replay adaptation generalize across heterogeneous lightweight NIDS backbones (quantized DNN-BiLSTM, XGBoost, and LightGBM) without causing stationary false alarms?*

> **RQ2:** *How do quantized neural networks and equivalently adapted gradient-boosted trees compare along the three-way Pareto frontier of serialized model footprint, annotation budget, and post-drift Macro-F1 across natural, unseen-attack, and covariate shift regimes?*

> **RQ3:** *Which individual design choices (detector statistics, experience replay, proximal regularization, wrapper GA pruning, zero-label self-training, and offline XAI explainers) actually drive robustness and faithfulness, and where do systems bottlenecks arise?*

We answer these questions through a model-agnostic drift-monitoring and selective-adaptation framework audited across 1,287 zero-leakage prequential runs on UNSW-NB15 and CICIDS2017. Rather than claiming a single universal winner, the study contributes on three fronts. Methodologically, we formalize a stationary-calibrated, cooldown-gated hybrid monitor combining input-space (KS, PSI), representation-space (unbiased RBF-kernel MMD<sup>2</sup>), and output-space (predictive entropy) signals with bounded uncertainty-stratified querying (B = 300) and class-balanced replay behind a uniform classifier interface.

Analytically, 960 comparative runs and 320 unconfounded ablations establish that hybrid monitoring removes single-detector blind spots at 0.0% stationary false alarms. They also map a clear size, label-budget, and accuracy Pareto frontier separating A-DL-IID (132.7–150.7 KB) from Adaptive XGBoost (170.8–250.8 KB) and Adaptive LightGBM (379.3–408.4 KB), while exposing negative lessons around offline GA pruning, zero-label pseudo-labeling, redundant proximal L2 anchoring, and LIME-versus-KernelSHAP rank disagreement. From a systems perspective, we provide a programmatically verified five-way disjoint splitting harness (100/100 zero-overlap certificates) and an isolated nine-component ARM64 latency profile pinpointing SciPy KS loops and CPU thread contention as the main window-level costs.

The remainder of this paper is organized as follows. Section 2 reviews the related literature and details the datasets, drift regimes, five-way zero-leakage partitioning, mathematical formulation, and statistical protocol. Section 3 presents the comparative performance, Pareto frontier, natural-shift and diagnostic analyses, unconfounded ablations, explainability audits, and latency profile. Section 4 interprets these results, outlines practical deployment trade-offs, and bounds study limitations. Section 5 concludes the paper.


## 2. Materials and methods


### 2.1. Related literature, study design, and data sources

Prior work relevant to this study falls into three lines of research, summarized in Table 1 alongside our proposed framework. In lightweight NIDS, early systems such as Kitsune [18] and Realguard [8] showed that compact autoencoders and feedforward networks can inspect traffic at millisecond speeds. Later studies combined convolutional and recurrent layers (CNN-BiLSTM, DNN-BiLSTM, GRU) with post-training INT8 quantization or distillation [1–7,10–14]. Even so, these compact detectors assume stationary traffic after deployment and seldom test whether offline wrapper feature selection survives distribution shift [5,9].

In streaming drift adaptation, foundational surveys by Gama et al. [15] and Lu et al. [16] defined virtual versus real drift and strict prequential testing. Supervised monitors such as ADWIN [17] and HAT [47] have recently been evaluated inside leak-free River streaming benchmarks [31,48]. To lower label costs, unsupervised monitors using Equal-Intensity k-Means [21], KS ensembles [27], and Gaussian-kernel MMD [35,46] have emerged alongside continual neural NIDS including AOC-IDS [24], ReCDA [25], GDD-MKA [33], LoRA-GRU [34], DRIFT-CL [32], and Guo et al. [28], reinforcing the practical value of experience replay [23]. In explainable NIDS, LIME [36] and SHAP [45] are widely recommended for SOC alert triage [29,37,38], yet controlled audits of post-adaptation faithfulness and cross-explainer consistency on identical drifted flows remain uncommon.

We adopt a strictly prequential (test-then-detect-then-adapt) streaming evaluation protocol [15] on two widely used public benchmarks: UNSW-NB15 [40] and CICIDS2017 [41]. UNSW-NB15 was captured at the Cyber Range Lab of the Australian Centre for Cyber Security using IXIA PerfectStorm and Argus/Bro-IDS extractors. Its official split provides a 175,341-flow training capture (68.06% attack across nine families: Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, and Worms) and an 82,332-flow official testing capture (55.06% attack) with genuine inter-capture shift.

CICIDS2017 was collected at the Canadian Institute for Cybersecurity over five consecutive working days using CICFlowMeter. We preserve strict chronological order across Tuesday (benign traffic plus FTP and SSH brute-force), Wednesday (DoS and Heartbleed), Thursday morning (WebAttacks), Friday afternoon DDoS, and Friday afternoon PortScan. Both benchmarks are public, anonymized network-flow datasets with no human-subject records, so institutional review board approval was not needed. We also bound our external claims explicitly to enterprise and general TCP/UDP tabular benchmarks rather than native IoT protocols such as MQTT, CoAP, Zigbee, or Modbus.


### 2.2. Features, target definitions, and cleanly separated drift scenarios

Each flow record x<sub>w,i</sub> ∈ R<sup>d</sup> carries a binary intrusion label y<sub>w,i</sub> ∈ {0, 1}, where 0 marks Benign traffic and 1 marks Attack traffic. After removing identifier and target-leakage columns, UNSW-NB15 retains d = 42 standardized flow attributes: three categorical protocol, service, and state fields plus 39 numeric duration, volume, TTL, TCP handshake, jitter, HTTP/FTP, and connection-history features. CICIDS2017 retains d = 78 numeric flow features covering destination port, duration, bidirectional packet counts and length statistics, inter-arrival times, TCP flags, subflow and bulk transfers, initial window sizes, and active/idle timings. Table 2 consolidates all abbreviations and mathematical symbols used in this study.

To avoid mixing unseen-attack emergence with capture shifts or synthetic feature noise, we evaluate eight separate streaming scenarios. Three regimes test baseline stability and natural shifts. UNSW Stationary draws 18 non-overlapping in-distribution windows (1,500 flows each) from the isolated stream pool to check baseline accuracy and stationary false alarms. UNSW Official Shift streams six in-distribution windows (w = 0..5) from the training capture followed by 12 windows (w = 6..17) sampled without replacement from the official testing capture. CICIDS2017 Natural Multi-Day initializes strictly on Tuesday plus the first 70% of Wednesday (76,499 flows) and then streams 15 chronological windows of 2,000 flows across late Wednesday (w = 0..2), Thursday WebAttacks (w = 3..6), Friday DDoS (w = 7..10), and Friday PortScan (w = 11..14).

Five additional UNSW-NB15 scenarios isolate specific drift mechanisms. UNSW Pure Unseen Attacks trains strictly on Normal traffic plus three known attack families (Generic, Exploits, and Fuzzers; 147,577 flows) and introduces six held-out unseen families (DoS, Reconnaissance, Analysis, Backdoor, Shellcode, and Worms; 27,764 flows) from the same capture at w = 6 with zero covariate shift. UNSW Unseen + Covariate combines that exact unseen-attack split with a 0.55-intensity covariate perturbation at w = 6. UNSW Sudden Covariate injects an abrupt feature location and scale shift at w = 6. UNSW Gradual Covariate keeps perturbation strictly at zero for pre-drift windows (w < 6) before ramping smoothly along a raised-cosine schedule across w = 6..12. Finally, UNSW Recurring Regime alternates feature regimes A → B → A → B every four windows to measure backward forgetting.


### 2.3. Data preprocessing and five-way disjoint partitioning

Every raw flow record receives a globally unique 64-bit identifier before any split occurs. Automated schema checks confirm that leaky metadata and target fields (row IDs, binary labels, attack family names, Flow IDs, IP addresses, and timestamps) are stripped prior to preprocessing. In CICIDS2017, infinite and missing flow-rate entries are imputed using finite medians computed strictly on the training partition. In UNSW-NB15, categorical protocol, service, and state columns are ordinal-encoded with explicit fallback handling for unseen tokens. All numeric features are standardized to zero mean and unit variance using a preprocessor fitted strictly on the training split, and every downstream split reuses those frozen parameters.

A common pitfall in streaming IDS studies is unintended overlap among calibration sets, replay buffers, and evaluation streams [30,39]. We prevent this programmatically by dividing each training capture into five strictly disjoint stratified partitions: training (60% UNSW / 70% CICIDS initialization), validation for early stopping only (10% / 14%), unlabeled drift calibration (5% / 8%), initial replay seeding (5% / 8%), and the evaluation stream pool (20% UNSW; strictly future chronological days for CICIDS2017). Runtime assertions check for empty pairwise intersections across all five partitions and zero duplicate flow identifiers across stream windows, writing auditable certificates for all 100 partition-stream combinations (Table 5).


### 2.4. Drift detection and selective adaptation framework

Let {W<sub>w</sub>}<sub>w=0..W-1</sub> denote a stream of non-overlapping unlabeled flow windows W<sub>w</sub> = {x<sub>w,i</sub>}<sub>i=1..Nw</sub> whose true labels y<sub>w,i</sub> remain hidden during inference and drift monitoring. Fig. 1 outlines the system workflow, and Algorithm 1 formalizes the full prequential loop. The framework separates drift monitoring and replay adaptation from the classifier f<sub>θw</sub>: R<sup>d</sup> → Δ<sup>1</sup> through three compact interface calls. Probability prediction returns class scores P<sub>w</sub> ∈ [0, 1]<sup>Nw×2</sup>. Optional embedding extraction returns penultimate neural features Z<sub>w</sub> ∈ R<sup>Nw×h</sup> and is skipped for trees. Finally, an update call refreshes the classifier from a mixed batch of queried and replayed flows.

We instantiate three lightweight NIDS backbones behind this shared interface. A-DL-IID retains the compact DNN-BiLSTM layout of Khan et al. [1], detailed layer by layer in Table 3 (80,578 parameters on UNSW-NB15; 85,186 on CICIDS2017). We correct its output layer to emit raw logits during cross-entropy training rather than applying a second softmax, and compress its bidirectional LSTM layer via PyTorch post-training dynamic INT8 quantization (132.7–150.7 KB serialized). Adaptive XGBoost [43] (150 trees, maximum depth 6, learning rate 0.1; 170.8–250.8 KB) and Adaptive LightGBM [44] (150 trees, maximum depth 8, learning rate 0.1; 379.3–408.4 KB) run under the exact same label-free monitor, cooldown gate, and class-balanced replay reservoir.

On each incoming window w, the active deployed model scores all flows first before any drift check runs. The monitor then computes up to four complementary label-free shift statistics against the reference state R<sub>w</sub>. In input space, Eq. (1) averages the two-sample Kolmogorov–Smirnov distance D<sub>KS</sub><sup>(j)</sup> = sup<sub>x</sub> |F<sub>ref,j</sub>(x) − F<sub>w,j</sub>(x)| over the top k = min(5, d) most-shifted features:

> s<sub>KS</sub>(w)  =  (1 / k) · Σ<sub>r=1..k</sub>  D<sub>KS</sub><sup>((r))</sup>   (1)

To capture distributional mass shifts across bins, Eq. (2) computes per-feature Population Stability Index over reference decile edges with Laplace smoothing ε = 10<sup>-6</sup> and averages the top k values:

> PSI<sub>j</sub>  =  Σ<sub>b=1..10</sub> (q<sub>w,j,b</sub> − p<sub>ref,j,b</sub>) · ln((q<sub>w,j,b</sub> + ε) / (p<sub>ref,j,b</sub> + ε)),     s<sub>PSI</sub>(w)  =  (1 / k) · Σ<sub>r=1..k</sub> PSI<sub>((r))</sub>   (2)

Whenever the backbone exposes latent embeddings, Eq. (3) subsamples m = 300 reference vectors Z<sub>ref</sub> and incoming vectors Z<sub>w</sub> to compute the unbiased Gaussian-kernel Maximum Mean Discrepancy [46] with median-heuristic bandwidth σ:

> s<sub>MMD</sub>(w)  =  MMD<sup>2</sup><sub>u</sub>(Z<sub>ref</sub>, Z<sub>w</sub>)  =  [1 / (m(m−1))] Σ<sub>i≠j</sub> k<sub>σ</sub>(z<sub>i</sub>, z<sub>j</sub>)  +  [1 / (m(m−1))] Σ<sub>i≠j</sub> k<sub>σ</sub>(z'<sub>i</sub>, z'<sub>j</sub>)  −  (2 / m<sup>2</sup>) Σ<sub>i,j</sub> k<sub>σ</sub>(z<sub>i</sub>, z'<sub>j</sub>)   (3)

In output space, Eq. (4) tracks decision-boundary ambiguity using mean Shannon predictive entropy H̄<sub>w</sub> = −(1/N<sub>w</sub>) Σ<sub>i</sub> Σ<sub>c</sub> p<sub>w,i,c</sub> ln(p<sub>w,i,c</sub> + ε) standardized against the reference entropy mean μ<sub>H</sub> and spread σ<sub>H</sub>:

> s<sub>Ent</sub>(w)  =  | H̄<sub>w</sub> − μ<sub>H</sub> |  /  (σ<sub>H</sub> + 10<sup>-4</sup>)   (4)

To keep false alarms low across datasets without manual retuning, we bootstrap B<sub>cal</sub> = 20 disjoint stationary sub-windows from the unlabeled calibration split before deployment. From these sub-windows, we estimate the stationary mean μ<sub>m</sub><sup>cal</sup> and standard deviation σ<sub>m</sub><sup>cal</sup> for each active signal m ∈ A, apply conservative safety floors τ<sub>m</sub><sup>min</sup> (Table 4), and fuse the normalized excursions via maximum pooling in Eq. (5):

> τ<sub>m</sub>  =  max( τ<sub>m</sub><sup>min</sup>,  μ<sub>m</sub><sup>cal</sup> + κ · σ<sub>m</sub><sup>cal</sup> ),        S<sub>w</sub>  =  max<sub>m ∈ A</sub> ( s<sub>m</sub>(w) / τ<sub>m</sub> )   (5)

Here A = {KS, PSI, MMD, Ent} for neural backbones and A = {KS, PSI, Ent} for tree backbones. An adaptation alarm fires only when S<sub>w</sub> > 1.0 and the elapsed window count since the prior update satisfies c<sub>w</sub> > L<sub>cd</sub> (with L<sub>cd</sub> = 1 guaranteeing at least one non-adapting cooldown window between updates).

When an alarm triggers, the system queries oracle labels for a bounded budget of B = 300 flows. Selection follows an uncertainty-stratified rule: 70% of queries pick the highest predictive-entropy flows near the decision boundary, while 30% sample uniformly across the window for broad coverage. Newly labelled flows enter a fixed-capacity class-balanced reservoir M (M = 4,000, split equally between Benign and Attack classes). For each update, ⌊r·B⌋ = 450 replay flows (r = 1.5) are combined with the queried batch Q<sub>w</sub> to form U<sub>w</sub> = Q<sub>w</sub> ∪ M<sub>batch</sub>. For A-DL-IID, an FP32 shadow copy is fine-tuned for 6 epochs (Adam, η = 5 × 10<sup>-4</sup>, batch size 64) using the cross-entropy and optional proximal L2 objective in Eq. (6):

> L<sub>adapt</sub>(θ; U<sub>w</sub>)  =  (1 / |U<sub>w</sub>|) Σ<sub>(x,y) ∈ U_w</sub> CE(f<sub>θ</sub>(x), y)  +  (λ / 2) · ||θ − θ<sub>prev</sub>||<sub>2</sub><sup>2</sup>   (6)

After fine-tuning, the FP32 shadow weights are dynamically re-quantized to INT8 and swapped atomically into the live inference slot. For Adaptive XGBoost and Adaptive LightGBM, the tree ensemble is refitted over the updated class-balanced reservoir with higher weight placed on newly queried flows under the exact same alarm timing and budget. Refreshing the reference state R<sub>w+1</sub> onto the adapted window enforces two stability rules: the cooldown counter is never reset during a reference refresh, and the stationary-calibrated entropy dispersion σ<sub>H</sub> is preserved. Keeping σ<sub>H</sub> anchored prevents denominator collapse in Eq. (4) on homogeneous post-adaptation windows, avoiding consecutive-adaptation storms across all 1,287 runs.


**Algorithm 1. End-to-End Prequential Workflow of the Model-Agnostic Adaptive NIDS Framework**
- **Input:** Initial backbone f<sub>θ0</sub>, disjoint calibration set D<sub>ref</sub>, replay seed (X<sub>rep</sub>, y<sub>rep</sub>), stream {W<sub>w</sub>}<sub>w=0..W-1</sub>, label budget B = 300, replay capacity M = 4,000, cooldown L<sub>cd</sub> = 1
- **Output:** Per-window prequential predictions {ŷ<sub>w</sub>}, drift logs, and adapted deployment models {f<sub>θw</sub>}
  1. **Initialize:** Fit preprocessor strictly on D<sub>train</sub>; quantize neural backbone to INT8 (or load GBDT).
  2. Seed class-balanced reservoir M ← (X<sub>rep</sub>, y<sub>rep</sub>) with balanced Benign/Attack capacity M/2 each.
  3. Extract reference probabilities P<sub>ref</sub> (and embeddings Z<sub>ref</sub> if neural) on D<sub>ref</sub>.
  4. Bootstrap B<sub>cal</sub> = 20 stationary sub-windows from D<sub>ref</sub> to calibrate thresholds {τ<sub>m</sub>} via Eq. (5).
  5. Set cooldown counter c ← L<sub>cd</sub> + 1.
  6. **for** each incoming unlabeled window W<sub>w</sub> = {x<sub>w,i</sub>}<sub>i=1..Nw</sub> **do**
  7.   **Step 1 (Test-First Inference):** Compute P<sub>w</sub> ← predict_proba(W<sub>w</sub>) and hard labels ŷ<sub>w</sub> (zero leakage).
  8.   Extract penultimate embeddings Z<sub>w</sub> if backbone is neural.
  9.   **Step 2 (Label-Free Drift Monitoring):** Compute s<sub>KS</sub>(w), s<sub>PSI</sub>(w), s<sub>MMD</sub>(w) [if neural], s<sub>Ent</sub>(w) via Eqs. (1)–(4).
  10.   Compute normalized composite drift score S<sub>w</sub> ← max<sub>m ∈ A</sub>(s<sub>m</sub>(w) / τ<sub>m</sub>) via Eq. (5).
  11.   **if** S<sub>w</sub> > 1.0 **and** c > L<sub>cd</sub> **then**
  12.     **Step 3 (Budgeted Selective Querying):** Select Q<sub>w</sub> ⊂ W<sub>w</sub> (|Q<sub>w</sub>| = B; 70% top-entropy, 30% uniform random).
  13.     Obtain oracle labels y<sub>Q</sub> for Q<sub>w</sub> and insert (Q<sub>w</sub>, y<sub>Q</sub>) into class-balanced reservoir M.
  14.     **Step 4 (Backbone Update & Atomic Swap):** Draw ⌊r·B⌋ replay flows M<sub>batch</sub> from M; form U<sub>w</sub> = Q<sub>w</sub> ∪ M<sub>batch</sub>.
  15.     **if** neural backbone **then** fine-tune FP32 shadow model via Eq. (6), re-quantize to INT8, and atomically swap.
  16.     **else** refit GBDT ensemble (XGBoost / LightGBM) on M with up-weighted newly queried batch Q<sub>w</sub>.
  17.     **Step 5 (Safe Reference Refresh):** Refresh R<sub>w+1</sub> on W<sub>w</sub> without resetting cooldown and preserving σ<sub>H</sub>.
  18.     Set c ← 0.
  19.   **else**
  20.     Increment cooldown counter c ← c + 1.
  21.   **end if**
  22. **end for**
  23. **Offline Audit (Asynchronous):** Run controlled LIME and KernelSHAP audits on balanced post-drift panels.


### 2.5. Model training, baselines, and ablation design

We compare 12 models across 10 independent random seeds (42, 100, 202, 303, 404, 505, 606, 707, 808, and 909), yielding 960 comparative runs. Complete architectural and training settings appear in Table 4. Alongside our three adaptive backbones (A-DL-IID, Adaptive XGBoost, and Adaptive LightGBM), we test two neural adaptation baselines: Oracle ADWIN, which receives 100% supervised error feedback after every window, and Periodic K = 4 retraining.

We also benchmark an online streaming tree (Streaming River HAT [47,48]), trained on all training flows plus 150 online labels per window. Six static baselines complete the comparison: Static DL-IID (INT8), Static DL-IID + GA (INT8, reproducing the wrapper GA feature pruning of [1]), Static MLP (matching DNN-BiLSTM width without the recurrent layer), Static RandomForest, Static XGBoost, and Static LightGBM.

Three targeted ablation suites isolate each design decision without confounding factors. Ablation 1 (200 runs: 8 detector modes × 5 scenarios × 5 seeds) compares the hybrid label-free monitor against single-signal KS, PSI, MMD, and entropy monitors, as well as supervised Oracle ADWIN, Periodic K = 4, and static no-adaptation baselines. Ablation 2 (120 runs: 8 variants × 3 scenarios × 5 seeds) independently toggles class-balanced replay, proximal L2 anchoring (λ = 10<sup>-3</sup> vs. λ = 0), uncertainty versus random querying, zero-label high-confidence pseudo-labeling (confidence threshold 0.90), and label budgets B ∈ {100, 300, 600}. Ablation 3 (6 audits: 2 shift regimes × 3 seeds) compares Static and Adapted INT8 models on the exact same 100 class-balanced unseen post-drift flows (window w = 8; 50 Benign, 50 Attack) using identical 1,000-flow calibration backgrounds for LIME [36] and KernelSHAP [45]. Together with an isolated nine-component latency profile, the experimental campaign totals 1,287 verified runs.


### 2.6. Evaluation metrics and statistical analysis

Intrusion traffic is frequently imbalanced, and attack prevalence shifts across capture sessions. Raw accuracy alone can hide high false-negative rates under sparse attacks. We therefore use post-drift Macro-F1 as the primary predictive metric and report it alongside Accuracy, Attack Recall (True Positive Rate, TPR), False Positive Rate (FPR), and False Negative Rate (FNR), defined in Eqs. (7)–(9):

> Accuracy  =  (TP + TN) / (TP + TN + FP + FN)   (7)

> FPR  =  FP / (FP + TN),        FNR  =  FN / (FN + TP),        Recall (TPR)  =  1 − FNR   (8)

> F1<sub>c</sub>  =  (2 · Precision<sub>c</sub> · Recall<sub>c</sub>) / (Precision<sub>c</sub> + Recall<sub>c</sub>),        Macro-F1  =  (1 / 2) · (F1<sub>0</sub> + F1<sub>1</sub>)   (9)

Systems efficiency is measured via total queried labels, stationary false alarms, serialized model footprint (KB), and isolated per-stage wall-clock latency (ms). For offline explainability audits, attribution rank stability and cross-explainer agreement are evaluated using Spearman ρ, Kendall τ, mean-centered Pearson r (to avoid positive-orthant cosine inflation), and Top-10 Jaccard overlap. Causal faithfulness is quantified via the Top-5 deletion probability drop in Eq. (10):

> Δp<sub>del,5</sub>  =  (1 / |X<sub>audit</sub>|) Σ<sub>x ∈ X_audit</sub>  [ p<sub>ŷ</sub>(x) − p<sub>ŷ</sub>(x<sub>∖Top5</sub>) ]   (10)

Here x<sub>∖Top5</sub> replaces a flow's five highest-attributed features with their reference-background means. Across all 88 paired comparative evaluations (A-DL-IID against 11 baselines × 8 scenarios, n = 10 paired seeds), we compute 95% confidence intervals, paired Student's t-tests (df = 9), and exact two-sided Wilcoxon signed-rank tests (minimum exact p = 2/2<sup>10</sup> = 0.001953). We apply Shapiro–Wilk normality checks, within-scenario Holm–Bonferroni correction (Holm-11) [49], global Holm–Bonferroni correction (Holm-88), and global Benjamini–Hochberg FDR q-values [50]. Paired effect sizes follow bias-corrected Hedges' g<sub>z</sub> in Eq. (11):

> g<sub>z</sub>  =  [ 1 − 3 / (4n − 5) ] · (d̄ / s<sub>d</sub>)   (11)

Whenever Shapiro–Wilk rejects normality of the paired differences (p < 0.05, observed in 14 of 88 tests due to static-model collapse tails), the exact Wilcoxon signed-rank test provides the primary statistical inference.


### 2.7. Reproducibility and software environment

All 1,287 runs and warm-up-stabilized latency timings (20 warm-up calls followed by 30–200 timed trials) ran on an Apple M1 Pro workstation (8-core ARM64 CPU, 16 GB RAM, macOS 15.7.7). The software stack uses Python 3.11.13, PyTorch 2.5.1 (ARM64 INT8 backend), XGBoost 2.1.4, LightGBM 4.7.0, River 0.22.0, scikit-learn, SciPy, LIME 0.2.0.1, and SHAP 0.47.2. All source code, configuration files, automated leakage tests (11/11 passing), result CSVs, statistical matrices, figure scripts, and four self-contained Jupyter and Google Colab notebooks are publicly archived at https://github.com/aravindjey/A-DL-IID.


## 3. Results


### 3.1. Dataset partitions and stream non-stationarity

Table 5 summarizes the exact five-way disjoint partitions and streaming window allocations across both benchmarks. All 100 automated leakage-audit certificates passed with zero cross-split overlaps and zero inter-window sample duplicates. Across all 1,287 runs, zero consecutive-adaptation violations occurred.

Exploratory analysis confirms clear natural distribution shift in both datasets even before any controlled perturbations are introduced. In UNSW-NB15, attack prevalence falls from 68.06% in the 175,341-flow training capture to 55.06% in the 82,332-flow official testing capture. In CICIDS2017, attack prevalence drops from 23.09% during Tuesday and early Wednesday initialization to 4.28% in late Wednesday, followed by sparse Thursday WebAttacks, high-volume Friday DDoS bursts, and brief Friday afternoon PortScan probes.


### 3.2. Overall comparative performance and Pareto frontier

Table 6 and Fig. 2 report post-drift Macro-F1 across all 12 models and 8 evaluation scenarios over 10 random seeds. Table 7 expands multi-metric Accuracy, Macro-F1, Attack Recall (TPR), FPR, and FNR on the primary natural, unseen-attack, and stationary regimes. Table 8 and Fig. 3 present the three-way footprint, annotation budget, and accuracy Pareto frontier, while Table 9 lists representative paired hypothesis tests from the full 88-test matrix.

Within the neural family, A-DL-IID (132.7–150.7 KB) outperforms Static DL-IID (INT8), Static DL-IID + GA, and Static MLP on all 10 seeds across all seven non-stationary regimes (+1.50 to +32.42 pp; all significant under exact Wilcoxon Holm-11, p = 0.0215). Averaged over the seven drift scenarios, A-DL-IID lifts mean non-stationary Macro-F1 from 76.92% (Static DL-IID) to 85.77% (+8.85 pp). At the same time, it records 0.0% false alarms on UNSW Stationary, preserving 93.71% Macro-F1, 94.61% Accuracy, and 97.40% Attack Recall with zero adaptations. Across the 88 paired comparisons, A-DL-IID logs 26 statistically significant global Holm-88 wins (and 43 within-scenario Wilcoxon Holm-11 wins) over static, periodic, and streaming baselines. All 9 global losses occur solely against our larger adaptive GBDT models and static tree ensembles in specific tabular regimes.

Viewed along the Pareto frontier (Table 8 and Fig. 3), four distinct operating points stand out. Static MLP (56.5–74.5 KB) occupies the zero-label minimum-size corner at 77.90% mean non-stationary F1. A-DL-IID (132.7–150.7 KB, 759 mean drift labels across the seven drift streams) anchors the ultra-compact adaptive knee at 85.77% non-stationary F1 and 0.0 stationary false alarms. Adaptive XGBoost (170.8–250.8 KB, 926 mean labels) raises mean non-stationary F1 to 88.08% (78.03% across the two natural shifts) at roughly 1.7× the neural footprint. Adaptive LightGBM (379.3–408.4 KB, 973 mean labels) reaches 88.25% non-stationary F1 (78.56% across natural shifts). Both Streaming River HAT (5.49–9.11 MB, 2,636 mean labels, 79.95% non-stationary F1) and Static RandomForest (2.81–19.22 MB, 84.17%) are strictly Pareto-dominated in both memory footprint and accuracy.


### 3.3. Backbone-specific behavior, natural shifts, and diagnostic regimes

Applying the same label-free hybrid monitor and class-balanced replay buffer to gradient-boosted trees yields large gains over static trees. Adaptive XGBoost improves by +18.21 pp on CICIDS2017 (45.54% to 63.75%; Accuracy 88.77%) and +5.33 pp on UNSW Official (86.99% to 92.32%; Accuracy 92.45%). Adaptive LightGBM improves by +22.92 pp on CICIDS2017 (41.85% to 64.77%; Accuracy 89.12%) and +5.30 pp on UNSW Official (87.04% to 92.34%; Accuracy 92.47%).

Both adaptive tree ensembles significantly outperform A-DL-IID on CICIDS2017 Natural Multi-Day (63.75% and 64.77% vs. 56.12%, 0/10 wins for A-DL-IID, global Holm-88 p = 0.00485 and 0.00014). The same pattern holds on UNSW Official Shift (92.32% and 92.34% vs. 89.41%, global Holm-88 p = 0.00014 and 0.00036). On CICIDS2017, A-DL-IID does not significantly surpass Oracle ADWIN (54.92%, p = 0.145), Periodic K = 4 (55.62%, p = 0.594), or Streaming River HAT (55.81%, p = 0.763). Across all seven UNSW regimes, however, A-DL-IID beats River HAT by +1.40 to +8.90 pp while using 45×–68× less memory.

Tracking the chronological CICIDS2017 stream day by day (Fig. 4b) shows exactly why adaptive trees lead on multi-day traffic. On Thursday WebAttacks, raw Accuracy stays above 98.3% while minority-class FNR remains between 52.2% and 55.0%; here A-DL-IID (61.33% Macro-F1) slightly edges Adaptive XGBoost (59.93%) and Adaptive LightGBM (60.30%). On Friday DDoS, A-DL-IID (79.44%, FNR 9.6%) closely matches both adaptive tree ensembles (80.39–80.50%). The entire −7.6 to −8.7 pp overall deficit comes from Friday PortScan. Axis-aligned tree splits rapidly isolate ultra-short scan probes from 300 queried flows (51.6–51.9% Macro-F1, FNR 74.4–75.0%), whereas six low-learning-rate neural fine-tuning epochs mixed 1.5:1 with historical replay cannot move the DNN-BiLSTM boundary quickly enough (27.2% Macro-F1, FNR 100%). On UNSW Official Shift (Fig. 4a), a single label-free trigger at w = 6 (300 labels) cuts A-DL-IID post-drift FPR from 29.88% (Static DL-IID) to 16.04% (−13.84 pp) and raises Accuracy from 85.50% to 89.66%.

The controlled diagnostic regimes (Fig. 5) reveal where the compact neural backbone holds its own or leads. On de-confounded UNSW Pure Unseen Attacks (Fig. 5a, zero covariate shift), A-DL-IID achieves 94.81% Macro-F1 (94.81% Accuracy, 95.62% Recall). It ties Adaptive XGBoost (94.85%, p = 0.760) and significantly beats supervised Oracle ADWIN (93.31%, global Holm-88 p = 0.00059) because ADWIN never triggers on any of the 10 seeds. One label-free update (300 labels, half the 600–780 labels queried by adaptive GBDTs) reduces post-drift FPR from 10.56% to 5.99%. On compound UNSW Unseen + Covariate, static XGBoost (84.35%) and static LightGBM (83.07%) exhibit wide seed variance, while A-DL-IID (93.52%) matches or leads all 12 models using 300 labels. On UNSW Gradual Covariate (Fig. 5b), A-DL-IID produces zero pre-drift alarms prior to w = 6, triggers 3.0 times (900 labels) across the raised-cosine ramp, reaches 89.29% Macro-F1 (+16.09 pp over Static DL-IID), and beats Oracle ADWIN (+1.86 pp, 10/10 wins, global Holm-88 p = 0.00493).


### 3.4. Sensitivity, ablation, and explainability audits

Ablation 1 (Table 10 and Fig. 6; 200 runs across 5 seeds and 5 scenarios) confirms that every single-statistic unsupervised monitor suffers a clear blind spot on at least one regime. Both KS-only and PSI-only miss UNSW Official Shift completely (0.0 triggers across all 5 seeds; 84.74% vs. 89.55% for the hybrid monitor, −4.82 pp, p = 0.0004). MMD-only misses 4 of 5 UNSW Official seeds (85.68%, −3.87 pp, p = 0.0078).

Entropy-only catches UNSW Official Shift cleanly (89.60%) but misses shifts on UNSW Sudden Covariate (75.47%, 0.6 triggers), UNSW Pure Unseen (93.88%, p = 0.0183), and CICIDS2017 (51.56%, 0.8 triggers). Supervised Oracle ADWIN fails to trigger on UNSW Pure Unseen (0.0 triggers, −1.47 pp, p = 0.0006), while Periodic K = 4 spends 1,200 labels on stationary traffic and lowers stationary Macro-F1 (−0.52 pp, p = 0.0033). The hybrid label-free monitor is the only unsupervised design covering all five regimes at 0.0% stationary FAR, though MMD-only edges it non-significantly on CICIDS2017 (57.61% vs. 56.00%, p = 0.240).

Ablation 2 (Table 11 and Fig. 7; 120 runs across 5 seeds) separates the effects of replay, proximal regularization, query strategy, pseudo-labeling, and label budget. Removing class-balanced replay lowers Macro-F1 on sudden covariate shift (−1.27 pp, 5/5 losses, p = 0.0258) and recurring drift (−1.65 pp, 5/5 losses, p = 0.0623; forgetting rises from 0.43% to 0.70%), while showing no advantage on one-way UNSW Official shift (+0.15 pp, NS). Removing proximal L2 anchoring (setting λ = 0 while keeping replay) changes Macro-F1 by less than 0.1 pp across all three regimes (−0.02 to +0.09 pp, all p ≥ 0.17), confirming that λ = 10<sup>-3</sup> weight anchoring is redundant once replay is active.

Uncertainty-stratified querying yields a small, non-significant edge over uniform random querying at B = 300 (0.00 to +0.54 pp, all p ≥ 0.055) while cutting recurring forgetting from 1.15% to 0.43%. Zero-label high-confidence pseudo-labeling loses on all 5 seeds in every tested regime and breaks down under covariate shift (69.79 ± 24.36%) due to confirmation bias. Budget sweeps show steady gains from B = 100 (86.76–88.42%) to B = 300 (88.87–90.06%), with smaller marginal gains at B = 600 (+0.91 pp on UNSW Official, p = 0.0208; +0.14–0.30 pp NS elsewhere). Finally, across all 8 scenarios and 10 seeds (Fig. 7b), static GA wrapper feature pruning (retaining 9 features on UNSW Full, 8 on UNSW Known, and 30 on CICIDS2017) trails full-feature Static DL-IID in every regime (−0.16 to −13.74 pp).

Ablation 3 (Table 12 and Fig. 8; 3 seeds on identical 100-flow balanced post-drift panels and 1,000-flow calibration backgrounds) assesses post-adaptation interpretability. Selective updates preserve high within-explainer feature-ranking stability for both LIME (Spearman ρ = 0.963 on UNSW Official, 0.953 on UNSW Sudden; centered Pearson r = 0.991–0.992) and KernelSHAP (ρ = 0.936 and 0.910; r = 0.961–0.989). Both explainers highlight domain-relevant TTL, TCP window, and connection-state attributes. Top-5 deletion faithfulness also improves after adaptation for LIME (0.127 to 0.215 on Official; 0.198 to 0.291 on Sudden) and KernelSHAP (0.227 to 0.246; 0.212 to 0.299). Even so, cross-explainer rank agreement between LIME and KernelSHAP on the exact same adapted model and flows stays weak to moderate (Spearman ρ = 0.412 on Official, 0.384 on Sudden; Top-10 Jaccard = 0.470–0.508). Auditing 100 flows takes 6.5–11.6 s with LIME and 19.1–23.4 s with KernelSHAP.


### 3.5. Isolated nine-component latency and resource profile

Table 13 and Fig. 9 report warm-up-stabilized latencies across all nine pipeline stages on Apple M1 Pro ARM64 CPU. Single-flow INT8 inference takes 0.40 ms (median 0.36 ms, p95 0.57 ms; 2,509 flows/s). Batched INT8 classification over a full 1,500-flow window completes in 10.58 ms (0.0071 ms/flow; 141,726 flows/s). Penultimate FP32 embedding extraction takes 8.81 ms, PSI computation 15.90 ms, unbiased RBF-kernel MMD 12.41 ms, and predictive entropy 0.04 ms. SciPy's per-feature KS loop across 42 features is the heaviest monitoring stage at 74.40 ms.

The six isolated inline and monitoring stages sum to 122.14 ms, yet sequential end-to-end window execution measures 231.71 ms (0.1545 ms/flow; 6,474 flows/s). That ≈109.6 ms overhead exposes CPU thread-pool contention when PyTorch tensor kernels and SciPy statistical routines alternate inside one process. When an alarm fires, shadow FP32 fine-tuning (B = 300, 6 epochs) finishes in 281.91 ms, and dynamic INT8 re-quantization plus atomic model swap adds only 6.62 ms (288.52 ms total).


## 4. Discussion


### 4.1. Key empirical insights and reconciliation with prior work

These empirical findings directly answer RQ1 through RQ3 and clarify how lightweight adaptive NIDS should be built. Much of the lightweight IDS literature treats compression as an offline static optimization task [1–3,10]. Conversely, continual-learning IDS papers usually test one neural architecture against static baselines without evaluating equivalently adapted tree ensembles [24–26,32–35]. Decoupling label-free monitoring and class-balanced replay from the classifier shows that adaptation produces substantial gains across both model families. It raises Static DL-IID by +8.85 pp on average across seven drift regimes and boosts static XGBoost and LightGBM by +18.21 to +22.92 pp on multi-day CICIDS2017, while revealing clear structural trade-offs between neural and tree learners.


### 4.2. Why adaptive gradient-boosted trees lead on heterogeneous tabular shifts

A central finding of this study is that Adaptive XGBoost and Adaptive LightGBM significantly outperform A-DL-IID on heterogeneous multi-day and official capture shifts under the exact same drift alarms and label budgets. The day-by-day CICIDS2017 breakdown offers a straightforward mechanical reason. When an emerging attack produces crisp threshold signatures on a few tabular features, such as the tiny packet durations and destination-port bursts of Friday PortScan, axis-aligned tree splits carve out clean decision regions immediately from 300 queried flows.

A compact recurrent neural network behaves differently. Six low-learning-rate fine-tuning epochs over a 1.5:1 replay-heavy batch stabilize prior knowledge, yet they also resist sharp boundary shifts on new attack geometry. This observation does not undermine A-DL-IID; instead, it defines its deployment niche. When memory is capped below 160 KB and discrete-shift label budgets are tight (300 labels), A-DL-IID matches or leads every competitor on unseen-attack streams and swaps quantized weights atomically in 6.62 ms.


### 4.3. Negative design lessons: GA feature pruning, pseudo-labeling, and regularization

Three controlled negative results carry direct engineering value. Offline wrapper GA feature pruning is widely used to shrink lightweight IoT detectors [1,5,9], yet it reduced shift resilience in all eight tested scenarios. Dropping correlated attributes saved only 16–24 KB while costing up to 13.74 pp of Macro-F1 under sudden covariate shift, because pruning strips away natural feature redundancy when distributions move.

Zero-label high-confidence pseudo-labeling also proved unreliable, losing on all 5 seeds in every tested regime as miscalibrated post-drift logits reinforced wrong predictions. Bounded, alarm-gated ground-truth querying remains necessary for stable recovery. In addition, once a class-balanced replay buffer is present, proximal L2 weight anchoring (λ = 10<sup>-3</sup>) changes Macro-F1 by under 0.1 pp and can be omitted without loss. This aligns with broader continual-learning findings that experience replay outperforms weight regularization [23].


### 4.4. Actionable deployment guidance and explainability boundaries

Four practical guidelines follow from our Pareto, latency, and XAI audits. Practitioners should first select the classifier backbone explicitly along the Pareto frontier. A-DL-IID (132.7–150.7 KB) fits strict edge memory ceilings below 160 KB or minimal discrete-shift label budgets, whereas Adaptive XGBoost (170.8–250.8 KB) or Adaptive LightGBM (379.3–408.4 KB) belong inside the same monitor and replay loop whenever 170–410 KB is available and heterogeneous tabular shifts dominate.

Teams should also retain full standardized feature sets rather than applying aggressive offline wrapper pruning. On the systems side, windowed drift checks, especially SciPy KS loops affected by CPU thread-pool contention, should run on an asynchronous telemetry thread so the 0.40 ms single-flow classification path stays isolated. Finally, LIME and KernelSHAP should run strictly offline during SOC incident review. Given their weak cross-explainer rank agreement (ρ = 0.384–0.412), analysts should treat their outputs as complementary local cues rather than interchangeable ground truth.


### 4.5. Limitations and future directions

Several scope boundaries qualify these findings and point toward future research. Although motivated by edge and IoT security, UNSW-NB15 and CICIDS2017 are enterprise and general TCP/UDP tabular benchmarks. Extending our five-way zero-leakage harness to native IoT protocol telemetry (such as MQTT, CoAP, Zigbee, and Modbus in TON-IoT or Edge-IIoTset) is a necessary next step for external validity. All timings were likewise recorded on an Apple M1 Pro ARM64 workstation rather than physical low-power gateways such as Raspberry Pi or Jetson Nano boards, where hardware-in-the-loop power and latency profiling is needed.

Our evaluation focuses on binary intrusion detection, yet sparse minority families already show high FNR (52.2–55.0% on Thursday WebAttacks and 74.4–100% on Friday PortScan). Extending selective replay to continual multi-class tracking across minority attacks remains an open problem. We also assume that queried labels (B = 300) arrive cleanly before the next window starts, whereas real SOC workflows involve verification lag and analyst label noise. Stationary-calibrated thresholds target operational shifts rather than adaptive adversaries deliberately pacing drift below detection bounds. Finally, while 100/100 runtime certificates guarantee zero record-level overlap across splits and windows, public CSV benchmarks contain inherent identical feature rows [39,41]. Static GA masks for the GA baseline were selected on seed 42 and reused across seeds 100–909, which cannot inflate any proposed-method result because GA pruning consistently lagged full-feature baselines.


## 5. Conclusion

This study developed and evaluated a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework for lightweight network intrusion detection across 1,287 zero-leakage prequential runs on UNSW-NB15 and CICIDS2017. Rather than positioning one classifier as universally best, the results define a clear size, label-budget, and accuracy Pareto frontier. Stationary-calibrated input, representation, and entropy monitoring paired with bounded querying (B = 300) and class-balanced replay removes single-detector blind spots at 0.0% stationary false alarms. This holds across both quantized neural (A-DL-IID, 132.7–150.7 KB, 6.62 ms atomic swap) and gradient-boosted tree (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) backbones.

Unconfounded ablations also establish concrete engineering boundaries regarding offline GA feature pruning, zero-label pseudo-labeling collapse, redundant proximal L2 anchoring, CPU thread-pool contention during inline monitoring, and LIME-versus-KernelSHAP disagreement. Future work will extend this leakage-free protocol to native IoT protocol benchmarks, physical low-power ARM edge gateways, multi-class minority-attack tracking, and delayed or noisy SOC labelling workflows.


## CRediT authorship contribution statement

**[Author 1 Full Name]:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **[Author 2 Full Name]:** Supervision, Methodology, Validation, Writing – review & editing. **[Author 3 Full Name]:** Resources, Writing – review & editing.


## Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.


## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.


## Data availability

Both benchmark datasets are publicly available from their original institutional repositories: UNSW-NB15 (Australian Centre for Cyber Security, UNSW Canberra: https://research.unsw.edu.au/projects/unsw-nb15-dataset) and CICIDS2017 (Canadian Institute for Cybersecurity, University of New Brunswick: https://www.unb.ca/cic/datasets/ids-2017.html). All source code, five-way zero-leakage split scripts, experimental manifests, statistical test matrices, publication asset generators, and four executable Jupyter / Google Colab notebooks are openly available at https://github.com/aravindjey/A-DL-IID.


## Ethics statement

This study analyzes exclusively public, anonymized network-traffic benchmark datasets (UNSW-NB15 and CICIDS2017) containing no human-subject, clinical, or personally identifiable information. Institutional review board approval and informed consent were therefore not required.


## Acknowledgements

[Optional: Acknowledge faculty mentors, colleagues, or institutional computing resources that supported this research without meeting authorship criteria.]


## References

[1] A. Khan, M. A. Hussain, and F. Anwer, "A Hybrid Lightweight Deep Learning-Based Intrusion Detection Approach in IoT Utilizing Feature Selection & Explainable Artificial Intelligence," *IEEE Access*, vol. 13, pp. 192451–192466, 2025. DOI: 10.1109/access.2025.3630753.

[2] Z. Wang, H. Chen, S. Yang, X. Y. Luo, D. Li, and J. Wang, "A lightweight intrusion detection method for IoT based on deep learning and dynamic quantization," *PeerJ Computer Science*, vol. 9, e1569, 2023. DOI: 10.7717/peerj-cs.1569.

[3] S. F. Misrak and H. M. Melaku, "Lightweight intrusion detection system for IoT with improved feature engineering and advanced dynamic quantization," *Discover Internet of Things*, 2025. DOI: 10.1007/s43926-025-00203-8.

[4] M. Jouhari and M. Guizani, "Lightweight CNN-BiLSTM based Intrusion Detection Systems for Resource-Constrained IoT Devices," in *Proc. IEEE IWCMC*, 2024. DOI: 10.1109/iwcmc61514.2024.10592352.

[5] M. Jouhari, H. Benaddi, and K. Ibrahimi, "Efficient Intrusion Detection: Combining X2 Feature Selection with CNN-BiLSTM on the UNSW-NB15 Dataset," in *Proc. IEEE WINCOM*, 2024. DOI: 10.1109/wincom62286.2024.10658099.

[6] S. Sadhwani, M. A. H. Khan, R. Muthalagu, P. M. Pawar, and K. Suresh, "A hybrid BiLSTM-CNN approach for intrusion detection for IoT applications," *Scientific Reports*, 2025. DOI: 10.1038/s41598-025-29079-y.

[7] C. Zhang, J. Li, N. Wang, and D. Zhang, "Research on Intrusion Detection Method Based on Transformer and CNN-BiLSTM in Internet of Things," *Sensors*, vol. 25, no. 9, p. 2725, 2025. DOI: 10.3390/s25092725.

[8] X.-H. Nguyen, X.-D. Nguyen, H.-H. Huynh, and K.-H. Le, "Realguard: A Lightweight Network Intrusion Detection System for IoT Gateways," *Sensors*, vol. 22, no. 2, p. 432, 2022. DOI: 10.3390/s22020432.

[9] M. Fatima, O. M. H. Rehman, I. M. H. Rahman, A. Ajmal, and S. J. Park, "Towards Ensemble Feature Selection for Lightweight Intrusion Detection in Resource-Constrained IoT Devices," *Future Internet*, vol. 16, no. 10, p. 368, 2024. DOI: 10.3390/fi16100368.

[10] H. Benaddi, M. Jouhari, N. Laamech, A. Motii, and K. Ibrahimi, "Lightweight Intrusion Detection in IoT via SHAP-Guided Feature Pruning and Knowledge-Distilled Kronecker Networks," in *Proc. IEEE CommNet*, 2025. DOI: 10.1109/commnet68224.2025.11288887.

[11] M. Udurume, V. Shakhov, and I. Koo, "Enhancing IoT network security with explainable deep learning-based intrusion detection systems," *Scientific Reports*, 2026. DOI: 10.1038/s41598-025-34334-3.

[12] I. Ullah and Q. H. Mahmoud, "Design and Development of a Deep Learning-Based Model for Anomaly Detection in IoT Networks," *IEEE Access*, vol. 9, pp. 103906–103926, 2021. DOI: 10.1109/access.2021.3094024.

[13] I. Ullah and Q. H. Mahmoud, "Design and Development of RNN Anomaly Detection Model for IoT Networks," *IEEE Access*, vol. 10, pp. 62722–62750, 2022. DOI: 10.1109/access.2022.3176317.

[14] S. A. Bakhsh *et al.*, "Enhancing IoT network security through deep learning-powered Intrusion Detection System," *Internet of Things*, vol. 24, p. 100936, 2023. DOI: 10.1016/j.iot.2023.100936.

[15] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Computing Surveys*, vol. 46, no. 4, pp. 1–37, 2014. DOI: 10.1145/2523813.

[16] J. Lu, A. Liu, F. Dong, F. Gu, J. Gama, and G. Zhang, "Learning under Concept Drift: A Review," *IEEE Transactions on Knowledge and Data Engineering*, vol. 31, no. 12, pp. 2346–2363, 2019. DOI: 10.1109/tkde.2018.2876857.

[17] A. Bifet and R. Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing," in *Proc. SIAM Int. Conf. Data Mining (SDM)*, 2007, pp. 443–448. DOI: 10.1137/1.9781611972771.42.

[18] Y. Mirsky, T. Doitshman, Y. Elovici, and A. Shabtai, "Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection," in *Proc. NDSS*, 2018. DOI: 10.14722/ndss.2018.23204.

[19] S. C. H. Hoi, D. Sahoo, J. Lu, and P. Zhao, "Online learning: A comprehensive survey," *Neurocomputing*, vol. 459, pp. 249–289, 2021. DOI: 10.1016/j.neucom.2021.04.112.

[20] S. Agrahari and A. K. Singh, "Concept Drift Detection in Data Stream Mining: A literature review," *J. King Saud Univ. - Comput. Inf. Sci.*, vol. 34, no. 10, pp. 9523–9540, 2022. DOI: 10.1016/j.jksuci.2021.11.006.

[21] A. Liu, J. Lu, and G. Zhang, "Concept Drift Detection via Equal Intensity k-Means Space Partitioning," *IEEE Transactions on Cybernetics*, vol. 51, no. 6, pp. 3198–3211, 2021. DOI: 10.1109/tcyb.2020.2983962.

[22] D. Lukats, O. Zielinski, A. Hahn, and F. T. Stahl, "A benchmark and survey of fully unsupervised concept drift detectors on real-world data streams," *Int. J. Data Science and Analytics*, 2024. DOI: 10.1007/s41060-024-00620-y.

[23] M. Masana *et al.*, "Class-Incremental Learning: Survey and Performance Evaluation on Image Classification," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 45, no. 5, pp. 5513–5533, 2023. DOI: 10.1109/tpami.2022.3213473.

[24] X. Zhang *et al.*, "AOC-IDS: Autonomous Online Framework with Contrastive Learning for Intrusion Detection," in *Proc. IEEE INFOCOM*, 2024. DOI: 10.1109/infocom52122.2024.10621346.

[25] S. Yang *et al.*, "ReCDA: Concept Drift Adaptation with Representation Enhancement for Network Intrusion Detection," in *Proc. ACM SIGKDD (KDD)*, 2024. DOI: 10.1145/3637528.3672007.

[26] M. Soltani, K. Khajavi, M. J. Siavoshani, and A. H. Jahangir, "A multi-agent adaptive deep learning framework for online intrusion detection," *Cybersecurity*, vol. 7, no. 1, 2024. DOI: 10.1186/s42400-023-00199-0.

[27] R. Chu, P. Jin, H. Qiao, and Q. Feng, "Intrusion detection in the IoT data streams using concept drift localization," *AIMS Mathematics*, vol. 9, no. 1, 2024. DOI: 10.3934/math.2024076.

[28] C. Guo, X. Li, J. Cheng, S. Yang, and H. Gong, "Continual Learning for Intrusion Detection Under Evolving Network Threats," *Future Internet*, vol. 17, no. 10, p. 456, 2025. DOI: 10.3390/fi17100456.

[29] M. Al Rawajbeh, M. A. Jayanthi, L. K. Ramasamy, and F. Khan, "Trustworthy Adaptive AI for Real-Time Intrusion Detection in Industrial IoT Security," *IoT*, vol. 6, no. 3, p. 53, 2025. DOI: 10.3390/iot6030053.

[30] M. Komarchesqui *et al.*, "A Comprehensive Survey on Concept-Drift-Resilient Network Intrusion Detection Systems," *IEEE Access*, 2026. DOI: 10.1109/access.2026.3691262.

[31] Z. Li, S. Wu, and X. Tong, "Concept-Drift-Aware Continuous Learning for Zero-Touch Network Intrusion Detection," *IEEE Access*, 2026. DOI: 10.1109/access.2026.3759121.

[32] S. Saidane, F. Telch, K. Shahin, and F. Granelli, "DRIFT-CL: A Continual Learning Framework with Advanced Drift Detection for Intrusion Detection in Evolving Networks," in *Proc. IEEE WCNC*, 2026. DOI: 10.1109/wcnc65185.2026.11555139.

[33] Z. Fei, Y. Wang, and C. Fei, "GDD-MKA: Gated Drift Detection and Multi-Layer Knowledge Alignment for Continual Intrusion Detection," in *Proc. IEEE SMC*, 2026. DOI: 10.1109/smc63593.2026.11788619.

[34] O. O. Oladipupo, A. P. Ijeh, and K. Okokpujie, "A Lightweight LoRA-Adapted GRU Autoencoder with Directional Drift Detection for Encrypted IoT Anomaly Detection," *Computation*, vol. 14, no. 10, p. 255, 2026. DOI: 10.3390/computation14100255.

[35] B. Xu *et al.*, "A Coordinated Continual Intrusion Detection Approach with Feature-Space MMD Drift Detection and Gradient-Matching Coresets," *Mathematics*, vol. 14, no. 14, p. 2595, 2026. DOI: 10.3390/math14142595.

[36] M. T. Ribeiro, S. Singh, and C. Guestrin, ""Why Should I Trust You?": Explaining the Predictions of Any Classifier," in *Proc. ACM SIGKDD (KDD)*, 2016, pp. 1135–1144. DOI: 10.1145/2939672.2939778.

[37] D. Gaspar, P. V. S. Silva, and C. Silva, "Explainable AI for Intrusion Detection Systems: LIME and SHAP Applicability on Multi-Layer Perceptron," *IEEE Access*, vol. 12, pp. 30164–30175, 2024. DOI: 10.1109/access.2024.3368377.

[38] S. Neupane *et al.*, "Explainable Intrusion Detection Systems (X-IDS): A Survey of Current Methods, Challenges, and Opportunities," *IEEE Access*, vol. 10, pp. 112392–112415, 2022. DOI: 10.1109/access.2022.3216617.

[39] D. Chou and M. Jiang, "A Survey on Data-driven Network Intrusion Detection," *ACM Computing Surveys*, vol. 54, no. 9, pp. 1–36, 2021. DOI: 10.1145/3472753.

[40] N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," in *Proc. MilCIS*, 2015, pp. 1–6. DOI: 10.1109/milcis.2015.7348942.

[41] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," in *Proc. ICISSP*, 2018, pp. 108–116. DOI: 10.5220/0006639801080116.

[42] M. A. Al-Garadi *et al.*, "A Survey of Machine and Deep Learning Methods for Internet of Things (IoT) Security," *IEEE Communications Surveys & Tutorials*, vol. 22, no. 3, pp. 1646–1685, 2020. DOI: 10.1109/comst.2020.2988293.

[43] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. ACM SIGKDD (KDD)*, 2016, pp. 785–794. DOI: 10.1145/2939672.2939785.

[44] G. Ke *et al.*, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017. DOI: 10.5555/3294996.3295074.

[45] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017. DOI: 10.48550/arXiv.1705.07874.

[46] A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, and A. Smola, "A Kernel Two-Sample Test," *Journal of Machine Learning Research (JMLR)*, vol. 13, pp. 723–773, 2012. DOI: 10.5555/2503308.2188410.

[47] A. Bifet and R. Gavaldà, "Adaptive Learning from Evolving Data Streams," in *Advances in Intelligent Data Analysis VIII (IDA)*, LNCS vol. 5772, pp. 249–260, 2009. DOI: 10.1007/978-3-642-03915-7_22.

[48] J. Montiel *et al.*, "River: machine learning for streaming data in Python," *Journal of Machine Learning Research (JMLR)*, vol. 22, no. 110, pp. 1–8, 2021.

[49] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[50] Y. Benjamini and Y. Hochberg, "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing," *Journal of the Royal Statistical Society: Series B*, vol. 57, no. 1, pp. 289–300, 1995. DOI: 10.1111/j.2517-6161.1995.tb02031.x.


## Tables


**Table 1. Comparative summary of representative lightweight, drift-adaptive, and explainable network intrusion detection studies.**

| Year [Ref.] | Model / Framework | Drift Detection | Continual Adaptation | Lightweight / Size | XAI Audit | Benchmarks |
| --- | --- | --- | --- | --- | --- | --- |
| 2018 [18] | Kitsune (Autoencoders) | None | Online incremental | Compact CPU | No | Custom IoT PCAP |
| 2022 [8] | Realguard (DNN) | None | Static offline | Gateway DNN | No | CICIDS2017 |
| 2023 [2] | Quantized DNN-BiLSTM | None | Static offline | INT8 dynamic | No | IoT / Flow IDS |
| 2024 [4] | CNN-BiLSTM | None | Static offline | Lightweight NN | No | UNSW-NB15 |
| 2024 [24] | AOC-IDS (Contrastive AE) | Reconstruction error | Online contrastive | Heavy neural | No | NSL-KDD, UNSW |
| 2024 [25] | ReCDA (Rep. Align.) | Latent shift | Rep. alignment | Neural only | No | CICIDS, UNSW |
| 2025 [1] | DL-IID (DNN-BiLSTM+GA) | None (Static) | None | INT8 (108–151 KB) | Single-flow LIME | RF, CICIDS, UNSW |
| 2025 [10] | SHAP-Distilled Kronecker | None | Static offline | Distilled NN | SHAP pruning | IoT / UNSW |
| 2026 [31] | River Streaming IDS | Supervised DDM/ADWIN | Online trees | MB-scale trees | No | CICIDS2017 |
| 2026 [32] | DRIFT-CL | Drift-triggered | Weighted replay | Neural only | No | Evolving NIDS |
| 2026 [35] | Feature-MMD Coreset | Feature MMD | Gradient coreset | Neural only | No | NIDS streams |
| **Proposed** | **Model-Agnostic (A-DL-IID, Adap. XGB/LGB)** | **Label-free Hybrid (KS+PSI+MMD²+Ent)** | **Selective B=300 + Balanced Replay** | **132.7–408.4 KB Pareto frontier** | **100-flow LIME & SHAP audit** | **UNSW-NB15, CICIDS2017 (8 regimes)** |

*Note: Unlike static lightweight detectors or single-backbone continual NIDS, the proposed framework decouples label-free monitoring and replay adaptation from the classifier and audits both neural and tree backbones under strictly disjoint splits.*


**Table 2. List of abbreviations and key mathematical notations used throughout this study.**

| Symbol / Acronym | Definition | Symbol / Acronym | Definition |
| --- | --- | --- | --- |
| A-DL-IID | Adaptive Lightweight DNN-BiLSTM (INT8) | B | Oracle label budget per drift alarm (300 flows) |
| ADWIN | Adaptive Windowing (supervised drift detector) | D<sub>KS</sub><sup>(j)</sup> | Two-sample Kolmogorov–Smirnov distance on feature j |
| BiLSTM | Bidirectional Long Short-Term Memory | g<sub>z</sub> | Bias-corrected Hedges' paired effect size |
| DL-IID | Static Quantized DNN-BiLSTM baseline [1] | H̄<sub>w</sub> | Mean Shannon predictive entropy on window w |
| FAR / FPR | False Alarm Rate / False Positive Rate | L<sub>cd</sub> | Cooldown spacing parameter (L<sub>cd</sub> = 1 window) |
| FNR / TPR | False Negative Rate / True Positive Rate (Recall) | M | Class-balanced experience replay reservoir (4,000) |
| GA | Genetic Algorithm (wrapper feature selection) | MMD<sup>2</sup><sub>u</sub> | Unbiased RBF-kernel Maximum Mean Discrepancy |
| GBDT | Gradient-Boosted Decision Trees (XGB, LGB) | P<sub>w</sub> | Predicted class probabilities on window W<sub>w</sub> |
| HAT | Hoeffding Adaptive Tree (River streaming) | r | Replay-to-query batch mixing ratio (r = 1.5) |
| INT8 / FP32 | 8-bit Integer / 32-bit Floating-Point precision | R<sub>w</sub> | Reference calibration state at window w |
| KS / PSI | Kolmogorov–Smirnov / Population Stability Index | S<sub>w</sub> | Normalized max-fusion hybrid drift score |
| LIME / SHAP | Local Interpretable / Shapley Additive Explanations | τ<sub>m</sub> | Stationary-calibrated threshold for signal m |
| NIDS / SOC | Network Intrusion Detection / Security Ops Center | λ | Proximal L2 weight-anchoring coefficient (10<sup>-3</sup>) |
| XAI | Explainable Artificial Intelligence | Δp<sub>del,5</sub> | Top-5 feature deletion faithfulness drop |

**Table 3. Layer-by-layer architecture of the compact DNN-BiLSTM backbone used in A-DL-IID (d = 42 for UNSW-NB15; d = 78 for CICIDS2017).**

| Layer No. | Layer Type | Input Shape | Output Shape | Activation / Quantization |
| --- | --- | --- | --- | --- |
| 1 | Fully Connected (fc1) | (batch, d) | (batch, 128) | ReLU (FP32) |
| 2 | Fully Connected (fc2) | (batch, 128) | (batch, 64) | ReLU (FP32) |
| 3 | Sequence Reshape (Unsqueeze) | (batch, 64) | (batch, 1, 64) | — |
| 4 | Bidirectional LSTM (lstm) | (batch, 1, 64) | (batch, 1, 128) | tanh / sigmoid (INT8 qnnpack) |
| 5 | Final Timestep Slice [:, -1, :] | (batch, 1, 128) | (batch, 128) | Penultimate embedding Z<sub>w</sub> |
| 6 | Fully Connected Classifier (fc3) | (batch, 128) | (batch, 2) | Raw logits (Softmax at inference) |

*Note: Total trainable parameters: 80,578 on UNSW-NB15 (FP32: 319.0 KB → INT8: 132.7 KB, 2.40× compression) and 85,186 on CICIDS2017 (INT8: 150.7 KB).*


**Table 4. Training, drift-monitoring, selective-adaptation, and baseline model hyperparameters used across all experiments.**

| Subsystem | Parameter | Value | Subsystem | Parameter | Value |
| --- | --- | --- | --- | --- | --- |
| Initial Neural | Optimizer / LR | Adam / 1 × 10<sup>-3</sup> | Adaptation | Label budget B | 300 flows / alarm |
| Initial Neural | Epochs / Patience | 15 / 4 (val loss) | Adaptation | Query mix | 70% top-ent + 30% rnd |
| Initial Neural | Batch size | 256 | Adaptation | Replay capacity M | 4,000 (class-balanced) |
| Initial Neural | Loss function | Cross-Entropy (logits) | Adaptation | Replay ratio r | 1.5 (450 replay flows) |
| Drift Monitor | Top-k features | 5 | Adaptation | Fine-tune epochs / LR | 6 / 5 × 10<sup>-4</sup> (bs=64) |
| Drift Monitor | Bootstrap sub-wins | B<sub>cal</sub> = 20 (ref_cal) | Adaptation | Proximal L2 λ | 1 × 10<sup>-3</sup> |
| Drift Monitor | Floor thresholds | KS 0.14, PSI 0.25 | XGBoost | Trees / Depth / LR | 150 / 6 / 0.1 |
| Drift Monitor | Floor thresholds | MMD 0.035, Ent z 2.5 | LightGBM | Trees / Depth / LR | 150 / 8 / 0.1 |
| Drift Monitor | Cooldown L<sub>cd</sub> | 1 (≥2-win spacing) | RandomForest | Trees / Max depth | 100 / 16 |
| Streaming HAT | Online budget | 150 labels / window | Random Seeds | 10 fixed seeds | 42, 100, 202..909 |

**Table 5. Strictly disjoint five-way data partitions and automated runtime zero-leakage verification across 10 seeds (100/100 certificates PASS).**

| Dataset Partition | Total Flows | Train | Val | Ref Cal | Replay Init | Stream Pool | Windows (Flows) | Overlaps / Dupes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UNSW-NB15 (Full) | 175,341 | 105,204 (60%) | 17,534 (10%) | 8,767 (5%) | 8,767 (5%) | 35,069 (20%) + 82,332 official test | 18 x 1,500 (27,000) | 0 / 0 (PASS) |
| UNSW-NB15 (Known/Unseen) | 147,577 + 27,764 unseen | 88,545 (60%) | 14,758 (10%) | 7,379 (5%) | 7,379 (5%) | 29,516 known + 27,764 unseen | 18 x 1,200 (21,600) | 0 / 0 (PASS) |
| CICIDS2017 (Multi-Day) | 76,499 init + 85,501 future | 53,549 (70%) | 10,710 (14%) | 6,120 (8%) | 6,120 (8%) | Wed tail, Thu, Fri DDoS, Fri PortScan | 15 x 2,000 (30,000) | 0 / 0 (PASS) |

*Note: Preprocessors are fitted exclusively on the training split. Unique 64-bit flow identifiers verify zero cross-split overlap and zero inter-window duplication.*


**Table 6. Post-drift Macro-F1 (%) across 12 models and 8 evaluation scenarios (10 random seeds, Mean ± SD).**

| Model | CICIDS2017 Natural | UNSW Official | UNSW Pure Unseen | UNSW Unseen+Cov | UNSW Sudden Cov | UNSW Gradual Cov | UNSW Recurring | UNSW Stationary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-DL-IID (Ours, INT8) | 56.12 ± 2.77 | 89.41 ± 0.69 | 94.81 ± 0.15 | 93.52 ± 0.58 | 87.64 ± 3.49 | 89.29 ± 2.62 | 89.63 ± 2.08 | 93.71 ± 0.14 |
| Adaptive XGBoost (Ours) | 63.75 ± 1.27 | 92.32 ± 0.39 | 94.85 ± 0.35 | 93.23 ± 1.45 | 90.73 ± 0.77 | 90.63 ± 0.78 | 91.05 ± 0.36 | 94.97 ± 0.26 |
| Adaptive LightGBM (Ours) | 64.77 ± 0.81 | 92.34 ± 0.56 | 94.61 ± 0.29 | 93.50 ± 1.04 | 90.57 ± 0.75 | 90.93 ± 0.46 | 90.99 ± 0.36 | 95.00 ± 0.24 |
| Oracle ADWIN (DL-IID) | 54.92 ± 2.12 | 89.41 ± 0.69 | 93.31 ± 0.54 | 92.35 ± 0.73 | 87.64 ± 3.49 | 87.43 ± 3.09 | 89.31 ± 2.12 | 93.71 ± 0.14 |
| Periodic K=4 (DL-IID) | 55.62 ± 0.90 | 89.71 ± 0.38 | 94.53 ± 0.19 | 92.79 ± 0.59 | 83.86 ± 5.66 | 87.32 ± 4.29 | 89.63 ± 2.08 | 93.16 ± 0.23 |
| Streaming River HAT | 55.81 ± 3.66 | 83.96 ± 1.60 | 91.04 ± 1.12 | 86.60 ± 2.05 | 79.27 ± 9.02 | 82.26 ± 6.57 | 80.73 ± 6.76 | 92.31 ± 0.48 |
| Static RandomForest | 48.36 ± 0.20 | 86.04 ± 0.40 | 94.56 ± 0.25 | 89.62 ± 1.17 | 89.16 ± 2.72 | 89.77 ± 2.16 | 91.68 ± 1.45 | 94.94 ± 0.19 |
| Static XGBoost | 45.54 ± 3.40 | 86.99 ± 0.39 | 94.72 ± 0.22 | 84.35 ± 12.24 | 87.04 ± 4.96 | 87.96 ± 4.17 | 90.47 ± 2.77 | 94.97 ± 0.26 |
| Static LightGBM | 41.85 ± 3.54 | 87.04 ± 0.43 | 94.83 ± 0.21 | 83.07 ± 8.74 | 86.82 ± 4.39 | 87.64 ± 3.70 | 90.39 ± 2.38 | 95.00 ± 0.24 |
| Static MLP | 48.61 ± 0.45 | 84.72 ± 0.50 | 93.31 ± 0.25 | 89.25 ± 1.87 | 72.11 ± 18.04 | 75.80 ± 15.19 | 81.47 ± 10.32 | 93.73 ± 0.23 |
| Static DL-IID (INT8) | 48.46 ± 0.37 | 84.70 ± 0.99 | 93.31 ± 0.54 | 90.29 ± 1.05 | 68.96 ± 19.32 | 73.20 ± 16.19 | 79.50 ± 10.94 | 93.71 ± 0.14 |
| Static DL-IID + GA | 42.01 ± 2.66 | 84.54 ± 1.29 | 90.23 ± 0.34 | 88.20 ± 3.66 | 55.22 ± 25.32 | 60.80 ± 21.60 | 71.46 ± 14.45 | 93.01 ± 0.16 |

*Note: Adaptive LightGBM and Adaptive XGBoost achieve the highest Macro-F1 on heterogeneous multi-day and official capture shifts, while A-DL-IID leads or ties on unseen-attack streams at 132.7–150.7 KB.*


**Table 7. Multi-metric post-drift detection performance (10-seed means, %) comparing Accuracy, Macro-F1, Attack Recall (TPR), FPR, and FNR on primary natural, unseen-attack, and stationary regimes.**

| Scenario | Model | Accuracy (%) | Macro-F1 (%) | Attack Recall (%) | FPR (%) | FNR (%) |
| --- | --- | --- | --- | --- | --- | --- |
| UNSW Official | A-DL-IID (Ours, INT8) | 89.66 | 89.41 | 94.30 | 16.04 | 5.70 |
| UNSW Official | Adaptive XGBoost (Ours) | 92.45 | 92.32 | 94.94 | 10.59 | 5.06 |
| UNSW Official | Adaptive LightGBM (Ours) | 92.47 | 92.34 | 94.70 | 10.25 | 5.30 |
| UNSW Official | Oracle ADWIN (DL-IID) | 89.66 | 89.41 | 94.30 | 16.04 | 5.70 |
| UNSW Official | Static DL-IID (INT8) | 85.50 | 84.70 | 98.00 | 29.88 | 2.00 |
| UNSW Official | Static XGBoost | 87.58 | 86.99 | 98.65 | 26.03 | 1.35 |
| CICIDS2017 Multi-Day | A-DL-IID (Ours, INT8) | 82.16 | 56.12 | 46.57 | 1.07 | 53.43 |
| CICIDS2017 Multi-Day | Adaptive XGBoost (Ours) | 88.77 | 63.75 | 55.01 | 0.45 | 44.99 |
| CICIDS2017 Multi-Day | Adaptive LightGBM (Ours) | 89.12 | 64.77 | 60.12 | 0.58 | 39.88 |
| CICIDS2017 Multi-Day | Oracle ADWIN (DL-IID) | 80.73 | 54.92 | 44.33 | 1.10 | 55.67 |
| CICIDS2017 Multi-Day | Static DL-IID (INT8) | 76.44 | 48.46 | 32.55 | 0.89 | 67.45 |
| CICIDS2017 Multi-Day | Static XGBoost | 74.08 | 45.54 | 28.08 | 0.05 | 71.92 |
| UNSW Pure Unseen | A-DL-IID (Ours, INT8) | 94.81 | 94.81 | 95.62 | 5.99 | 4.38 |
| UNSW Pure Unseen | Adaptive XGBoost (Ours) | 94.85 | 94.85 | 95.24 | 5.54 | 4.76 |
| UNSW Pure Unseen | Adaptive LightGBM (Ours) | 94.61 | 94.61 | 95.13 | 5.90 | 4.87 |
| UNSW Pure Unseen | Oracle ADWIN (DL-IID) | 93.32 | 93.31 | 97.21 | 10.56 | 2.79 |
| UNSW Pure Unseen | Static DL-IID (INT8) | 93.32 | 93.31 | 97.21 | 10.56 | 2.79 |
| UNSW Pure Unseen | Static XGBoost | 94.72 | 94.72 | 97.70 | 8.26 | 2.30 |
| UNSW Stationary | A-DL-IID (Ours, INT8) | 94.61 | 93.71 | 97.40 | 11.31 | 2.60 |
| UNSW Stationary | Adaptive XGBoost (Ours) | 95.66 | 94.97 | 97.63 | 8.52 | 2.37 |
| UNSW Stationary | Adaptive LightGBM (Ours) | 95.69 | 95.00 | 97.66 | 8.48 | 2.34 |
| UNSW Stationary | Oracle ADWIN (DL-IID) | 94.61 | 93.71 | 97.40 | 11.31 | 2.60 |
| UNSW Stationary | Static DL-IID (INT8) | 94.61 | 93.71 | 97.40 | 11.31 | 2.60 |
| UNSW Stationary | Static XGBoost | 95.66 | 94.97 | 97.63 | 8.52 | 2.37 |

*Note: Attack Recall (TPR) = 100% − FNR. On imbalanced CICIDS2017 traffic, static neural models retain 76.4% raw Accuracy while missing 67.5% of attacks; adaptive backbones improve Accuracy, Macro-F1, and Recall simultaneously.*


**Table 8. Serialized model footprint, annotation budget, stationary stability, adaptation time, and predictive performance trade-offs (10 seeds).**

| Model | Size (KB) | Mean Non-Stat F1 (%) | Mean Natural F1 (%) | Stationary F1 (%) | Mean Drift Labels | Stationary Adapts | Mean Adapt Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A-DL-IID (Ours, INT8) | 132.7–150.7 | 85.77 | 72.76 | 93.71 | 759 | 0.0 | 1.16 |
| Adaptive XGBoost (Ours) | 170.8–250.8 | 88.08 | 78.03 | 94.97 | 926 | 0.0 | 1.18 |
| Adaptive LightGBM (Ours) | 379.3–408.4 | 88.25 | 78.56 | 95.00 | 973 | 0.0 | 1.89 |
| Oracle ADWIN (DL-IID) | 132.7–150.7 | 84.91 | 72.17 | 93.71 | 484 | 0.0 | 0.44 |
| Periodic K=4 (DL-IID) | 132.7–150.7 | 84.78 | 72.66 | 93.16 | 1157 | 4.0 | 1.08 |
| Streaming River HAT | 5485.9–9105.8 | 79.95 | 69.88 | 92.31 | 2636 | 18.0 | 1.26 |
| Static RandomForest | 2807.5–19221.1 | 84.17 | 67.20 | 94.94 | 0 | 0.0 | 0.00 |
| Static XGBoost | 260.6–437.4 | 82.44 | 66.27 | 94.97 | 0 | 0.0 | 0.00 |
| Static LightGBM | 515.9–525.8 | 81.66 | 64.45 | 95.00 | 0 | 0.0 | 0.00 |
| Static MLP | 56.5–74.5 | 77.90 | 66.67 | 93.73 | 0 | 0.0 | 0.00 |
| Static DL-IID (INT8) | 132.7–150.7 | 76.92 | 66.58 | 93.71 | 0 | 0.0 | 0.00 |
| Static DL-IID + GA | 115.7–126.7 | 70.35 | 63.28 | 93.01 | 0 | 0.0 | 0.00 |

*Note: Mean Non-Stat F1 averages across the seven non-stationary scenarios; Mean Natural F1 averages CICIDS2017 Natural Multi-Day and UNSW Official Shift.*


**Table 9. Selected paired statistical hypothesis tests (A-DL-IID vs. baselines, n = 10 seeds; full 88-test matrix archived in the companion repository).**

| Scenario | Baseline | Delta F1 (pp) | Hedges gz | W/T/L | t-test p | Wilcoxon p | Holm-11 p (t/W) | BH q | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CICIDS2017 Natural | Static DL-IID (INT8) | +7.66 | +2.48 | 10/0/0 | 1.24e-05 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| CICIDS2017 Natural | Static DL-IID + GA | +14.11 | +3.04 | 10/0/0 | 2.37e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| CICIDS2017 Natural | Static XGBoost | +10.57 | +2.52 | 10/0/0 | 1.09e-05 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| CICIDS2017 Natural | Oracle ADWIN (DL-IID) | +1.20 | +0.46 | 7/0/3 | 0.1453 | 0.13086 | 0.4358/0.3926 | 0.1908 | NS |
| CICIDS2017 Natural | Periodic K=4 (DL-IID) | +0.50 | +0.16 | 5/0/5 | 0.5943 | 0.69531 | 1.0000/1.0000 | 0.6973 | NS |
| CICIDS2017 Natural | Streaming River HAT | +0.31 | +0.09 | 6/0/4 | 0.7629 | 0.69531 | 1.0000/1.0000 | 0.8392 | NS |
| CICIDS2017 Natural | Adaptive XGBoost (Ours) | -7.63 | -1.94 | 0/0/10 | 8.66e-05 | 0.00195 | 0.0003/0.0215 | 0.0002 | Global Holm |
| CICIDS2017 Natural | Adaptive LightGBM (Ours) | -8.66 | -3.13 | 0/0/10 | 1.84e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Static DL-IID (INT8) | +4.71 | +5.92 | 10/0/0 | 7.40e-09 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Static DL-IID + GA | +4.87 | +2.76 | 10/0/0 | 5.24e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Static XGBoost | +2.42 | +2.80 | 10/0/0 | 4.61e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Oracle ADWIN (DL-IID) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Official | Periodic K=4 (DL-IID) | -0.30 | -0.77 | 2/0/8 | 0.0258 | 0.01953 | 0.0517/0.0391 | 0.0392 | Holm-11 |
| UNSW Official | Streaming River HAT | +5.46 | +2.60 | 10/0/0 | 8.67e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Adaptive XGBoost (Ours) | -2.91 | -3.13 | 0/0/10 | 1.83e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Adaptive LightGBM (Ours) | -2.93 | -2.76 | 0/0/10 | 5.21e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Static DL-IID (INT8) | +1.50 | +2.59 | 10/0/0 | 8.87e-06 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Static DL-IID + GA | +4.58 | +10.18 | 10/0/0 | 5.92e-11 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Static XGBoost | +0.10 | +0.32 | 5/0/5 | 0.3018 | 0.49219 | 0.9053/1.0000 | 0.3905 | NS |
| UNSW Pure Unseen | Oracle ADWIN (DL-IID) | +1.50 | +2.59 | 10/0/0 | 8.87e-06 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Periodic K=4 (DL-IID) | +0.28 | +1.14 | 8/0/2 | 0.0035 | 0.00977 | 0.0207/0.0586 | 0.0071 | Holm-11 |
| UNSW Pure Unseen | Streaming River HAT | +3.78 | +3.03 | 10/0/0 | 2.41e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Adaptive XGBoost (Ours) | -0.04 | -0.09 | 5/0/5 | 0.7602 | 1.00000 | 1.0000/1.0000 | 0.8392 | NS |
| UNSW Pure Unseen | Adaptive LightGBM (Ours) | +0.20 | +0.57 | 7/0/3 | 0.0818 | 0.10547 | 0.3271/0.4219 | 0.1107 | NS |
| UNSW Unseen+Cov | Static DL-IID (INT8) | +3.23 | +3.45 | 10/0/0 | 8.01e-07 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Unseen+Cov | Static DL-IID + GA | +5.32 | +1.22 | 10/0/0 | 0.0022 | 0.00195 | 0.0156/0.0215 | 0.0053 | Holm-11 |
| UNSW Unseen+Cov | Static XGBoost | +9.17 | +0.68 | 10/0/0 | 0.0427 | 0.00195 | 0.1282/0.0215 | 0.0627 | Holm-11 |
| UNSW Unseen+Cov | Oracle ADWIN (DL-IID) | +1.17 | +1.15 | 8/2/0 | 0.0032 | 0.01172 | 0.0171/0.0391 | 0.0069 | Holm-11 |
| UNSW Unseen+Cov | Periodic K=4 (DL-IID) | +0.73 | +1.17 | 9/0/1 | 0.0029 | 0.00977 | 0.0171/0.0391 | 0.0063 | Holm-11 |
| UNSW Unseen+Cov | Streaming River HAT | +6.92 | +2.70 | 10/0/0 | 6.34e-06 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Unseen+Cov | Adaptive XGBoost (Ours) | +0.29 | +0.17 | 5/0/5 | 0.5816 | 0.92188 | 1.0000/1.0000 | 0.6917 | NS |
| UNSW Unseen+Cov | Adaptive LightGBM (Ours) | +0.02 | +0.01 | 6/0/4 | 0.9700 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Sudden Cov | Static DL-IID (INT8) | +18.68 | +1.03 | 10/0/0 | 0.0062 | 0.00195 | 0.0560/0.0215 | 0.0114 | Holm-11 |
| UNSW Sudden Cov | Static DL-IID + GA | +32.42 | +1.14 | 10/0/0 | 0.0034 | 0.00195 | 0.0339/0.0215 | 0.0071 | Holm-11 |
| UNSW Sudden Cov | Static XGBoost | +0.59 | +0.08 | 5/0/5 | 0.7783 | 0.69531 | 1.0000/1.0000 | 0.8456 | NS |
| UNSW Sudden Cov | Oracle ADWIN (DL-IID) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Sudden Cov | Periodic K=4 (DL-IID) | +3.78 | +1.25 | 10/0/0 | 0.0020 | 0.00195 | 0.0215/0.0215 | 0.0048 | Holm-11 |
| UNSW Sudden Cov | Streaming River HAT | +8.37 | +0.83 | 7/0/3 | 0.0183 | 0.02734 | 0.1225/0.1367 | 0.0288 | BH-FDR only |
| UNSW Sudden Cov | Adaptive XGBoost (Ours) | -3.09 | -0.86 | 1/0/9 | 0.0153 | 0.00391 | 0.1225/0.0273 | 0.0256 | Holm-11 |
| UNSW Sudden Cov | Adaptive LightGBM (Ours) | -2.94 | -0.78 | 1/0/9 | 0.0249 | 0.01367 | 0.1244/0.0820 | 0.0384 | BH-FDR only |
| UNSW Gradual Cov | Static DL-IID (INT8) | +16.08 | +1.07 | 10/0/0 | 0.0049 | 0.00195 | 0.0440/0.0215 | 0.0092 | Holm-11 |
| UNSW Gradual Cov | Static DL-IID + GA | +28.48 | +1.20 | 10/0/0 | 0.0025 | 0.00195 | 0.0248/0.0215 | 0.0056 | Holm-11 |
| UNSW Gradual Cov | Static XGBoost | +1.33 | +0.26 | 6/0/4 | 0.3914 | 0.55664 | 1.0000/1.0000 | 0.4851 | NS |
| UNSW Gradual Cov | Oracle ADWIN (DL-IID) | +1.86 | +1.93 | 10/0/0 | 8.97e-05 | 0.00195 | 0.0010/0.0215 | 0.0002 | Global Holm |
| UNSW Gradual Cov | Periodic K=4 (DL-IID) | +1.97 | +0.96 | 9/0/1 | 0.0088 | 0.00391 | 0.0706/0.0273 | 0.0155 | Holm-11 |
| UNSW Gradual Cov | Streaming River HAT | +7.03 | +0.84 | 8/0/2 | 0.0179 | 0.01953 | 0.1075/0.1172 | 0.0288 | BH-FDR only |
| UNSW Gradual Cov | Adaptive XGBoost (Ours) | -1.35 | -0.47 | 3/0/7 | 0.1362 | 0.19336 | 0.5447/0.7734 | 0.1816 | NS |
| UNSW Gradual Cov | Adaptive LightGBM (Ours) | -1.64 | -0.58 | 3/0/7 | 0.0767 | 0.06445 | 0.3833/0.3223 | 0.1054 | NS |
| UNSW Recurring | Static DL-IID (INT8) | +10.12 | +1.02 | 10/0/0 | 0.0064 | 0.00195 | 0.0514/0.0215 | 0.0115 | Holm-11 |
| UNSW Recurring | Static DL-IID + GA | +18.17 | +1.12 | 10/0/0 | 0.0038 | 0.00195 | 0.0375/0.0215 | 0.0075 | Holm-11 |
| UNSW Recurring | Static XGBoost | -0.84 | -0.22 | 4/0/6 | 0.4617 | 0.37500 | 1.0000/1.0000 | 0.5643 | NS |
| UNSW Recurring | Oracle ADWIN (DL-IID) | +0.32 | +1.09 | 9/0/1 | 0.0043 | 0.00977 | 0.0388/0.0684 | 0.0084 | Holm-11 |
| UNSW Recurring | Periodic K=4 (DL-IID) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Recurring | Streaming River HAT | +8.90 | +1.20 | 9/0/1 | 0.0024 | 0.00586 | 0.0267/0.0469 | 0.0056 | Holm-11 |
| UNSW Recurring | Adaptive XGBoost (Ours) | -1.42 | -0.63 | 2/0/8 | 0.0564 | 0.03711 | 0.3047/0.2227 | 0.0801 | NS |
| UNSW Recurring | Adaptive LightGBM (Ours) | -1.37 | -0.62 | 3/0/7 | 0.0621 | 0.04883 | 0.3047/0.2441 | 0.0868 | NS |
| UNSW Stationary | Static DL-IID (INT8) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Stationary | Static DL-IID + GA | +0.70 | +3.36 | 10/0/0 | 1.01e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Static XGBoost | -1.26 | -5.93 | 0/0/10 | 7.32e-09 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Oracle ADWIN (DL-IID) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Stationary | Periodic K=4 (DL-IID) | +0.55 | +2.44 | 10/0/0 | 1.42e-05 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Streaming River HAT | +1.40 | +2.54 | 10/0/0 | 1.04e-05 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Adaptive XGBoost (Ours) | -1.26 | -5.93 | 0/0/10 | 7.32e-09 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Adaptive LightGBM (Ours) | -1.30 | -5.31 | 0/0/10 | 1.91e-08 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |

*Note: W/T/L denotes Wins/Ties/Losses across 10 paired seeds. Exact Wilcoxon serves as the primary valid inference whenever Shapiro–Wilk rejects normality (p < 0.05).*


**Table 10. Ablation 1: Multi-seed drift detector complementarity reporting post-drift Macro-F1 (%) and mean adaptations in parentheses (5 seeds, 200 runs).**

| Detector | UNSW Stationary | UNSW Official | UNSW Pure Unseen | UNSW Sudden Cov | CICIDS2017 Natural |
| --- | --- | --- | --- | --- | --- |
| Hybrid LF | 93.74% (0.0) | 89.55% (1.0) | 94.85% (1.0) | 88.87% (1.0) | 56.00% (6.6) |
| KS Only | 93.74% (0.0) | 84.74% (0.0) | 94.85% (1.0) | 88.87% (1.0) | 54.61% (6.6) |
| PSI Only | 93.74% (0.0) | 84.74% (0.0) | 94.85% (1.0) | 88.87% (1.0) | 54.09% (7.0) |
| MMD Only | 93.74% (0.0) | 85.68% (0.2) | 94.60% (1.0) | 87.50% (0.8) | 57.61% (6.0) |
| Entropy Only | 93.74% (0.0) | 89.60% (1.2) | 93.88% (0.6) | 75.47% (0.6) | 51.56% (0.8) |
| Oracle ADWIN | 93.74% (0.0) | 89.55% (1.0) | 93.37% (0.0) | 88.87% (1.0) | 54.90% (6.0) |
| Periodic K4 | 93.22% (4.0) | 89.80% (4.0) | 94.47% (4.0) | 84.71% (4.0) | 56.64% (3.0) |
| Static None | 93.74% (0.0) | 84.74% (0.0) | 93.37% (0.0) | 70.32% (0.0) | 48.75% (0.0) |

*Note: Every single-statistic unsupervised detector exhibits at least one blind spot, whereas the hybrid label-free monitor achieves full cross-scenario coverage at 0.0% stationary FAR.*


**Table 11. Ablation 2: Unconfounded component isolation of replay, proximal L2 regularization, query selection, zero-label pseudo-labeling, and annotation budget (5 seeds, 120 runs).**

| Variant | UNSW Official F1 (%) | UNSW Sudden Cov F1 (%) | UNSW Recurring F1 (%) | Recurring Forgetting (%) | Budget B |
| --- | --- | --- | --- | --- | --- |
| Full Replay Prox Unc B300 | 89.55 ± 0.57 | 88.87 ± 2.24 | 90.06 ± 1.98 | 0.43 | 300 |
| No Replay KeepProx B300 | 89.70 ± 0.70 | 87.60 ± 2.68 | 88.41 ± 3.37 | 0.70 | 300 |
| KeepReplay NoProx B300 | 89.53 ± 0.55 | 88.89 ± 2.23 | 89.97 ± 2.02 | 0.51 | 300 |
| NoReplay NoProx B300 | 89.71 ± 0.70 | 87.59 ± 2.67 | 88.34 ± 3.45 | 0.59 | 300 |
| Random Query B300 | 89.55 ± 0.44 | 88.54 ± 2.40 | 89.52 ± 2.10 | 1.15 | 300 |
| ZeroLabel PseudoLabel | 87.64 ± 0.92 | 69.79 ± 24.36 | 79.42 ± 13.71 | 1.30 | 0 |
| Budget B100 | 88.39 ± 0.85 | 86.76 ± 4.75 | 88.42 ± 3.90 | 0.66 | 100 |
| Budget B600 | 90.46 ± 0.45 | 89.17 ± 2.49 | 90.20 ± 2.01 | 0.77 | 600 |

*Note: Class-balanced replay drives covariate (+1.27 pp, p = 0.0258) and recurring (+1.65 pp, 5/5 wins) stability; proximal λ = 10<sup>-3</sup> alters Macro-F1 by <0.1 pp (all NS); zero-label pseudo-labeling collapses on 5/5 seeds.*


**Table 12. Ablation 3: Controlled 100-flow explainability audit measuring within-explainer post-adaptation stability, cross-explainer LIME-versus-KernelSHAP rank agreement, and Top-5 deletion faithfulness (3 seeds).**

| Scenario | Comparison | Spearman rho | Kendall tau | Centered Pearson | Top-10 Jaccard | Top-5 Del. Drop (Stat→Adap) | Runtime / 100 Flows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| UNSW Official | LIME (Static vs Adapted) | 0.963 ± 0.007 | 0.857 ± 0.018 | 0.991 ± 0.009 | 0.778 ± 0.192 | 0.127 → 0.215 | 6.47 s |
| UNSW Official | SHAP (Static vs Adapted) | 0.936 ± 0.017 | 0.810 ± 0.027 | 0.989 ± 0.003 | 0.768 ± 0.087 | 0.227 → 0.246 | 19.11 s |
| UNSW Official | LIME vs SHAP (Adapted) | 0.412 ± 0.206 | 0.309 ± 0.138 | 0.443 ± 0.084 | 0.470 ± 0.118 | – | – |
| UNSW Sudden Cov | LIME (Static vs Adapted) | 0.953 ± 0.054 | 0.862 ± 0.086 | 0.992 ± 0.004 | 0.768 ± 0.087 | 0.198 → 0.291 | 11.58 s |
| UNSW Sudden Cov | SHAP (Static vs Adapted) | 0.910 ± 0.037 | 0.772 ± 0.051 | 0.961 ± 0.012 | 0.768 ± 0.087 | 0.212 → 0.299 | 23.38 s |
| UNSW Sudden Cov | LIME vs SHAP (Adapted) | 0.384 ± 0.093 | 0.266 ± 0.075 | 0.500 ± 0.119 | 0.508 ± 0.137 | – | – |

*Note: Static and Adapted models are audited on identical 100-flow balanced post-drift panels using the same 1,000-flow calibration background subset.*


**Table 13. Isolated nine-component latency profile measured on Apple M1 Pro ARM64 CPU (PyTorch 2.5.1 qnnpack INT8 backend; 20 warm-up iterations).**

| Component | Trials | Mean (ms) | Median (ms) | SD (ms) | p95 (ms) | p99 (ms) | ms / Flow | Flows / s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1a. INT8 Inference (LSTM-only, N=1500) | 30 | 10.58 | 7.99 | 8.61 | 19.60 | 42.51 | 0.0071 | 141,726 |
| 1b. INT8 Inference (Full, N=1500) | 30 | 11.83 | 11.23 | 3.23 | 14.46 | 23.76 | 0.0079 | 126,829 |
| 1c. INT8 Single-Flow Inference (N=1) | 200 | 0.40 | 0.36 | 0.10 | 0.57 | 0.84 | 0.3986 | 2,509 |
| 2. FP32 Representation Extraction (N=1500) | 30 | 8.81 | 7.22 | 5.16 | 19.28 | 23.99 | 0.0059 | 170,356 |
| 3. KS Drift Monitoring (42 features) | 30 | 74.40 | 74.41 | 0.97 | 75.65 | 76.83 | 0.0496 | 20,162 |
| 4. PSI Drift Monitoring (42 features) | 30 | 15.90 | 15.82 | 0.41 | 16.57 | 16.85 | 0.0106 | 94,360 |
| 5. MMD Drift Monitoring (m=300) | 30 | 12.41 | 9.57 | 10.04 | 26.25 | 47.61 | 0.0083 | 120,845 |
| 6. Entropy Monitoring (N=1500) | 30 | 0.04 | 0.03 | 0.02 | 0.08 | 0.09 | 0.0000 | 35,409,795 |
| 7. Complete Window Processing (N=1500) | 30 | 231.71 | 232.55 | 29.33 | 277.31 | 292.05 | 0.1545 | 6,474 |
| 8. Adaptation Fine-Tuning (B=300, 6 ep) | 12 | 281.91 | 272.83 | 36.09 | 339.31 | 367.43 | – | – |
| 9a. Re-Quantization & Swap (LSTM INT8) | 12 | 6.62 | 6.61 | 1.04 | 8.15 | 8.43 | – | – |
| 9c. Total Adaptation + Atomic Swap | 12 | 288.52 | 279.19 | 35.58 | 344.87 | 372.98 | – | – |

*Note: The gap between the sum of isolated stages (122.14 ms) and sequential end-to-end window execution (231.71 ms) exposes ≈109.6 ms of PyTorch/SciPy CPU thread-pool contention.*


## Figure captions

**Fig. 1.** Architecture of the model-agnostic, label-free drift-monitoring and selective-adaptation framework. The inline path runs test-first inference and stationary-calibrated monitoring without ground-truth labels. When drift is confirmed, the alarm-gated path updates any pluggable lightweight classifier (INT8 DNN-BiLSTM, XGBoost, or LightGBM) using bounded querying (B = 300) and class-balanced replay, while post-hoc explainability audits run strictly offline.

**Fig. 2.** Post-drift Macro-F1 (%) with 95% confidence intervals across all 12 models and 8 evaluation scenarios (n = 10 random seeds). Asterisks mark backbones paired with the proposed label-free hybrid monitor and selective replay loop.

**Fig. 3.** Three-way size, label-budget, and accuracy Pareto frontier across all 12 models: (a) serialized model footprint (KB, log scale) versus mean non-stationary Macro-F1 across the seven drift regimes; (b) mean annotation budget versus mean Macro-F1 across the two natural shifts (CICIDS2017 Multi-Day and UNSW Official Shift).

**Fig. 4.** Seed-42 prequential Macro-F1 trajectories under natural capture and temporal shifts: (a) UNSW Official Shift and (b) CICIDS2017 Natural Multi-Day, highlighting Thursday WebAttacks minority FNR and the Friday PortScan divergence between neural and tree backbones.

**Fig. 5.** Controlled diagnostic drift regimes: (a) de-confounded UNSW Pure Unseen Attacks (zero covariate shift) versus compound UNSW Unseen + Covariate (intensity 0.55; 10-seed means with 95% CIs); (b) UNSW Gradual Covariate confirming zero pre-drift alarms prior to window w = 6 and smooth adaptation across the raised-cosine ramp.

**Fig. 6.** Ablation 1 heatmap (5 seeds) showing cross-scenario drift-detector complementarity. Every single-statistic unsupervised monitor suffers at least one clear blind spot, whereas the hybrid label-free monitor covers all five regimes at 0.0% stationary false alarms.

**Fig. 7.** Ablation 2 component isolation and negative feature-selection finding: (a) 5-seed isolation of class-balanced replay, proximal L2 anchoring, query selection, and zero-label pseudo-labeling; (b) 10-seed comparison showing that static GA wrapper pruning lowers Macro-F1 across all 8 scenarios.

**Fig. 8.** Ablation 3 controlled 100-flow explainability audit across 3 seeds: (a) strong within-explainer post-adaptation stability contrasted with low-to-moderate cross-explainer LIME-versus-KernelSHAP rank agreement; (b) Top-5 deletion faithfulness gains after adaptation for both explainers.

**Fig. 9.** Isolated nine-component latency profile on Apple M1 Pro ARM64 CPU: (a) per-window execution (231.71 ms end-to-end, dominated by SciPy KS loops and CPU thread contention); (b) single-flow INT8 inference (0.40 ms) compared with shadow fine-tuning (281.91 ms) and atomic INT8 model swap (6.62 ms).


## Highlights

- Model-agnostic label-free drift monitor and selective replay for lightweight NIDS.
- Verified across 1,287 prequential runs with 100/100 zero-leakage certificates.
- Maps size–labels–accuracy Pareto frontier across INT8 DNN-BiLSTM, XGB, and LGB.
- Hybrid monitoring removes single-detector blind spots at 0.0% stationary FAR.
- Exposes GA pruning harm, pseudo-label collapse, and LIME-vs-SHAP disagreement.
