# A Model-Agnostic Framework for Drift Detection and Selective Adaptation in Lightweight Network Intrusion Detection Systems

[Author 1 Full Name]<sup>1</sup>*, [Author 2 Full Name]<sup>1</sup>, [Author 3 Full Name]<sup>1</sup>  
<sup>1</sup> [Department, Institution, City, Country]  
*Corresponding author: [email address] | ORCID: [0000-0000-0000-0000, if available]  

## Abstract

Lightweight network intrusion detection systems (NIDS) increasingly rely on compact neural models or compressed tree ensembles to meet tight memory and latency budgets. However, static models trained offline degrade sharply when network traffic evolves across capture sessions or emerging attack families, while practical deployments rarely provide immediate ground-truth labels for supervised drift monitoring. This paper presents a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework that decouples distribution-shift detection and continual model updating from the underlying classifier backbone. The framework combines stationary-calibrated input-space (Kolmogorov–Smirnov and Population Stability Index), representation-space (unbiased RBF-kernel Maximum Mean Discrepancy, where latent embeddings exist), and output-space (predictive entropy) statistics inside a cooldown-gated trigger that queries a bounded annotation budget (B = 300 flows per alarm) and updates the classifier via class-balanced experience replay. We evaluate the framework across 1,287 prequential runs (10 random seeds × 8 stationary and non-stationary scenarios × 12 models, plus 320 unconfounded ablations, 6 controlled 100-flow explainability audits, and an isolated 9-component latency profile) on UNSW-NB15 and CICIDS2017 under programmatically verified five-way disjoint splits (100/100 zero-overlap certificates). Rather than claiming universal neural superiority, our results establish an explicit size–labels–accuracy Pareto frontier: pairing our framework with an INT8-quantized DNN-BiLSTM backbone (A-DL-IID, 132.7–150.7 KB) yields unanimous 10/10-seed gains over static neural baselines across all seven drift scenarios (+1.50 to +32.42 percentage points), maintains 0.0% stationary false alarms, and leads or ties on unseen-attack regimes (94.81% pure unseen; 93.52% unseen+covariate) using 300 labels. Simultaneously, plugging gradient-boosted trees into the exact same framework (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) significantly outperforms A-DL-IID on heterogeneous multi-day and official capture shifts (+7.63 to +8.66 percentage points on CICIDS2017; +2.91 to +2.93 percentage points on UNSW official, global Holm-88 p ≤ 0.00485) at 1.3×–3.0× larger footprint. Unconfounded ablations further show that hybrid monitoring eliminates single-detector blind spots, class-balanced replay drives covariate and recurring stability whereas proximal L2 anchoring (λ = 10<sup>-3</sup>) is negligible (<0.1 percentage points), static genetic-algorithm feature pruning degrades shift robustness across all eight scenarios (-0.16 to -13.74 percentage points), zero-label pseudo-labeling collapses on 5/5 seeds, and LIME versus KernelSHAP exhibit low cross-explainer rank agreement (Spearman ρ = 0.384–0.412) despite strong individual post-adaptation stability (ρ = 0.910–0.963).


## Keywords

Concept drift; Network intrusion detection; Lightweight machine learning; Dynamic quantization; Label-free drift detection; Experience replay; Explainable artificial intelligence


## 1. Introduction

Machine learning (ML) and deep learning (DL) have become central to modern network intrusion detection systems (NIDS) tasked with identifying malicious traffic across enterprise, edge, and resource-constrained network environments [1,12,42]. To satisfy strict memory and latency ceilings on network gateways, recent studies have prioritized compact architectures—including quantized hybrid deep neural network–bidirectional long short-term memory (DNN-BiLSTM) classifiers [1–3], lightweight convolutional-recurrent hybrids [4–6], compact gateway neural networks [8], and pruned or distilled detectors [10,11]. Notably, Khan et al. [1] proposed DL-IID, combining genetic-algorithm (GA) wrapper feature selection, a compact DNN-BiLSTM, post-training INT8 dynamic quantization (≈108–151 KB), and LIME explainability.

Despite strong accuracy on stationary test splits, offline-trained NIDS exhibit a well-documented operational vulnerability: real network traffic is inherently non-stationary [15,16,30,31]. Application churn, routing updates, day-to-day workload shifts, and emerging attack families continually alter both the input feature distribution P<sub>t</sub>(X) (covariate or virtual drift) and the conditional threat boundary P<sub>t</sub>(Y | X) (real concept drift). When static models are deployed without adaptation, post-drift Macro-F1 degrades sharply—by 4.7 to 32.4 percentage points (pp) on neural models and up to 22.9 pp on static tree ensembles in our multi-day and controlled evaluations.

Prior drift-adaptation literature addresses parts of this problem but leaves four critical gaps unresolved. First, classical streaming detectors such as ADWIN [17], DDM, and Hoeffding Adaptive Trees (HAT) [47] assume continuous, immediate ground-truth error feedback [19,20,31], whereas analyst verification in Security Operations Centers (SOCs) is expensive and delayed [30]. Second, unsupervised drift-detector benchmarks [22] demonstrate that individual statistics—such as Kolmogorov–Smirnov (KS) ensembles [27], Equal-Intensity k-Means [21], or Maximum Mean Discrepancy (MMD) [35,46]—each suffer severe blind spots under specific shift modalities, yet NIDS studies rarely evaluate input, representation, and output-confidence signals side-by-side under unified stationary false-alarm calibration. Third, recent adaptive NIDS proposals—including contrastive autoencoders (AOC-IDS [24]), representation alignment (ReCDA [25]), multi-agent online deep learning [26], gated virtual-vs-real filtering (GDD-MKA [33]), LoRA-adapted recurrent autoencoders [34], and continual replay frameworks (DRIFT-CL [32], Guo et al. [28])—tightly couple adaptation to a single neural architecture while omitting fair comparisons against equivalently adapted gradient-boosted decision trees (XGBoost [43], LightGBM [44]) or suffering from evaluation leakage across calibration, replay, and stream splits [30,39]. Fourth, lightweight NIDS evaluations often report single-flow inference latency while overlooking windowed monitoring latency, CPU thread contention, re-quantization swap cost, and whether post-hoc explanations (LIME [36], KernelSHAP [45]) remain faithful or mutually consistent after adaptation [37,38].

The objective of this study is to design, formalize, and rigorously audit a model-agnostic, label-free drift-monitoring and selective-adaptation framework that drives heterogeneous lightweight NIDS backbones (quantized DNN-BiLSTM, XGBoost, and LightGBM) under strict zero-leakage prequential evaluation. We explicitly distinguish our methodological/analytical contributions from our systems/engineering contributions:

- **Model-agnostic label-free monitoring and selective-adaptation formulation:** We formalize a stationary-calibrated, cooldown-gated hybrid monitor (KS, PSI, unbiased RBF-kernel MMD<sup>2</sup>, and predictive entropy) paired with bounded querying (B = 300) and class-balanced experience replay that interfaces identically with quantized neural and gradient-boosted tree backbones.
- **Empirical proof of detector complementarity and the size–labels–accuracy Pareto frontier:** Across 10 random seeds and 8 cleanly separated scenarios (960 comparative runs + 200 detector ablations), we show that hybrid monitoring eliminates single-detector blind spots at 0.0% stationary false-alarm rate (FAR), and that adaptive GBDTs lead on heterogeneous tabular shifts (+2.9 to +8.7 pp) whereas A-DL-IID defines the ultra-compact (132.7–150.7 KB), minimum-UNSW-label (300 labels) Pareto corner.
- **Unconfounded negative and mechanistic design findings:** Through isolated ablations (120 component runs + 6 controlled 100-flow XAI audits), we prove that offline GA feature pruning harms shift robustness across all eight scenarios, zero-label pseudo-labeling consistently collapses, proximal L2 regularization (λ = 10<sup>-3</sup>) is redundant once replay is active, and LIME versus KernelSHAP exhibit low cross-explainer rank agreement despite high within-explainer post-adaptation stability.
- **Zero-leakage prequential harness and isolated nine-component latency profile (systems contribution):** We engineer a five-way stratified disjoint splitting protocol verified by 100/100 runtime zero-leakage certificates and isolate every inline, monitoring, fine-tuning, and atomic INT8 swap latency component on Apple M1 Pro ARM64 hardware.

## 2. Materials and methods


### 2.1. Study design and data sources

This study employs a strictly prequential (test-then-detect-then-adapt) streaming evaluation design [15] across two public enterprise/mixed network-flow benchmarks: UNSW-NB15 [40] and CICIDS2017 [41]. UNSW-NB15 comprises an official training capture (175,341 flows; 68.06% attack across nine attack families) and an official testing capture (82,332 flows; 55.06% attack) collected under distinct session distributions. CICIDS2017 provides multi-day chronological packet-flow captures spanning Tuesday benign/brute-force activity, Wednesday DoS/Heartbleed, Thursday WebAttacks, Friday DDoS, and Friday PortScan. Both datasets are public-use, anonymized benchmark datasets containing no personally identifiable human-subject data. We explicitly bound our claims to enterprise and general tabular network-flow benchmarks; native IoT protocol telemetry (e.g., MQTT, CoAP, Zigbee, or Modbus) is out of scope of the present experimental dataset and designated as required future work.


### 2.2. Features, target definitions, and drift scenarios

The classification target is binary intrusion detection: y ∈ {0, 1}, where 0 denotes Benign traffic and 1 denotes Attack traffic. After removing identifier, timestamp, and target-leakage columns, UNSW-NB15 retains 42 numeric and categorical-encoded tabular flow features, and CICIDS2017 retains 78 flow-level features. To avoid confounding unseen-attack emergence with session shifts or synthetic feature perturbations, we construct eight cleanly separated evaluation scenarios:

- **UNSW_stationary:** 18 non-overlapping in-distribution windows (1,500 flows each) drawn from the held-out UNSW stream pool to quantify stationary false-alarm rate.
- **UNSW_natural_official_shift:** Windows w = 0..5 from the UNSW training stream pool followed by w = 6..17 from the official UNSW testing capture (natural inter-capture shift).
- **CICIDS2017_natural_multiday:** Initialized strictly on Tuesday plus the first 70% of Wednesday (76,499 flows), then evaluated chronologically across 15 windows of 2,000 flows: Wednesday final 30% (Wed_InDist, w = 0..2), Thursday WebAttacks (w = 3..6), Friday DDoS (w = 7..10), and Friday PortScan (w = 11..14).
- **UNSW_pure_unseen_attacks:** Trained only on Normal traffic plus five known families (Generic, Exploits, Fuzzers, DoS, Reconnaissance; 147,577 flows); windows w = 6..17 inject four held-out families (Analysis, Backdoor, Shellcode, Worms; 27,764 flows) drawn from the same capture with strictly zero synthetic covariate perturbation (cov = 0.0).
- **UNSW_unseen_plus_covariate:** Same de-confounded unseen-attack partition paired explicitly with a 0.55-intensity covariate shift at w = 6 to isolate compound shift effects.
- **UNSW_pure_sudden_covariate:** Abrupt feature-location and scale shift introduced at w = 6 across non-overlapping stream-pool windows.
- **UNSW_gradual_covariate:** Strictly 0.0 drift intensity for all w < 6, ramping smoothly via a raised-cosine schedule across w = 6..12.
- **UNSW_recurring_regime:** Alternating feature regimes A → B → A → B every four windows to quantify backward catastrophic forgetting.

### 2.3. Data preprocessing

Every raw record is assigned a globally unique 64-bit sample_id prior to partitioning. Explicit leakage-prevention guards assert that identifier and target columns (id, label, attack_cat, Flow ID, Source/Destination IP, Timestamp) are stripped before preprocessing. Non-finite values (Inf/NaN) in CICIDS2017 flow rates are replaced with finite medians learned strictly on the training split. Categorical UNSW fields (proto, service, state) are ordinal-encoded with explicit unknown-category handling, and continuous features are standardized (zero mean, unit variance) using TabularIDSPreprocessor fitted exclusively on the isolated training partition (train). All downstream splits (val, ref_cal, replay_init, stream_pool, and external captures) are transformed strictly using the frozen training-split statistics, reconciling exact flow totals across partitions as summarized in Table 1.


### 2.4. Drift detection and selective adaptation framework

Consider a stream of non-overlapping unlabeled flow windows W<sub>w</sub> = {x<sub>w,i</sub>}<sub>i=1..Nw</sub>. Any classifier backbone exposing three primitives—predict_proba(X), optional extract_embeddings(X), and adapt(X<sub>mix</sub>, y<sub>mix</sub>)—plugs directly into our framework (Figure 1). We instantiate three lightweight backbones: (i) A-DL-IID, preserving the compact DNN-BiLSTM architecture of [1] (FC(d→128) → ReLU → Dropout(0.2) → FC(128→64) → ReLU → BiLSTM(64×2) → FC(128→2), corrected to output raw logits for numerically stable cross-entropy loss) with PyTorch INT8 dynamic quantization on nn.LSTM via qnnpack (132.7–150.7 KB); (ii) Adaptive XGBoost (max_depth = 6, n_estimators = 150, learning_rate = 0.1; 170.8–250.8 KB under drift) [43]; and (iii) Adaptive LightGBM (num_leaves = 31, n_estimators = 150, learning_rate = 0.1; 379.3–408.4 KB under drift) [44].

At each window w, inference executes first on the active model before any drift check or update (strict test-first evaluation). The label-free hybrid monitor computes up to four complementary shift statistics against reference state R<sub>w</sub>: (1) top-k mean two-sample Kolmogorov–Smirnov distance s<sub>KS</sub>(w) across k = min(5, d) most-shifted features; (2) top-k mean Population Stability Index s<sub>PSI</sub>(w) over reference decile bins with Laplace smoothing ε = 10<sup>-6</sup>; (3) unbiased RBF-kernel Maximum Mean Discrepancy s<sub>MMD</sub>(w) [46] over m = 300 subsampled penultimate embeddings Z<sub>w</sub> (computed for neural backbones and omitted gracefully for tree backbones); and (4) standardized mean predictive entropy excursion s<sub>Ent</sub>(w) = |H̄<sub>w</sub> − μ<sub>H</sub>| / (σ<sub>H</sub> + 10<sup>-4</sup>).

To guarantee uniform false-alarm control without manual per-dataset threshold tuning, each active statistic m ∈ A is calibrated prior to deployment over B<sub>cal</sub> = 20 disjoint stationary sub-windows drawn from ref_cal, establishing conservative upper bounds τ<sub>m</sub> = μ<sub>m</sub><sup>cal</sup> + κ·σ<sub>m</sub><sup>cal</sup> with calibrated floors. The hybrid composite drift score is the normalized max-fusion across active statistics:

> S<sub>w</sub>  =  max<sub>m ∈ A</sub> ( s<sub>m</sub>(w) / τ<sub>m</sub> )  (1)

An adaptation alarm fires if and only if S<sub>w</sub> > 1.0 and elapsed windows since the previous adaptation satisfy c<sub>w</sub> ≥ L<sub>cd</sub> (L<sub>cd</sub> = 2). Upon alarm, the system requests oracle labels for a bounded budget of B = 300 flows selected via uncertainty-stratified querying (70% highest predictive entropy near the decision boundary, 30% uniform coverage) and inserts them into a fixed-capacity class-balanced reservoir replay buffer M (capacity M = 4,000, balanced equally between Benign and Attack reservoirs). For updating, ⌊r·B⌋ = 450 replay flows (r = 1.5) are combined with the 300 newly queried flows. For A-DL-IID, the FP32 shadow network is fine-tuned for 6 epochs (Adam, η = 5 × 10<sup>-4</sup>, batch size 64) with optional proximal L2 anchoring (λ/2)||θ − θ<sub>prev</sub>||<sub>2</sub><sup>2</sup> (λ = 10<sup>-3</sup>), dynamically re-quantized to INT8, and atomically swapped into the inference slot. For Adaptive XGBoost and Adaptive LightGBM, the tree ensemble is refitted over the updated replay buffer with up-weighted newly queried flows under identical trigger timings and budgets. Critically, when refreshing R<sub>w+1</sub> after adaptation, we enforce reset_cooldown = False and preserve_calibrated_ent_std = True so the calibrated entropy scale σ<sub>H</sub> does not collapse onto a single post-adaptation window, eliminating consecutive-trigger storms.


### 2.5. Model training and validation

Training-capture records are partitioned into five strictly disjoint stratified subsets: train (60% UNSW / 70% CICIDS init), val (10% / 14%, early stopping only), ref_cal (5% / 8%, unlabeled drift calibration), replay_init (5% / 8%, initial replay seeding), and stream_pool (20% UNSW; strictly chronological future captures for CICIDS2017). Runtime assertions verify pairwise zero overlap across all five splits and zero duplicate sample_ids across all evaluation windows, writing auditable certificates for every run (100/100 PASS).

We benchmark 12 models across 10 independent random seeds (42, 100, 202, 303, 404, 505, 606, 707, 808, 909; 960 comparative runs): our three framework-integrated models (A-DL-IID, Adaptive XGBoost, Adaptive LightGBM), two neural adaptation baselines (Oracle ADWIN using 100% supervised error feedback; Periodic retraining every K = 4 windows), a fully trained streaming tree baseline (Streaming River HAT [47,48] initialized on 100% of train with 150 online labels/window), and six static baselines (Static DL-IID INT8, Static DL-IID + GA INT8, Static MLP, Static RandomForest, Static XGBoost, Static LightGBM). We additionally execute 320 unconfounded 5-seed ablation runs (200 detector-complementarity runs in Ablation 1; 120 component-isolation runs in Ablation 2 isolating replay, proximal regularization, querying, pseudo-labeling at τ = 0.90, and budgets B ∈ {100, 300, 600}), 6 controlled 100-flow XAI audits across 3 seeds (Ablation 3), and an isolated 9-component latency benchmark, totaling 1,287 verified runs.


### 2.6. Evaluation metrics and statistical analysis

Because NIDS traffic exhibits severe class imbalance and shifting attack priors, post-drift Macro-F1 is our primary predictive metric, supplemented by Accuracy, False Positive Rate (FPR), False Negative Rate (FNR), total queried labels, stationary false-alarm count, serialized model footprint (KB), and per-component latency (ms). For offline XAI auditing (Ablation 3), Static and Adapted models are evaluated on identical 100-flow balanced unseen post-drift panels (50 Benign, 50 Attack) and identical ref_cal[:1000] backgrounds using Spearman ρ, Kendall τ, mean-centered Pearson r, Top-10 Jaccard overlap, and Top-5 deletion faithfulness (mean predicted-class probability drop upon masking the top-5 attributed features to background means).

Across all 88 paired comparative tests (A-DL-IID vs. 11 baselines × 8 scenarios, n = 10 seeds), we report 95% confidence intervals, paired Student's t-tests (df = 9), exact two-sided Wilcoxon signed-rank tests (minimum exact p = 2/2<sup>10</sup> = 0.001953), Shapiro–Wilk normality diagnostics, bias-corrected Hedges' g<sub>z</sub>, within-scenario Holm–Bonferroni correction (Holm-11) [49], global Holm–Bonferroni correction across all 88 tests (Holm-88), and global Benjamini–Hochberg false discovery rate (FDR) q-values [50]. Whenever Shapiro–Wilk rejects normality (p < 0.05, observed in 14/88 tests due to static-model collapse tails), exact Wilcoxon serves as the primary valid inference.


### 2.7. Reproducibility and software

All 1,287 runs and isolated warm-up-stabilized latency profiles (20 warm-up runs; 30–200 timed trials) were executed on an Apple M1 Pro workstation (8-core ARM64 CPU, 16 GB RAM, macOS 15.7.7) using Python 3.11.13, PyTorch 2.5.1 (qnnpack INT8 backend), XGBoost 2.1.4, LightGBM 4.7.0, River 0.22.0, SciPy, scikit-learn, LIME 0.2.0.1, and SHAP 0.47.2. All source code, frozen v2 result tables, statistical tests, publication figure generators, and four interactive Google Colab / VS Code notebooks are publicly archived at https://github.com/aravindjey/A-DL-IID (verified code hash 029fe4e5bad65c99; 11/11 automated unit and leakage tests passing).


## 3. Results


### 3.1. Dataset and stream characteristics

Table 1 summarizes the five-way disjoint partitions and stream compositions across UNSW-NB15 and CICIDS2017. All 100 runtime leakage-audit certificates across all 10 seeds passed with exactly 0 split overlaps and 0 inter-window sample duplicates. In UNSW-NB15, the official capture exhibits a pronounced natural prior and attack-family shift relative to training (attack share drops from 68.06% in the 175,341-flow training capture to 55.06% in the 82,332-flow testing capture). In CICIDS2017, attack proportions fluctuate sharply across chronological days—from 23.09% in the Tuesday + early Wednesday initialization block and 4.28% in Wednesday's tail (Wed_InDist) to rare minority attacks on Thursday WebAttacks, high-volume bursts on Friday DDoS, and short-duration probes on Friday PortScan. Across all 1,287 runs, zero consecutive-adaptation violations occurred.


### 3.2. Overall comparative model performance

Table 2 and Figure 2 present post-drift Macro-F1 across all 12 models and 8 scenarios (10 seeds), Table 3 and Figure 3 summarize the three-way size–labels–accuracy Pareto trade-offs, and Table 4 reports key paired statistical tests from the full 88-test matrix. Across the 88 comparisons, A-DL-IID achieves 26 statistically significant global Holm-88 wins (43 within-scenario Wilcoxon Holm-11 wins) against static, periodic, and streaming baselines, with 9 global Holm-88 losses occurring exclusively against our larger adaptive GBDT instantiations and static tree ensembles under specific tabular regimes.

Within the neural family, A-DL-IID (132.7–150.7 KB) outperforms Static DL-IID (INT8), Static DL-IID + GA, and Static MLP on 10/10 seeds across all seven non-stationary scenarios (+1.50 to +32.42 pp; all significant via exact Wilcoxon Holm-11 p = 0.0215), lifting mean non-stationary Macro-F1 from 76.96% (Static DL-IID) to 85.77% (+8.81 pp) while maintaining 0.0% stationary false alarms (93.71% Macro-F1 on UNSW_stationary; 0.0 adaptations). On UNSW_gradual_covariate (Figure 5b), A-DL-IID records 0.0 pre-drift alarms before w = 6, uses 900 total labels (3.0 triggers), and significantly beats Oracle ADWIN (+1.86 pp, 10/10 wins, global Holm-88 p = 0.00493). On UNSW_pure_unseen_attacks (Figure 5a), A-DL-IID (94.81%) ties Adaptive XGBoost (94.85%, p = 0.760) and significantly beats Oracle ADWIN (93.31%, global Holm-88 p = 0.00059, as ADWIN fails to trigger on 10/10 seeds), reducing post-drift FPR from 10.56% to 5.99% using half the labels of adaptive GBDTs (300 vs. 600–780). On compound UNSW_unseen_plus_covariate, static XGBoost (84.35%) and LightGBM (83.07%) collapse while A-DL-IID (93.52%) matches or leads all 12 models using 300 labels.

The Pareto frontier (Table 3, Figure 3) cleanly separates operational regimes: Static MLP (56.5–74.5 KB) defines the zero-label minimum-size boundary (77.87% mean non-stationary F1); A-DL-IID (132.7–150.7 KB, 759 mean drift labels) defines the ultra-compact adaptive knee (85.77% non-stationary F1, 0.0 stationary alarms); Adaptive XGBoost (170.8–250.8 KB, 926 mean labels) advances non-stationary F1 to 88.08% (78.03% mean natural shifts); and Adaptive LightGBM (379.3–408.4 KB, 973 mean labels) reaches 88.23% (78.56% mean natural shifts). Both Streaming River HAT (5.49–9.11 MB, 2,636 mean labels, 79.96% non-stationary F1) and Static RandomForest (2.81–19.22 MB, 84.11%) are strictly Pareto-dominated.


### 3.3. Backbone-specific and natural-shift performance

Applying our exact label-free Hybrid monitor and class-balanced replay loop to GBDT backbones produces dramatic recovery over their static counterparts: Adaptive XGBoost gains +18.21 pp on CICIDS2017 (45.54% → 63.75%) and +5.33 pp on UNSW Official (86.99% → 92.32%), while Adaptive LightGBM gains +22.92 pp on CICIDS2017 (41.85% → 64.77%) and +5.30 pp on UNSW Official (87.04% → 92.34%). Consequently, both Adaptive XGBoost and Adaptive LightGBM significantly outperform A-DL-IID on CICIDS2017_natural_multiday (63.75% and 64.77% vs. 56.12%, 0/10 wins for A-DL-IID, global Holm-88 p = 0.00485 and 0.00014) and UNSW_natural_official_shift (92.32% and 92.34% vs. 89.41%, global Holm-88 p = 0.00014 and 0.00036). On CICIDS2017, A-DL-IID (56.12%) does not statistically outperform Oracle ADWIN (54.92%, p = 0.145), Periodic K = 4 (55.62%, p = 0.594), or full-train Streaming River HAT (55.81%, p = 0.763), though A-DL-IID significantly beats River HAT across all seven UNSW scenarios (+1.40 to +8.90 pp) at 45×–68× smaller size.

Inspecting per-day trajectories on CICIDS2017 (Figure 4b) isolates the exact mechanism behind the GBDT advantage. On Thursday WebAttacks (rare minority attacks where Accuracy exceeds 98.3% yet FNR remains 52.2–55.0%), A-DL-IID (61.33%) slightly edges Adaptive XGBoost (59.93%) and Adaptive LightGBM (60.30%). On Friday DDoS, A-DL-IID (79.44%, FNR 9.6%) nearly matches both adaptive GBDTs (80.39–80.50%). The entire −7.6 to −8.7 pp aggregate deficit occurs on Friday PortScan, where axis-aligned tree splits rapidly isolate ultra-short scan flows from B = 300 queried samples (51.6–51.9% F1, FNR 74.4–75.0%), whereas six epochs of low-learning-rate neural fine-tuning mixed 1.5:1 with historical replay fail to shift the DNN-BiLSTM boundary (27.2% F1, FNR 100%). On UNSW Official (Figure 4a), a single alarm at w = 6 with 300 labels reduces A-DL-IID post-drift FPR by over 10 pp relative to Static DL-IID.


### 3.4. Operational latency and resource footprint analyses

Table 8 and Figure 9 report isolated warm-up-stabilized latencies across all nine pipeline stages on Apple M1 Pro ARM64. Single-flow INT8 inference requires 0.40 ms (median 0.36 ms, p95 0.57 ms; 2,509 flows/s), and batched INT8 classification over N = 1,500 flows takes only 10.58 ms (0.0071 ms/flow; 141,726 flows/s). FP32 representation extraction takes 8.81 ms, PSI monitoring 15.90 ms, MMD monitoring 12.41 ms, and entropy monitoring 0.04 ms, whereas SciPy's per-feature KS loop requires 74.40 ms across 42 features. Although the sum of isolated stages is 122.14 ms, end-to-end sequential window execution requires 231.71 ms (0.1545 ms/flow; 6,474 flows/s), exposing ≈109.6 ms of OpenMP/GCD CPU thread-pool contention when PyTorch and SciPy alternate inside a single process. When drift is confirmed, shadow FP32 fine-tuning (B = 300, 6 epochs) completes in 281.91 ms and dynamic INT8 re-quantization plus atomic model swap takes just 6.62 ms (288.52 ms total).


### 3.5. Sensitivity, ablation, and explainability analyses

**Ablation 1 — Drift detector complementarity (Table 5, Figure 6):** Across 5 seeds and 5 scenarios (200 runs), every individual label-free statistic suffers at least one severe blind spot. KS_Only and PSI_Only completely miss UNSW_natural_official_shift (0.0 triggers, 84.74% vs. 89.55% for Hybrid_LF, −4.82 pp, p = 0.0004), and MMD_Only misses 4/5 UNSW Official seeds (85.68%, −3.87 pp, p = 0.0078). Conversely, Entropy_Only detects UNSW Official (89.60%) but fails on UNSW Sudden Covariate (75.47%, 0.6 triggers), UNSW Pure Unseen (93.88%, p = 0.0183), and CICIDS2017 (51.56%, 0.8 triggers). Supervised Oracle_ADWIN misses UNSW Pure Unseen entirely (0.0 triggers, −1.47 pp, p = 0.0006), while Periodic_K4 wastes 1,200 stationary labels and degrades stationary F1 (−0.52 pp, p = 0.0033). Hybrid_LF is the sole label-free detector covering all five regimes at 0.0% stationary FAR, though MMD_Only edges Hybrid_LF non-significantly on CICIDS2017 (57.61% vs. 56.00%, p = 0.240).

**Ablation 2 — Unconfounded component isolation and negative GA pruning finding (Table 6, Figure 7):** Isolating class-balanced replay (Full vs. No_Replay_KeepProx across 5 seeds) confirms meaningful gains under covariate shift (+1.27 pp, 5/5 wins, p = 0.0258) and recurring drift (+1.65 pp, 5/5 wins, p = 0.0623; reducing recurring forgetting from 0.70% to 0.43%), with no benefit on one-way UNSW Official shift (−0.15 pp, NS). Removing proximal L2 anchoring (KeepReplay_NoProx) alters Macro-F1 by less than 0.1 pp (−0.02 to +0.09 pp, all p ≥ 0.17), demonstrating negligible marginal effect once replay is present. Uncertainty-stratified querying provides at most a small, non-significant edge (0.00 to +0.54 pp, p ≥ 0.055) over uniform random querying at B = 300 while lowering recurring forgetting (0.43% vs. 1.15%). Zero-label high-confidence pseudo-labeling (τ = 0.90) loses on 5/5 seeds across all three ablated scenarios and collapses under covariate shift (69.79 ± 24.36%) due to confirmation bias. Sensitivity across label budgets shows monotonic gains from B = 100 (86.76–88.42%) to B = 300 (88.87–90.06%) and diminishing returns at B = 600 (+0.91 pp on UNSW Official, p = 0.0208; +0.14–0.30 pp NS elsewhere). Finally, across all 8 scenarios and 10 seeds (Figure 7b), static GA wrapper feature pruning (Static DL-IID + GA, retaining 9 features on UNSW Full, 8 on UNSW Known, and 30 on CICIDS2017) underperforms full-feature Static DL-IID everywhere (−0.16 to −13.74 pp), proving that offline pruning strips redundant features needed to buffer covariate shift.

**Ablation 3 — Controlled 100-flow XAI audit (Table 7, Figure 8):** Evaluating Static and Adapted INT8 models on identical 100-flow post-drift panels and identical ref_cal[:1000] backgrounds across 3 seeds demonstrates strong within-explainer stability after adaptation for both LIME (Spearman ρ = 0.963 on UNSW Official, 0.953 on UNSW Sudden; centered Pearson r = 0.991–0.992) and KernelSHAP (ρ = 0.936 and 0.910; r = 0.961–0.989), anchored consistently on TTL and state-tracking flow features (dttl, sttl, ct_state_ttl, swin, is_sm_ips_ports). Top-5 deletion faithfulness improves after adaptation for both explainers (LIME: 0.127 → 0.215 on Official, 0.198 → 0.291 on Sudden; KernelSHAP: 0.227 → 0.246 and 0.212 → 0.299). However, cross-explainer rank agreement between LIME and KernelSHAP on the exact same adapted model and flows is weak-to-moderate (Spearman ρ = 0.412 on Official, 0.384 on Sudden; Top-10 Jaccard = 0.470–0.508), and explaining 100 flows requires 6.5–11.6 s (LIME) or 19.1–23.4 s (KernelSHAP)—confirming post-hoc XAI belongs strictly offline.


## 4. Discussion

Our multi-seed, zero-leakage empirical audit reframes how drift-resilient lightweight NIDS should be designed and evaluated. Whereas prior lightweight IDS work focused primarily on compressing static neural architectures [1–3,10] or proposing standalone adaptive neural pipelines without adaptive tree baselines [24–26,32–35], our results demonstrate that decoupling label-free drift monitoring and class-balanced replay from the classifier backbone unlocks major gains across both neural and tree families while exposing clear, quantifiable trade-offs.

Four actionable deployment guidelines follow directly from our evidence. First, practitioners should select the classifier backbone along the Pareto frontier according to hardware and annotation constraints: when memory is tightly capped below 160 KB or discrete-shift labeling budgets are minimal (300 labels), A-DL-IID (132.7–150.7 KB) provides substantial recovery over static neural baselines, avoids ADWIN's blind spot on pure unseen attacks, and swaps models atomically in 6.62 ms; when 170–410 KB is available and heterogeneous tabular shifts dominate, plugging XGBoost or LightGBM into our exact same framework yields +2.9 to +8.7 pp higher Macro-F1 without requiring neural embedding extraction. Second, static wrapper GA feature pruning should be avoided in non-stationary deployments: saving 16–24 KB cost up to 13.74 pp of Macro-F1 under sudden shift. Third, engineering effort should prioritize class-balanced replay and calibrated hybrid triggers rather than complex parameter regularization (proximal λ = 10<sup>-3</sup> was statistically negligible) or unsafe zero-label self-training. Fourth, both windowed KS monitoring (74.4 ms plus thread contention) and post-hoc XAI (6.5–23.4 s per 100 flows) must execute asynchronously off the inline packet-forwarding path, and SOC analysts should treat LIME and KernelSHAP rankings as complementary local diagnostics rather than interchangeable ground truth.

**Limitations and threats to validity:** Six explicit scope boundaries govern interpretation of these results. (1) *Enterprise vs. native IoT telemetry:* UNSW-NB15 and CICIDS2017 are enterprise/mixed tabular flow benchmarks rather than native IoT protocol captures (e.g., MQTT, CoAP, Modbus in TON_IoT or Edge-IIoTset); validation on native IoT datasets remains future work. (2) *Hardware generalization:* Latency profiles were collected on an Apple M1 Pro ARM64 CPU rather than physical low-power gateways (e.g., Raspberry Pi or Jetson Nano), where absolute millisecond costs will scale higher. (3) *Binary versus multi-class minority tracking:* Our frozen v2 protocol evaluates binary detection, where rare/distinct classes already expose elevated FNR (52.2–55.0% on Thursday WebAttacks; 74.4–100% on Friday PortScan); multi-class 10-family tracking under five-way disjoint splits warrants dedicated study. (4) *Immediate oracle labeling:* Upon alarm, queried B = 300 labels are assumed accurate and available prior to the next window; robustness under delayed or noisy SOC labels requires further evaluation. (5) *Adversarial drift evasion:* Stationary-calibrated thresholds address natural and benign/malicious distribution shifts, not adaptive adversaries intentionally throttling shift velocity below detection bounds. (6) *Dataset artifacts and GA mask reuse:* Although 100/100 runtime certificates guarantee zero record-level split or window duplication, public CSVs retain inherent identical feature rows [39,41], and GA feature masks for the Static DL-IID + GA baseline were selected on seed 42 and reused across seeds 100–909 (which cannot inflate any proposed method because GA pruning consistently underperformed full-feature baselines).


## 5. Conclusion

We presented a model-agnostic, label-free hybrid drift-monitoring and selective-adaptation framework for lightweight network intrusion detection and evaluated it rigorously across 1,287 programmatically verified zero-leakage runs on UNSW-NB15 and CICIDS2017. Rather than claiming universal dominance for a single architecture, our findings establish a transparent size–labels–accuracy Pareto frontier: the stationary-calibrated hybrid monitor and class-balanced replay loop eliminate single-detector blind spots at 0.0% stationary false alarms across both quantized neural (A-DL-IID, 132.7–150.7 KB, 6.62 ms atomic swap) and gradient-boosted tree (Adaptive XGBoost, 170.8–250.8 KB; Adaptive LightGBM, 379.3–408.4 KB) backbones. Unconfounded ablations further contribute clear negative engineering lessons regarding static GA feature pruning, zero-label pseudo-labeling, redundant proximal L2 regularization, CPU thread contention during inline monitoring, and LIME-versus-KernelSHAP rank disagreement. Extending this leakage-free harness to native IoT protocol benchmarks, physical low-power ARM gateway hardware, multi-class minority-attack tracking, and delayed or noisy SOC feedback represents the primary direction for future work.


## CRediT authorship contribution statement

**[Author 1 Full Name]:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **[Author 2 Full Name]:** Supervision, Methodology, Validation, Writing – review & editing. **[Author 3 Full Name]:** Resources, Writing – review & editing. *(Edit to include only contributions actually performed.)*


## Funding

This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors. *(Replace with grant source and number if funded.)*


## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.


## Data availability

Both benchmark datasets are publicly available: UNSW-NB15 (https://research.unsw.edu.au/projects/unsw-nb15-dataset) and CICIDS2017 (https://www.unb.ca/cic/datasets/ids-2017.html). All source code, five-way zero-leakage split scripts, frozen v2 experiment manifests (1,287 runs), statistical test matrices, publication table/figure generators, and four executable Google Colab / VS Code notebooks are openly available at https://github.com/aravindjey/A-DL-IID.


## Ethics statement

This study uses exclusively public, anonymized network-traffic benchmark datasets (UNSW-NB15 and CICIDS2017) containing no human-subject, clinical, or personally identifiable records. Accordingly, institutional review board (IRB) approval and informed consent were not required.


## Acknowledgements

[Optional: Acknowledge colleagues, technical staff, or computational resources that supported this work without meeting authorship criteria.]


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


**Table 1. Strictly disjoint five-way data partitions and runtime zero-leakage stream verification across 10 seeds (100/100 certificates PASS).**

| Dataset Partition | Total Flows | Train | Val | Ref Cal | Replay Init | Stream Pool | Windows (Flows) | Overlaps / Dupes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UNSW-NB15 (Full) | 175,341 | 105,204 (60%) | 17,534 (10%) | 8,767 (5%) | 8,767 (5%) | 35,069 (20%) + 82,332 official test | 18 x 1,500 (27,000) | 0 / 0 (PASS) |
| UNSW-NB15 (Known/Unseen) | 147,577 + 27,764 unseen | 88,545 (60%) | 14,758 (10%) | 7,379 (5%) | 7,379 (5%) | 29,516 known + 27,764 unseen | 18 x 1,200 (21,600) | 0 / 0 (PASS) |
| CICIDS2017 (Multi-Day) | 76,499 init + 85,501 future | 53,549 (70%) | 10,710 (14%) | 6,120 (8%) | 6,120 (8%) | Wed tail, Thu, Fri DDoS, Fri PortScan | 15 x 2,000 (30,000) | 0 / 0 (PASS) |

*All preprocessors are fitted strictly on train; global 64-bit sample_ids verify zero cross-split overlap and zero inter-window duplicates.*


**Table 2. Post-drift Macro-F1 (%) across 12 models and 8 evaluation scenarios (10 random seeds, Mean ± SD).**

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

*Bold interpretation in text: Adaptive LightGBM and Adaptive XGBoost lead on heterogeneous multi-day/official shifts; A-DL-IID leads or ties on unseen-attack regimes at 132.7–150.7 KB.*


**Table 3. Model size, annotation budget, stationary stability, adaptation time, and predictive performance trade-offs (10 seeds).**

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

*Mean Non-Stat F1 averages across the 7 non-stationary scenarios; Mean Natural F1 averages CICIDS2017 Natural and UNSW Official.*


**Table 4. Selected paired statistical hypothesis tests (A-DL-IID vs. baselines, n = 10 seeds; full 88-test matrix archived in statistical_tests_v2.csv).**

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

*W/T/L = Wins/Ties/Losses across 10 seeds. Exact Wilcoxon is the primary valid test whenever Shapiro–Wilk rejects normality (p < 0.05).*


**Table 5. Ablation 1: Multi-seed drift detector complementarity — post-drift Macro-F1 (%) and mean adaptations in parentheses (5 seeds, 200 runs).**

| Detector | UNSW Stationary | UNSW Official | UNSW Pure Unseen | UNSW Sudden Cov | CICIDS2017 Natural |
| --- | --- | --- | --- | --- | --- |
| Hybrid_LF | 93.74% (0.0) | 89.55% (1.0) | 94.85% (1.0) | 88.87% (1.0) | 56.00% (6.6) |
| KS_Only | 93.74% (0.0) | 84.74% (0.0) | 94.85% (1.0) | 88.87% (1.0) | 54.61% (6.6) |
| PSI_Only | 93.74% (0.0) | 84.74% (0.0) | 94.85% (1.0) | 88.87% (1.0) | 54.09% (7.0) |
| MMD_Only | 93.74% (0.0) | 85.68% (0.2) | 94.60% (1.0) | 87.50% (0.8) | 57.61% (6.0) |
| Entropy_Only | 93.74% (0.0) | 89.60% (1.2) | 93.88% (0.6) | 75.47% (0.6) | 51.56% (0.8) |
| Oracle_ADWIN | 93.74% (0.0) | 89.55% (1.0) | 93.37% (0.0) | 88.87% (1.0) | 54.90% (6.0) |
| Periodic_K4 | 93.22% (4.0) | 89.80% (4.0) | 94.47% (4.0) | 84.71% (4.0) | 56.64% (3.0) |
| Static_None | 93.74% (0.0) | 84.74% (0.0) | 93.37% (0.0) | 70.32% (0.0) | 48.75% (0.0) |

*Every single-statistic label-free detector exhibits at least one critical blind spot, whereas Hybrid_LF covers all five regimes at 0.0% stationary FAR.*


**Table 6. Ablation 2: Unconfounded component isolation of replay, proximal regularization, query strategy, pseudo-labeling, and annotation budget (5 seeds, 120 runs).**

| Variant | UNSW Official F1 (%) | UNSW Sudden Cov F1 (%) | UNSW Recurring F1 (%) | Recurring Forgetting (%) | Budget B |
| --- | --- | --- | --- | --- | --- |
| Full_Replay_Prox_Unc_B300 | 89.55 ± 0.57 | 88.87 ± 2.24 | 90.06 ± 1.98 | 0.43 | 300 |
| No_Replay_KeepProx_B300 | 89.70 ± 0.70 | 87.60 ± 2.68 | 88.41 ± 3.37 | 0.70 | 300 |
| KeepReplay_NoProx_B300 | 89.53 ± 0.55 | 88.89 ± 2.23 | 89.97 ± 2.02 | 0.51 | 300 |
| NoReplay_NoProx_B300 | 89.71 ± 0.70 | 87.59 ± 2.67 | 88.34 ± 3.45 | 0.59 | 300 |
| Random_Query_B300 | 89.55 ± 0.44 | 88.54 ± 2.40 | 89.52 ± 2.10 | 1.15 | 300 |
| ZeroLabel_PseudoLabel | 87.64 ± 0.92 | 69.79 ± 24.36 | 79.42 ± 13.71 | 1.30 | 0 |
| Budget_B100 | 88.39 ± 0.85 | 86.76 ± 4.75 | 88.42 ± 3.90 | 0.66 | 100 |
| Budget_B600 | 90.46 ± 0.45 | 89.17 ± 2.49 | 90.20 ± 2.01 | 0.77 | 600 |

*Pure replay improves covariate (+1.27 pp, p = 0.0258) and recurring (+1.65 pp, 5/5 wins) stability; proximal λ = 10<sup>-3</sup> changes Macro-F1 by <0.1 pp (all NS); zero-label pseudo-labeling collapses on 5/5 seeds.*


**Table 7. Ablation 3: Controlled 100-flow XAI stability, cross-explainer LIME-vs-KernelSHAP agreement, and Top-5 deletion faithfulness (3 seeds, identical post-drift flows and background).**

| Scenario | Comparison | Spearman rho | Kendall tau | Centered Pearson | Top-10 Jaccard | Top-5 Del. Drop (Stat->Adap) | Runtime / 100 Flows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| UNSW Official | LIME (Static vs Adapted) | 0.963 ± 0.007 | 0.857 ± 0.018 | 0.991 ± 0.009 | 0.778 ± 0.192 | 0.127 → 0.215 | 6.47 s |
| UNSW Official | SHAP (Static vs Adapted) | 0.936 ± 0.017 | 0.810 ± 0.027 | 0.989 ± 0.003 | 0.768 ± 0.087 | 0.227 → 0.246 | 19.11 s |
| UNSW Official | LIME vs SHAP (Adapted) | 0.412 ± 0.206 | 0.309 ± 0.138 | 0.443 ± 0.084 | 0.470 ± 0.118 | – | – |
| UNSW Sudden Cov | LIME (Static vs Adapted) | 0.953 ± 0.054 | 0.862 ± 0.086 | 0.992 ± 0.004 | 0.768 ± 0.087 | 0.198 → 0.291 | 11.58 s |
| UNSW Sudden Cov | SHAP (Static vs Adapted) | 0.910 ± 0.037 | 0.772 ± 0.051 | 0.961 ± 0.012 | 0.768 ± 0.087 | 0.212 → 0.299 | 23.38 s |
| UNSW Sudden Cov | LIME vs SHAP (Adapted) | 0.384 ± 0.093 | 0.266 ± 0.075 | 0.500 ± 0.119 | 0.508 ± 0.137 | – | – |

*Within-explainer stability remains high (ρ = 0.910–0.963) and deletion faithfulness strengthens after adaptation, whereas LIME and KernelSHAP show low mutual rank agreement (ρ = 0.384–0.412).*


**Table 8. Isolated nine-component latency profile on Apple M1 Pro ARM64 CPU (PyTorch 2.5.1 qnnpack INT8 backend; 20 warm-up runs).**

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

*The gap between the isolated component sum (122.14 ms) and sequential end-to-end window latency (231.71 ms) exposes ≈109.6 ms of PyTorch/SciPy CPU thread-pool contention.*


## Figure captions

**Figure 1.** Architecture of the model-agnostic label-free drift-monitoring and selective-adaptation framework (file: final_figures/fig01_framework_architecture.png). The inline path executes test-first inference and stationary-calibrated monitoring with zero labels; the alarm-gated path updates any pluggable lightweight backbone (INT8 DNN-BiLSTM, XGBoost, or LightGBM) via bounded querying (B = 300) and class-balanced experience replay; post-hoc XAI runs strictly offline.

**Figure 2.** Post-drift Macro-F1 (%) with 95% confidence intervals across all 12 models and 8 evaluation scenarios (n = 10 seeds; file: final_figures/fig02_comparative_macro_f1_ci.png). Asterisks denote backbones driven by the proposed label-free hybrid monitoring and selective replay framework.

**Figure 3.** Three-way Pareto frontier across all 12 models (file: final_figures/fig03_pareto_size_labels_f1.png): (a) serialized model footprint (KB, log scale) versus mean non-stationary Macro-F1 across 7 drift scenarios; (b) mean annotation budget versus mean Macro-F1 across the two natural shifts (CICIDS2017 Natural and UNSW Official).

**Figure 4.** Seed-42 prequential Macro-F1 trajectories on natural capture and temporal shifts (file: final_figures/fig04_stream_trajectories_natural.png): (a) UNSW_natural_official_shift and (b) CICIDS2017_natural_multiday, isolating Thursday WebAttacks minority FNR and Friday PortScan divergence between neural and GBDT backbones.

**Figure 5.** Controlled diagnostic shift regimes (file: final_figures/fig05_unseen_deconfounded_and_gradual.png): (a) de-confounded UNSW_pure_unseen_attacks (cov = 0.0) versus compound UNSW_unseen_plus_covariate (cov = 0.55; 10-seed means with 95% CIs); (b) fixed UNSW_gradual_covariate confirming zero pre-drift triggers before w = 6 and smooth tracking across the raised-cosine ramp.

**Figure 6.** Ablation 1 heatmap (5 seeds; file: final_figures/fig06_detector_complementarity_heatmap.png) illustrating cross-scenario drift-detector complementarity: every single-statistic detector suffers at least one major blind spot, whereas Hybrid_LF covers all five regimes with 0.0% stationary false alarms.

**Figure 7.** Ablation 2 component isolation and negative feature-selection finding (file: final_figures/fig07_ablation_components_and_ga.png): (a) 5-seed isolation of class-balanced replay, proximal L2 anchoring, querying strategy, and zero-label pseudo-labeling; (b) 10-seed comparison proving static GA wrapper pruning degrades Macro-F1 across all 8 scenarios.

**Figure 8.** Ablation 3 controlled 100-flow XAI audit across 3 seeds (file: final_figures/fig08_xai_stability_and_faithfulness.png): (a) high within-explainer stability after adaptation contrasted with weak-to-moderate cross-explainer LIME-vs-KernelSHAP rank agreement; (b) Top-5 deletion faithfulness improvements after adaptation for both explainers.

**Figure 9.** Isolated nine-component latency breakdown on Apple M1 Pro ARM64 (file: final_figures/fig09_latency_breakdown.png): (a) per-window processing (231.71 ms end-to-end, dominated by SciPy KS and thread contention); (b) single-flow INT8 inference (0.40 ms) versus shadow fine-tuning (281.91 ms) and atomic INT8 model swap (6.62 ms).


## Highlights

- Model-agnostic label-free drift monitor and selective replay for lightweight NIDS.
- Verified across 1,287 prequential runs with 100/100 zero-leakage certificates.
- Maps size–labels–accuracy Pareto frontier across INT8 DNN-BiLSTM, XGB, and LGB.
- Hybrid monitoring removes single-detector blind spots at 0.0% stationary FAR.
- Exposes GA pruning harm, pseudo-label collapse, and LIME-vs-SHAP disagreement.
