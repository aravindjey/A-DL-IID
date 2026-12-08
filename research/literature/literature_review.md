# Systematic Literature Review: Lightweight Deep Learning, Concept Drift, and Adaptive Explainable IoT Intrusion Detection

**Literature Corpus:** 57 verified publications (50 from 2020–2026 [87.7%] + 7 foundational works from 2007–2018), retrieved and verified via the OpenAlex scholarly catalog (`research/literature/literature_database.csv`).
**License & Provenance Notice:** Metadata retrieved via OpenAlex (see https://help.openalex.org/ and `.licenses/literature_search_openalex_LICENSE.txt`); all DOIs and bibliographic details were verified directly against OpenAlex records.

---

## 1. Executive Synthesis & Research Trajectory

Machine learning and deep learning have become central to network and IoT intrusion detection (Al-Garadi et al., 2020; Hussain et al., 2020; Ahmad et al., 2020; Lánský et al., 2021; Khraisat & Alazab, 2021). However, the 2020–2026 literature reveals a sharp structural split between two largely disconnected subfields:

1. **Ultra-Lightweight Static IoT IDS (Quantization + Feature Selection + XAI):**
   A clear architectural lineage runs from Wang et al. (2023, *PeerJ CS*, `DL-BiLSTM`), through Khan et al. (2025, *IEEE Access*, `DL-IID`), to Misrak & Melaku (2025, *Discover IoT*) and Udurume et al. (2026, *Scientific Reports*). These systems achieve compact edge footprints (often ~100–300 KB via INT8 dynamic quantization or feature pruning) and high offline accuracy on static random train/test splits, but remain completely **frozen** after deployment.
2. **Concept-Drift-Resilient & Continual Learning NIDS:**
   A rapidly growing 2023–2026 wave—including Soltani et al. (2024), Zhang et al. (2024, `AOC-IDS`, IEEE INFOCOM), Yang et al. (2024, `ReCDA`, ACM KDD), Guo et al. (2025), Komarchesqui et al. (2026, *IEEE Access* survey), Li et al. (2026, *IEEE Access*), Saidane et al. (2026, `DRIFT-CL`, IEEE WCNC), Fei et al. (2026, `GDD-MKA`, IEEE SMC), Xu et al. (2026), Javed et al. (2026, `HECATE-IDS`), and Oladipupo et al. (2026)—demonstrates that static NIDS suffer severe performance decay under evolving traffic distributions. Yet most of these adaptive deep systems rely on full-precision, heavy architectures (Transformers, GNNs, multi-stage contrastive encoders) or assume immediate ground-truth labels for supervised error-rate drift detection.

Our review systematically examines all twelve research areas defined in the project scope to establish what is already solved and what genuinely remains open.

---

## 2. Thematic Review Across the 12 Research Areas

### 2.1 IoT Intrusion Detection & Benchmark Datasets
Modern IoT networks combine heterogeneous protocols (Wi-Fi, MQTT, BLE, 5G/6G) with severe edge compute, memory, and energy limits (Al-Garadi et al., 2020; Hussain et al., 2020). Early benchmarks (KDD99, NSL-KDD) failed to reflect modern attack dynamics, prompting newer flow and telemetry datasets:
- **UNSW-NB15** (Moustafa & Slay, 2015): 9 attack families + benign flows extracted via Argus/Bro-IDS, featuring distinct official train/test partitions.
- **CICIDS2017** (Sharafaldin et al., 2018): 5 consecutive days (Mon–Fri) of realistic user profiles and multi-vector attacks (Brute Force, DoS/DDoS, Web, Botnet, Infiltration, Heartbleed), providing natural temporal non-stationarity.
- **TON_IoT** (Alsaedi et al., 2020), **Edge-IIoTset** (Ferrag et al., 2022), **CICIoT2023** (Neto et al., 2023), and **CICIoMT2024** (Dadkhah et al., 2024): purpose-built IoT/IIoT/IoMT benchmarks with multi-protocol traffic.

Crucially, Chou & Jiang (2021, *ACM Computing Surveys*) warn that random i.i.d. splits on lab-generated datasets systematically inflate headline accuracy while masking minority-class collapse and poor out-of-distribution generalization.

### 2.2 Deep Learning & Hybrid DNN-BiLSTM Architectures
Feedforward DNNs capture nonlinear feature interactions, while recurrent architectures (LSTM, BiLSTM, GRU) model sequential dependencies (Ullah & Mahmoud, 2021, 2022; Bakhsh et al., 2023). Hybrid models pairing spatial/nonlinear extractors with BiLSTM—such as CNN-BiLSTM (Jouhari & Guizani, 2024; Jouhari et al., 2024; Sadhwani et al., 2025), CNN-BiLSTM-Transformer (Zhang et al., 2025), and DNN-BiLSTM (`DL-BiLSTM`, Wang et al., 2023; `DL-IID`, Khan et al., 2025; Misrak & Melaku, 2025)—are among the most widely published IoT IDS architectures.

**Critical Architectural Insight:** While hybrid BiLSTM models are frequently justified by "bidirectional temporal dependency extraction," tabular flow-based implementations (including Khan et al., 2025, Table 5) often reshape a single feature vector `(B, d)` into `(B, 1, d)` with sequence length $T = 1$, collapsing temporal recurrence into a single-step gated transformation. Evaluating whether the DNN-BiLSTM retains advantages under drift—and comparing it fairly against MLP, tree ensembles (RF, XGBoost, LightGBM), and streaming classifiers—is therefore scientifically essential.

### 2.3 Lightweight Neural Networks, Feature Selection & Quantization
Edge IoT deployment requires compact parameter counts, small flash/RAM footprints, and millisecond-level inference (Nguyen et al., 2022, `Realguard`). Three compression pillars dominate recent IoT IDS research:
1. **Feature Selection / Pruning:** Filter methods ($\chi^2$, Jouhari et al., 2024), ensemble feature selection (Fatima et al., 2024), SHAP-guided pruning (Benaddi et al., 2025; Udurume et al., 2026), and wrapper metaheuristics such as Genetic Algorithms (`DL-IID`, Khan et al., 2025).
2. **Post-Training Dynamic Quantization (FP32 → INT8):** Pioneered for DNN-BiLSTM IoT IDS by Wang et al. (2023) and adopted by Khan et al. (2025, shrinking model size from 302.14 KB to 108.42 KB) and Misrak & Melaku (2025).
3. **Knowledge Distillation & Compact Factorizations:** Benaddi et al. (2025) distill a teacher into a Kronecker-structured student sustaining macro-F1 > 0.986 on TON_IoT.

**Unaddressed Limitation:** None of these quantized/pruned lightweight models investigate what happens **after deployment** when traffic drifts—specifically, whether offline GA-selected features remain informative under shift, or how to adapt and re-quantize an INT8 model online without losing its lightweight footprint.

### 2.4 Concept Drift, Data Distribution Shift & Drift Detection
Following Gama et al. (2014, *ACM CSUR*) and Lu et al. (2018, *IEEE TKDE*), distribution shift in streaming data occurs when $P_t(X, Y) \neq P_{t+\Delta}(X, Y)$, decomposing into:
- **Covariate Shift (Virtual Drift):** $P_t(X) \neq P_{t+\Delta}(X)$ while $P_t(Y|X) = P_{t+\Delta}(Y|X)$ (e.g., new IoT device firmware, network congestion, benign traffic volume changes).
- **Prior Probability Shift:** $P_t(Y) \neq P_{t+\Delta}(Y)$ (e.g., sudden onset of a DDoS wave or shift in attack-to-benign ratio).
- **Real Concept Drift:** $P_t(Y|X) \neq P_{t+\Delta}(Y|X)$ (e.g., polymorphic attacks, novel/unseen attack classes, or altered malicious signatures).

Drift manifests temporally as **sudden (abrupt)**, **gradual**, **incremental**, or **recurring** patterns (Gama et al., 2014).

Drift detectors divide sharply by **label requirements** (Agrahari & Singh, 2021; Lukats et al., 2024):
- **Supervised (Error-Rate) Detectors:** ADWIN (Bifet & Gavaldà, 2007), DDM, EDDM, and error-based Page-Hinkley monitor prediction errors $e_t = \mathbb{I}[\hat{y}_t \neq y_t]$. They detect real concept drift directly but require immediate ground-truth labels—an unrealistic assumption in live IoT SOCs (Lukats et al., 2024; Komarchesqui et al., 2026).
- **Unsupervised (Label-Free) Detectors:** Monitor input feature distributions $P(X)$ or model output/representation distributions—including non-parametric tests (Kolmogorov-Smirnov [KS], Population Stability Index [PSI], Wilcoxon/Mann-Kendall in `EMNCD`, Chu et al., 2023/2024), histogram/cluster partitioning (`EI-kMeans`, Liu et al., 2020), feature-space Maximum Mean Discrepancy (`MMD`, Xu et al., 2026), reconstruction error (`Page-Hinkley` on GRU-AE in Oladipupo et al., 2026), and prediction confidence/entropy shifts. Crucially, Lukats et al. (2024) show in a comprehensive real-stream benchmark that unsupervised detectors exhibit strong sensitivity vs. false-alarm tradeoffs and can trigger false adaptations on benign covariate shifts (also highlighted by `GDD-MKA`, Fei et al., 2026).

### 2.5 Online, Adaptive, Continual & Streaming Intrusion Detection
Existing adaptive IDS approaches fall into four paradigms:
1. **Unsupervised Online Autoencoders:** Kitsune (Mirsky et al., 2018, NDSS) and `AOC-IDS` (Zhang et al., 2024, IEEE INFOCOM, contrastive AE with CRC loss) adapt continuously without manual labels, though unsupervised anomaly detectors struggle with fine-grained multi-class attack identification.
2. **Streaming ML Classifiers (River / Hoeffding Trees):** Li et al. (2026, *IEEE Access*) show under a strict leak-free 5-seed prequential protocol on CICIDS2017 and 5G-NIDD that frozen models collapse to 0.8652 / 0.6623 accuracy, whereas adaptive River models with DDM/EDDM/ADWIN recover substantially. Similarly, Al Rawajbeh et al. (2025) and Obaidat et al. (2026) use adaptive tree/RF ensembles.
3. **Drift-Aware Continual Deep Learning with Experience Replay:** Masana et al. (2022, *IEEE TPAMI*) establish that bounded experience replay is the most reliable defense against catastrophic forgetting. In NIDS, `DRIFT-CL` (Saidane et al., 2026, IEEE WCNC) uses importance-weighted replay for rare attacks (<2.4% backward forgetting); Guo et al. (2025) pair DP-Means memory with multi-level distillation; Xu et al. (2026) combine feature-space MMD drift detection with gradient-matching coresets; `ReCDA` (Yang et al., 2024, ACM KDD) uses self-supervised representation alignment + weakly-supervised tuning; `HECATE-IDS` (Javed et al., 2026) uses temporal graph-transformers.
4. **Parameter-Efficient Edge Adaptation:** Oladipupo et al. (2026) introduce directional Page-Hinkley monitoring on a GRU autoencoder with LoRA updates (static F1 drops from 0.9518 to 0.72 under covariate shift, recovered by adaptation).

### 2.6 Explainable AI (XAI) for Cybersecurity
Post-hoc explainers—primarily LIME (Ribeiro et al., 2016) and SHAP (Wang et al., 2020; Zhang et al., 2022; Neupane et al., 2022)—are increasingly integrated into IDS for SOC analyst trust. Gaspar et al. (2024, *IEEE Access*) directly compare LIME and SHAP on MLP-based IDS, showing LIME's lower computational cost comes with higher local perturbation variance compared to SHAP's additive consistency. Notably, most XAI-IDS studies (including Khan et al., 2025, which plots LIME for only the 10th test sample) evaluate explanations on static snapshots. Almost no study quantifies **explanation drift**—how local and global feature attributions change before drift, during degradation, and after model adaptation.

### 2.7 Adversarial Robustness & Cross-Dataset Generalization (Competing Directions)
- **Adversarial Robustness:** Extensive 2021–2026 research already addresses adversarial NIDS—including realistic traffic-space attacks (Han et al., 2021, *IEEE JSAC*), formal threat-model realism (Apruzzese et al., 2022, *ACM DTRAP*), domain-constrained tabular evasion (`A2PM`, Vitorino et al., 2023), comprehensive surveys (Ennaji et al., 2025, *IEEE Access*), and lightweight IoT IDS adversarial benchmarking (Alajaji et al., 2026, *IEEE Access*).
- **Cross-Dataset Generalization:** Actively studied in 2023–2026 via federated unsupervised stacking (Bertoli et al., 2023), NetFlow canonicalization (`TAN-IDS`, Thanh, 2026), IoT label harmonization (Rodríguez et al., 2026, showing intra-dataset F1 > 0.99 drops to < 0.50 cross-dataset), smart-city CNN-BiLSTM-Attention cross-dataset benchmarking citing DL-IID directly (Alghamdi & Dardouri, 2026), and encrypted-traffic unsupervised domain adaptation (`Sec-CDAN`, Di Monda et al., 2026, *IEEE TCCN*).

---

## 3. Summary of Unsolved Limitations & Opportunities

Cross-checking the 2025–2026 literature (including the 24 works already citing Khan et al., 2025) prevents claiming false gaps. Generic drift adaptation for NIDS is **not** unexplored; however, four specific, scientifically coupled gaps remain unresolved:

1. **No End-to-End Adaptive Lifecycle for INT8-Quantized DNN-BiLSTM IDS (~100–300 KB class):** Existing quantized DNN-BiLSTM systems (Wang et al., 2023; Khan et al., 2025; Misrak & Melaku, 2025) are strictly static, while 2024–2026 continual NIDS (`ReCDA`, `DRIFT-CL`, `GDD-MKA`, `HECATE-IDS`, `Xu et al. 2026`) do not maintain an INT8-quantized edge deployment budget or measure adaptation + re-quantization overhead.
2. **Label-Free vs. Supervised Drift Triggering Tradeoff Under Realistic Delayed/Budgeted Labeling:** Quantifying how unsupervised drift monitors (feature-level KS/PSI, representation-level MMD, and output-level entropy/confidence shift) compare against supervised error-rate oracles (ADWIN/Page-Hinkley) when triggering selective replay adaptation under strict labeling budgets remains under-characterized for lightweight deep IoT IDS.
3. **Interaction Between Offline Wrapper Feature Selection (GA) and Distribution Shift:** Wrapper feature selection (such as DL-IID's GA reducing 44–85 features by ~40–55%) optimizes for a stationary training distribution. Whether statically pruned feature sets amplify drift vulnerability—and whether minority-class attack recall suffers disproportionately—is empirically unverified.
4. **Quantitative XAI Attribution Shift Across Drift & Adaptation:** Existing X-IDS works (including DL-IID) inspect static single-instance LIME plots. Measuring whether LIME/SHAP feature rankings shift under drift and stabilize after replay adaptation provides a diagnostic bridge between interpretability and operational drift auditing.

---

## 4. Verified Source URLs (OpenAlex Corpus)

All 57 papers used in this review are cataloged with verified DOIs and OpenAlex URLs in [literature_database.csv](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/literature/literature_database.csv). Key anchor records include:
- Khan et al. (2025): https://doi.org/10.1109/access.2025.3630753
- Wang et al. (2023): https://doi.org/10.7717/peerj-cs.1569
- Misrak & Melaku (2025): https://doi.org/10.1007/s43926-025-00203-8
- Gama et al. (2014): https://doi.org/10.1145/2523813
- Lu et al. (2018): https://doi.org/10.1109/tkde.2018.2876857
- Bifet & Gavaldà (2007): https://doi.org/10.1137/1.9781611972771.42
- Mirsky et al. (2018): https://doi.org/10.14722/ndss.2018.23204
- Zhang et al. (2024, AOC-IDS): https://doi.org/10.1109/infocom52122.2024.10621346
- Yang et al. (2024, ReCDA): https://doi.org/10.1145/3637528.3672007
- Soltani et al. (2024): https://doi.org/10.1186/s42400-023-00199-0
- Lukats et al. (2024): https://doi.org/10.1007/s41060-024-00620-y
- Komarchesqui et al. (2026): https://doi.org/10.1109/access.2026.3691262
- Li et al. (2026): https://doi.org/10.1109/access.2026.3759121
- Saidane et al. (2026, DRIFT-CL): https://doi.org/10.1109/wcnc65185.2026.11555139
- Fei et al. (2026, GDD-MKA): https://doi.org/10.1109/smc63593.2026.11788619
- Oladipupo et al. (2026): https://doi.org/10.3390/computation14100255
- Xu et al. (2026): https://doi.org/10.3390/math14142595
- Gaspar et al. (2024): https://doi.org/10.1109/access.2024.3368377
- Apruzzese et al. (2022): https://doi.org/10.1145/3469659
- Alajaji et al. (2026): https://doi.org/10.1109/access.2026.3732098
- Rodríguez et al. (2026): https://doi.org/10.1016/j.iot.2026.102030
- Alghamdi & Dardouri (2026): https://doi.org/10.3390/computers15060340
