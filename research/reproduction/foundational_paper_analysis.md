# Foundational Paper Analysis: DL-IID (Khan et al., 2025)

## 1. Bibliographic Verification & Source Provenance

- **Published Version (IEEE Access):**
  - **Title:** A Hybrid Lightweight Deep Learning-Based Intrusion Detection Approach in IoT Utilizing Feature Selection & Explainable Artificial Intelligence
  - **Authors:** Ahwar Khan, Md Asdaque Hussain, and Faisal Anwer
  - **Venue:** *IEEE Access*, Vol. 13, pp. 192451–192466, Nov. 14, 2025
  - **DOI:** `10.1109/ACCESS.2025.3630753`
  - **OpenAlex ID:** `https://openalex.org/W7104590430` (Gold Open Access, CC-BY; cited_by_count: 24, referenced_works_count: 72 as of query date)
- **Full-Text PDF Analyzed:**
  - **Note on Version:** No PDF file was present in the initial workspace directory. The OpenAlex open-access full-text fallback (`doi:10.20944/preprints202507.0955.v1`, posted July 11, 2025 on Preprints.org, CC BY 4.0, 24 pages, authors Ahwar Khan and Faisal Anwer) was retrieved and read in full (`research/reproduction/foundational_paper_oa.pdf`), supplemented by the authors' official GitHub repository (`https://github.com/ahwarkhan/DL-IID`, commit `ba9fd74c85992f2441677068d14b7b056ae11f90`).
  - **Explicit Version Caveat:** The published *IEEE Access* version added co-author Md Asdaque Hussain (Arab Open University, Bahrain) and underwent peer review between July and November 2025. Any minor differences between the Preprints.org v1 text and the final IEEE Access PDF are flagged where uncertain; if the published IEEE Access PDF is later added to the workspace, this document will be diff-verified against it.

---

## 2. Research Objectives & Problem Formulation

- **Context:** Next-Generation Network IoT (NGN-IoT) devices have severe compute, memory, and power constraints, rendering conventional cryptographic/credential-based authentication (MAC addresses, keys, certificates) vulnerable to spoofing, credential theft, and latency bottlenecks in real-time 5G/IoT networks.
- **Problem Statement:** Existing ML/DL-based intrusion detection systems (IDS) for IoT suffer from three barriers:
  1. High computational and memory footprints unsuitable for edge/IoT devices.
  2. Absence of effective feature selection, causing redundant computation and degraded generalization.
  3. Lack of transparency ("black-box" deep models), hindering security analyst trust.
- **Objectives:** Propose **DL-IID** (Deep Learning-based IoT Intrusion Detection), a lightweight, explainable IDS combining:
  - Hybrid DNN + BiLSTM (**DLB**) feature extraction and classification.
  - Wrapper-based Genetic Algorithm (**GA**) feature selection.
  - Post-training **dynamic quantization** (FP32 → INT8) to shrink model storage to **108.42 KB**.
  - **LIME** (Local Interpretable Model-Agnostic Explanations) for post-hoc local interpretability.

---

## 3. Existing Research Limitations Identified by Khan et al.

From Section 1 and Section 2 (Table 2), the paper highlights:
- Prior RF fingerprinting / IDS models (Kitsune 2018, PCA+SVM 2019, MSCNN 2019, LSVM 2019, KNN+NCA 2020, VGG-16 CNN 2020, MDA/ML 2021, MD/CD 2023, CNN+ReliefF 2023, M-MultiSVM 2024, AWID-CNN 2024, SFE+PCA 2024) generally omit post-training model compression/optimization (Table 2: "Model Optimization = No" for almost all entries).
- Traditional models either rely on manual feature extraction or heavy architectures (e.g., VGG-16, KNN memory storage of 2709–2820 KB, SVM storage of 880.97 KB).
- Most surveyed models do not incorporate XAI for decision transparency.

---

## 4. Proposed Architecture & Mathematical Formulations

### 4.1 Pipeline Overview (Algorithm 1 & Figure 1)
1. **Load & Preprocess:** Load dataset → Mean imputation for missing values → `StandardScaler` normalization → (For RF dataset only) K-Means clustering (`K=2`) to generate binary labels (`0` = legitimate, `1` = malicious).
2. **GA Feature Selection:** Binary chromosome encoding over features; fitness evaluated using the DLB classifier:
   $$\text{Fitness} = (1 - \text{classification error}) + \left(1 - \frac{\text{selected features}}{\text{total features}}\right)$$
3. **Train DLB (DNN-BiLSTM):** 80/20 train/test split; 80/20 split of training set into train/validation (effective 64/16/20).
4. **Post-Training Dynamic Quantization:** Convert weights from `float32` to `int8`; activations dynamically quantized during inference → produces **DL-IID**.
5. **Explainability:** Apply LIME tabular explainer to individual test instances (e.g., 10th test sample) to extract local feature contribution weights.

### 4.2 Neural Network Architecture (Table 5 & Figure 3)

| Layer No. | Layer Type | Input Shape | Output Shape | Activation |
|---|---|---|---|---|
| 1 | Fully Connected (FC) | `(batch_size, input_size)` | `(batch_size, 128)` | ReLU |
| 2 | Fully Connected (FC) | `(batch_size, 128)` | `(batch_size, 64)` | ReLU |
| 3 | Reshape (`unsqueeze`) | `(batch_size, 64)` | `(batch_size, 1, 64)` | — |
| 4 | BiLSTM | `(batch_size, 1, 64)` | `(batch_size, 1, hidden_size * 2)` (`128`) | LSTM gates |
| 5 | Fully Connected (FC) | `(batch_size, hidden_size * 2)` (`128`) | `(batch_size, output_size)` (`2`) | Softmax (or CrossEntropyLoss logits) |

### 4.3 BiLSTM Mathematical Equations (Eqs. 1–13)
Standard forward and backward LSTM cell formulations for sequence $X = \{x_1, \dots, x_T\}$:
- Forward gates: $\vec{i}_t = \sigma(W_i x_t + U_i \vec{h}_{t-1} + b_i)$, $\vec{f}_t = \sigma(W_f x_t + U_f \vec{h}_{t-1} + b_f)$, $\vec{o}_t = \sigma(W_o x_t + U_o \vec{h}_{t-1} + b_o)$, $\tilde{c}_t = \tanh(W_c x_t + U_c \vec{h}_{t-1} + b_c)$, $\vec{c}_t = \vec{f}_t \odot \vec{c}_{t-1} + \vec{i}_t \odot \tilde{c}_t$, $\vec{h}_t = \vec{o}_t \odot \tanh(\vec{c}_t)$.
- Backward gates: analogous using $\overleftarrow{h}_{t+1}, \overleftarrow{c}_{t+1}$.
- Concatenation: $h_t = [\vec{h}_t; \overleftarrow{h}_t]$.

**Critical Architectural Observation:** Because Layer 3 reshapes `(batch_size, 64)` into `(batch_size, 1, 64)`, the temporal sequence length fed to the BiLSTM is $T = 1$. With $T = 1$, there are no past ($t-1$) or future ($t+1$) timesteps in the sequence, meaning the BiLSTM operates effectively as a gated single-step bidirectional transformation rather than a multi-step temporal sequence encoder. (This will be verified against the source notebooks in Phase 3.)

---

## 5. Datasets Described in the Paper

| Dataset | Reported Source / Link in Paper | Description in Paper | Total Features (Table 10) | GA Selected Features (Table 10) |
|---|---|---|---|---|
| **RF Fingerprinting** | `https://github.com/ndducnha/mahalanobis_dataset` (MATLAB Wireless Waveform Generator, ref. Nguyen et al. 2023) | 450 IoT devices × 100 samples = 45,000 samples; RF non-idealities (CFO, Amplitude Mismatch, Phase Offset, etc.); unlabeled → K-Means ($K=2$) pseudo-labels | 7 | 2 |
| **CICIDS2017** | `https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset` (Sharafaldin et al. 2018) | 5 days (Mon–Fri, July 3–7, 2017); benign + Brute Force FTP/SSH, DoS, Heartbleed, Web, Infiltration, Botnet, DDoS | 85 | 49 |
| **CICIoMT2024** | `https://www.kaggle.com/datasets/erengencturk/svagdataset` (Dadkhah et al. 2024) | 18 cyber-attacks targeting 40 IoMT devices over Wi-Fi, MQTT, Bluetooth/BLE | 45 | 26 |
| **UNSW-NB15** | `https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15` (Moustafa & Slay 2015) | IXIA PerfectStorm, 9 attack categories + benign; Argus & Bro-IDS flow features | 44 | 20 |

---

## 6. Hyperparameters & Training Configuration (Tables 3 & 6)

### GA Feature Selection (Table 3 & Algorithm 1)
- **Population size:** 20 chromosomes (binary string)
- **Number of features (RF):** 7
- **Selection:** Tournament selection (size 2)
- **Crossover:** Reported as *Arithmetic* (prob = 0.8) in Table 3 & Algorithm 1, but described as *Binary XOR* in Section 3.4 step IV (ambiguity flagged below).
- **Mutation:** Uniform mutation (prob = 0.05)
- **Stopping criteria:** 40 generations (Algorithm 1 & step VI), though step VII mentions stopping if minimal improvement over 80 generations (ambiguity flagged below).

### DLB / DL-IID Training (Table 6 & Section 4)
- **Environment:** Google Colab, 12.7 GB RAM, 107.7 GB disk, Python 3.10, PyTorch
- **Optimizer:** Adam
- **Learning Rate:** `0.0001`
- **Batch Size:** `128`
- **Hidden Size (BiLSTM):** `64` (bidirectional output `128`)
- **Output Size:** `2` (binary classification)
- **Epochs:** `50` (Note: Figure 4 shows 20 epochs without GA, Figure 5 shows 50 epochs with GA)
- **Loss Function:** Cross Entropy Loss

---

## 7. Published Experimental Results

### 7.1 Ablation on RF Fingerprinting Dataset (Tables 7 & 8)

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Model Size (KB) | MAE | MSE | RMSE | MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DLB (no GA, FP32) | 99.60 | 99.33 | 99.87 | 99.60 | 302.14 | 0.0040 | 0.0040 | 0.0632 | 0.13 |
| DLB + GA (FP32) | 99.84 | 100.0 | 99.67 | 99.84 | 299.66 | 0.0016 | 0.0016 | 0.0404 | 0.33 |
| **DL-IID + GA (INT8 Dyn. Quant.)** | **99.84** | **100.0** | **99.69** | **99.84** | **108.42** | **0.0016** | **0.0016** | **0.0394** | **0.31** |

### 7.2 Comparison with Prior Works on RF Dataset (Table 9)

| Study | Methodology | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Model Size (KB) |
|---|---|---:|---:|---:|---:|---:|
| Wang et al. (2020) | SVM-based IoT IDS | 99.86 | 99.91 | 99.82 | 99.86 | 880.97 |
| Ezuma et al. (2020) | KNN for RF fingerprinting | 99.40 | 99.84 | 98.94 | 99.39 | 2709.34 *(text says 2820.48)* |
| Yu et al. (2019) | CNN-based RF fingerprinting | 99.60 | 99.42 | 99.78 | 99.60 | 189.89 |
| **Proposed DL-IID** | DNN-BiLSTM + GA + Quant. | 99.84 | 100.0 | 99.69 | 99.84 | **108.42** |

### 7.3 Binary Classification Across All Four Datasets (Table 10)

| Dataset | Total Features | Features Selected | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | RMSE | MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RF Fingerprint | 7 | 2 | 99.84 | 100.0 | 99.69 | 99.84 | 0.0394 | 0.31 |
| CICIDS2017 | 85 | 49 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0038 | 0.00 |
| CICIoMT2024 | 45 | 26 | 97.66 | 97.66 | 100.0 | 98.81 | 0.1531 | 0.00 |
| UNSW-NB15 | 44 | 20 | 99.99 | 99.99 | 99.99 | 99.99 | 0.0087 | 0.01 |

---

## 8. Limitations & Future Directions Stated by the Authors (Sections 4 & 5)

1. **Static / Controlled Datasets:** Controlled RF noise levels; datasets do not capture dynamic real-world IoT variability (network traffic congestion, interference, protocol variability, evolving environments).
2. **Quantization Error:** Post-training quantization may introduce slight accuracy errors.
3. **LIME Limitations:** Struggles with complex large-scale nonlinear feature interactions; SHAP or adversarial interpretability suggested for future work.
4. **Adversarial & Poisoning Vulnerability:** No evaluation or defense against evasion or data poisoning attacks.
5. **Privacy & Distributed Deployment:** No differential privacy or federated learning for sensitive IoT data.
6. **Binary-Only Evaluation:** Only binary classification (benign vs. attack) is reported in Table 10; multi-class and minority-class attack recall are not evaluated.

---

## 9. Explicit Ambiguities, Typographical Discrepancies & Methodological Red Flags Found in the Paper

To maintain strict scientific rigor, the following internal ambiguities in the paper are recorded for verification against `external/DL-IID` in Phase 3:

1. **Selected feature count contradiction (Section 3.4 vs. Table 10 & Fig. 8):** Page 12 text states *"GA selects three features in total, represented as binary 1s, with the positional index of 1s being 0 and 4."* Indices `{0, 4}` are **2** features, matching Table 10 (`Features Selected = 2`) and Figure 8 (2 features shown).
2. **GA operator & stopping criteria inconsistencies:** Table 3/Algorithm 1 list *Arithmetic crossover* and *40 generations*, whereas Section 3.4 text lists *Binary XOR crossover* and *80 generations* early stopping.
3. **Unsupervised K-Means pseudo-labeling on RF dataset:** Algorithm 1 and Section 3.2 apply `K-Means (K=2)` to an unlabeled RF dataset to *invent* "legitimate" vs. "malicious" labels, and appear to run `StandardScaler` and K-Means before train/test splitting — meaning high accuracy on RF may reflect learning a linear K-Means Voronoi boundary rather than real attack detection.
4. **Numeric feature names in LIME Figures 7 & 8:** Feature names appear as raw floating-point numbers (`2318.4402090840676`, `5.472066192108001`, etc.), suggesting headerless CSV loading where row 0 was parsed as column names.
5. **Regression error metrics on binary classification:** Eq. (18) omits absolute value bars in MAE, and MAPE (Eq. 21) divides by $y_i$ (undefined when $y_i = 0$). Exact implementation must be verified in the notebooks.
6. **Suspiciously near-perfect scores on CICIDS2017 (100.0%) and UNSW-NB15 (99.99%):** Requires rigorous audit in Phase 3 for potential data leakage (e.g., fitting scaler before splitting, retaining `id`/timestamp/IP/attack_cat columns, or duplicate rows across train/test splits).
7. **Sequence length $T=1$ in BiLSTM (Table 5):** Unsqueeze converts `(B, 64)` to `(B, 1, 64)`, eliminating multi-step temporal modeling across flows/packets.
8. **KNN model size typo:** Table 9 lists Ezuma et al. (2020) KNN model size as `2709.34 KB`, whereas the prose on the same page cites `2820.48 KB`.
9. **Missing metrics:** No inference latency (ms/sample), no RAM/peak memory footprint, no confusion matrices, no ROC-AUC/PR-AUC, no multi-class per-attack recall, no random-seed multi-run variance, and no concept-drift / temporal-split evaluation.
