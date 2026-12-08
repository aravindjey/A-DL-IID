# Phase 3: Original Repository Code Audit (`ahwarkhan/DL-IID`)

**Repository Audited:** `https://github.com/ahwarkhan/DL-IID`
**Commit Hash:** `ba9fd74c85992f2441677068d14b7b056ae11f90` (branch `main`, cloned to `external/DL-IID/`)
**Reference Paper:** Ahwar Khan, Md Asdaque Hussain, and Faisal Anwer, *IEEE Access*, Vol. 13, pp. 192451–192466, Nov. 2025 (`10.1109/ACCESS.2025.3630753`; Preprints.org v1 `10.20944/preprints202507.0955.v1`).

---

## 1. Repository Structure & Dependencies

The repository contains 6 files (no `requirements.txt`, no modular `.py` scripts, no saved checkpoints, no dataset files, no unit tests, and hardcoded Google Drive paths):

| File | Size | Cells | Purpose |
|---|---:|---:|---|
| `README.md` | 2.4 KB | — | Summary of DL-IID architecture and results |
| `DL_IID_with_XAI.ipynb` | 4.6 MB | 84 | Primary RF Fingerprinting pipeline (K-Means, DLB, GA, LIME, INT8 Quantization) |
| `Comparison_Model.ipynb` | 63 KB | 29 | Baseline SVM, Mahalanobis-KNN, and 1D-CNN on `clustered_dataset.csv` |
| `UNSW_NB15__DL_IID.ipynb` | 385 KB | 72 | UNSW-NB15 binary classification notebook |
| `CICIDS2017__DL_IID.ipynb` | 5.2 MB | 84 | CICIDS2017 `DDoS.csv` binary classification notebook |
| `CICIoMT2024__DL_IID.ipynb` | 5.2 MB | 94 | CICIoMT2024 binary classification notebook |

**Observed Colab Runtime Versions (from Cell 1 pip logs):** Python 3.11, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.6.1, Matplotlib 3.10.0, LIME 0.2.0.1, PyTorch (Colab default). Note: Paper Section 4 claims Python 3.10, while executed notebooks ran under Python 3.11.

---

## 2. Exact Implemented Model Architecture (`DNNBiLSTM`)

Across all four DL-IID notebooks, the identical PyTorch class is implemented:

```python
class DNNBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, lstm_layers, output_size):
        super(DNNBiLSTM, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.lstm = nn.LSTM(input_size=64, hidden_size=hidden_size,
                            num_layers=lstm_layers, batch_first=True,
                            bidirectional=True)
        self.fc3 = nn.Linear(hidden_size * 2, output_size)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = x.float()
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = x.unsqueeze(1)             # (B, 64) -> (B, 1, 64), T = 1
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]  # (B, 128)
        x = self.fc3(lstm_out)
        return self.softmax(x)         # Softmax before CrossEntropyLoss!
```

**Quantization (identical in all four notebooks):**
```python
quantized_model_ga = torch.quantization.quantize_dynamic(
    model_selected_ga, {nn.LSTM}, dtype=torch.qint8
)
```
Only `{nn.LSTM}` layers are dynamically quantized (linear layers `fc1`, `fc2`, `fc3` remain FP32). Recorded `.pth` state-dict sizes:
- RF Fingerprinting: `302.14 KB` (all 7 features) → `299.66 KB` (2 GA features) → **`108.42 KB`** (INT8 LSTM)
- UNSW-NB15: `320.62 KB` (44 features) → `308.67 KB` (20 GA features) → **`117.66 KB`** (INT8 LSTM)
- CICIoMT2024: `321.09 KB` (45 features) → `311.64 KB` (26 GA features) → **`120.63 KB`** (INT8 LSTM)
- CICIDS2017: `340.57 KB` (84 features) → `323.12 KB` (49 GA features) → **`132.11 KB`** (INT8 LSTM)

---

## 3. Critical Discrepancies Between Published Paper and Source Code

| # | Area | Paper Claim | Actual Source Code (`external/DL-IID`) | Scientific Impact |
|---|---|---|---|---|
| **D1** | **Target Leakage in UNSW-NB15** | Table 10 reports 99.99% Acc/Prec/Rec/F1 on UNSW-NB15 (20/44 features). | `UNSW_NB15__DL_IID.ipynb` Cell 13 drops only `label`, leaving **`attack_cat`** (1-to-1 copy of binary target: `'Normal'` iff `label==0`) and **`id`** (class-ordered row index) inside `X`. GA explicitly selects both `'id'` and `'attack_cat'` (Cell 52). | **Severe target leakage.** Reported 99.99% does not measure intrusion detection from network traffic features. |
| **D2** | **Subset & Identifier Leakage in CICIDS2017** | Section 3.1.2 describes all 5 days and 7+ attack types; Table 10 reports 100.0% Acc/F1 (49/85 features). | `CICIDS2017__DL_IID.ipynb` Cell 5 loads **only `DDoS.csv`** (225,745 rows: Benign vs DDoS only) and keeps **`Flow ID`, `Source IP`, `Destination IP`, `Timestamp`** inside `X` via `LabelEncoder` (Cell 16). | **Severe shortcut/identifier leakage** + single-attack subset, not full CICIDS2017. |
| **D3** | **Majority-Class Collapse in CICIoMT2024** | Table 10 reports 97.66% Acc, 97.66% Prec, 100.0% Rec, 98.81% F1, calling it "high sensitivity". | `CICIoMT2024__DL_IID.ipynb` Cell 14 maps all 20 attacks to `'DDoS'` (97.67% of rows) vs `'Benign'` (2.33%). Cell 73 & 92 classification reports show **`Benign`: Precision=0.00, Recall=0.00, F1=0.00** (11,351/11,351 benign flows misclassified as attacks; Macro-F1 = **0.49**), accompanied by `UndefinedMetricWarning`. | **Complete majority-class collapse (100% FPR).** Binary accuracy (97.66%) merely equals the majority base rate. |
| **D4** | **Headerless CSV & Unscaled K-Means on RF** | 45,000 samples (450×100); StandardScaler then K-Means labeling. | `DL_IID_with_XAI.ipynb` Cell 5 omits `header=None`, eating row 0 as column names (`44,999` rows). Cell 10 runs `KMeans(n_clusters=2)` on **unscaled** features BEFORE splitting; features 0 ($\sigma=48.24$) and 4 ($\sigma=40.03$) dominate Euclidean distance, so GA selecting `[0, 4]` trivially recovers the K-Means Voronoi boundary. | Circular pseudo-labeling makes RF 99.84% reflect K-Means boundary recovery, not physical intrusion detection. |
| **D5** | **Double Softmax & Loss Floor** | Table 5 & 6: Softmax output + CrossEntropyLoss. | `DNNBiLSTM.forward()` applies `nn.Softmax(dim=1)` and passes probabilities to `nn.CrossEntropyLoss()` (which applies `LogSoftmax` again), pinning minimum achievable loss at $-\ln(e/(e+1)) \approx 0.3133$. Moreover, `predict_proba()` applies a *second* `F.softmax()`, compressing LIME probabilities to `0.73 / 0.27` (matching Paper Figs. 7–8!). | Suboptimal gradients during training and miscalibrated LIME probabilities. |
| **D6** | **GA Implementation Mismatches** | Algorithm 1 & Table 3: Tournament selection (size 2), Arithmetic/XOR crossover, 40/80 generations, 50-epoch fitness + feature-count penalty term. | Actual code: **Roulette-wheel selection** (using raw error scores, so *higher* error individuals have higher selection probability!), **single-point crossover**, **`iters=5`** generations, **`return 1 - accuracy` indented inside epoch loop** (trains only **1 epoch**!), **no feature-count penalty term**, and `StandardScaler().fit_transform(X_selected)` fitted **before** `train_test_split` inside fitness evaluation. | GA behavior diverges substantially from paper description; also leaks validation/test scaling stats during selection. |
| **D7** | **Batch Size & Split Mismatches** | Table 6: `batch_size = 128`, 80/20 split, 50 epochs. | All `DataLoader` calls hardcode `batch_size = 64` (ignoring variable `batch_size = 128`). Baseline uses `test_size = 0.2` & 20 epochs; GA-selected model switches to `test_size = 0.3` (13,500 vs 9,000 test samples on RF) and 50 epochs on RF (20 epochs on UNSW/CICIDS/CICIoMT). | Baseline vs. GA models are not evaluated on identical test splits. |
| **D8** | **BiLSTM Sequence Length $T=1$** | Claims bidirectional long-range temporal extraction. | `x = x.unsqueeze(1)` passes `(batch_size, 1, 64)` to `nn.LSTM`. With sequence length $T=1$, forward and backward passes perform single-step gated projections with zero cross-timestep recurrence. | Architectural claim of temporal sequence modeling is inactive in the tabular implementation. |
| **D9** | **Unreproducible / Misplaced LIME Outputs** | LIME evaluated per dataset. | In `CICIoMT2024__DL_IID.ipynb` Cells 80 & 86, saved LIME outputs list feature indices up to 83 (identical byte-for-byte to `CICIDS2017__DL_IID.ipynb` Cells 70 & 76), even though CICIoMT2024 has only 45 features. | Stale/copy-pasted notebook outputs from CICIDS2017. |
| **D10** | **MAPE on Binary Labels** | Eq. (21) divides by $y_i$. | `safe_labels = np.where(labels_array == 0, np.nan, labels_array)` masks all Class 0 errors, reducing MAPE to `100 × FNR` (which becomes 0.00% during Class-1 majority collapse on CICIoMT2024!). | Misleading metric when combined with majority-class collapse. |

---

## 4. Implications for Fair Baseline Reproduction & Downstream Research

To guarantee complete scientific integrity without strawmanning or hiding anything, Phase 3 will reproduce **two clearly separated baselines**:
1. **Faithful Original `DL-IID` Reproduction (As-Coded):** Replicating the exact `DNNBiLSTM` architecture, INT8 `{nn.LSTM}` dynamic quantization, and original preprocessing on the RF Fingerprinting dataset (`datatest_7_features_1.csv`) and UNSW-NB15 to verify that we reproduce Khan et al.'s published metrics and model sizes (~108–118 KB) within tolerance.
2. **Leakage-Sanitized `DL-IID` Baseline (Scientifically Valid):** Removing target/identifier leakage (`attack_cat`, `id`, `Flow ID`, IPs, `Timestamp`), fixing train-only scaling/encoding, fixing the double-softmax bug (evaluating both original-loss and fixed-logit variants explicitly!), using stratified/official splits, and reporting **Accuracy, Precision, Recall, Macro-F1, Weighted-F1, Per-Class F1, FPR, FNR, ROC-AUC, PR-AUC, Model Size (KB), Inference Latency (ms), and Peak RAM**.

All subsequent Phase 4–9 drift and adaptation experiments will be anchored on the **leakage-sanitized, genuinely non-trivial real-label intrusion datasets** (with the original as-coded RF/UNSW reproduction reported explicitly alongside for full transparency).
