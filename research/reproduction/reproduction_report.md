# Phase 3: Baseline Reproduction Report (`DL-IID`, Khan et al., 2025)

**Configuration Frozen At:** `research/reproduction/reproduction_config.yaml`
**Recorded Metrics CSV:** `research/reproduction/baseline_results.csv`
**Training Histories JSON:** `results/logs/reproduction_histories.json`
**Execution Environment:** macOS 15.7.7 (ARM64, Apple M1 Pro, 8 cores, 16 GB RAM), Python 3.11.13, PyTorch 2.5.1, `qnnpack` INT8 quantized backend, NumPy 1.26.4, scikit-learn 1.6.1.

---

## 1. Faithful Reproduction of Original `DL-IID` (As-Coded Parity)

To verify faithful reconstruction of Khan et al. (2025, *IEEE Access*, `10.1109/ACCESS.2025.3630753`), we first executed the exact `DNNBiLSTM` architecture, `{nn.LSTM}` INT8 dynamic quantization, and original preprocessing from `external/DL-IID`:

| Dataset & Model | Published (Khan et al., 2025) | Our Reproduction (Seed 42) | Delta / Parity Verification |
|---|---|---|---|
| **RF Fingerprinting — `DLB` (All 7, FP32)** | Acc 99.60%, Prec 99.33%, Rec 99.87%, F1 99.60%, Size 302.14 KB | Acc **99.42%**, Prec **98.98%**, Rec **99.87%**, F1 **99.42%**, Size **301.48 KB** | Reproduced within 0.18% Acc and 0.66 KB |
| **RF Fingerprinting — `DLB + GA` (2 feats, FP32)** | Acc 99.84%, Prec 100.0%, Rec 99.67%, F1 99.84%, Size 299.66 KB | Acc **99.85%**, Prec **100.0%**, Rec **99.70%**, F1 **99.85%**, Size **298.98 KB** | Reproduced within 0.01% Acc and 0.68 KB |
| **RF Fingerprinting — `DL-IID + GA` (INT8 LSTM)** | Acc 99.84%, Prec 100.0%, Rec 99.69%, F1 99.84%, Size 108.42 KB | Acc **99.87%**, Prec **100.0%**, Rec **99.73%**, F1 **99.87%**, Size **112.66 KB** | Reproduced within 0.03% Acc; +4.2 KB due to `qnnpack` vs `fbgemm` PyTorch metadata |
| **UNSW-NB15 — As-Coded Leaky (44 feats, `id` + `attack_cat` kept)** | Acc 99.99%, Prec 99.99%, Rec 99.99%, F1 99.99% | Acc **99.81%**, Prec **99.87%**, Rec **99.85%**, F1 **99.86%** | Confirms 99.8%–99.99% stems from keeping target-copy `attack_cat` and row-ordered `id` |
| **CICIDS2017 — `DDoS` Single-Day Sanitized (78 feats, INT8)** | Acc 100.0% (with `Flow ID`, IPs, `Timestamp`) | Acc **99.97%**, Macro-F1 **99.97%**, FPR **0.05%**, Size **150.66 KB** | Single-day DDoS vs Benign is intrinsically easy even after removing IP/timestamp shortcuts |

**Reproduction Verdict:** Our PyTorch `DNNBiLSTM` and dynamic quantization implementation faithfully reproduces Khan et al.'s published results across RF Fingerprinting (within 0.03% accuracy), UNSW-NB15 (leaky parity), and CICIDS2017 `DDoS`.

---

## 2. Leakage-Sanitized & Realistic Shift Baselines (What Happens Without Leakage)

Once target/identifier leakage (`id`, `attack_cat`, `Flow ID`, `Source IP`, `Destination IP`, `Timestamp`) is removed, train-only scaling is enforced, and models are evaluated on **realistic non-i.i.d. partitions**, static `DL-IID` exhibits severe, previously concealed vulnerabilities:

| Dataset & Evaluation Protocol | Model | Feats | Acc (%) | Macro-F1 (%) | Attack Rec (%) | FPR (%) | FNR (%) | ROC-AUC | PR-AUC | Size (KB) | Latency (ms/sample) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UNSW-NB15 (Sanitized i.i.d. 80/20) | `DLB_Sanitized42_FP32` | 42 | 94.71 | 93.80 | 97.67 | 11.60 | 2.33 | 0.9905 | 0.9955 | 318.98 | 0.0029 |
| **UNSW-NB15 (Official Train → Test Shift)** | `DLB_Sanitized42_FP32` | 42 | **84.77** | **83.90** | 98.18 | **31.65** | 1.82 | 0.9742 | 0.9808 | 318.98 | 0.0029 |
| **UNSW-NB15 (Official Train → Test Shift)** | `DLB_GA7_FP32` | 7 | **79.98** | **78.50** | 96.52 | **40.28** | 3.48 | 0.9032 | 0.8858 | 301.48 | 0.0030 |
| **UNSW-NB15 (Official Train → Test Shift)** | `DL_IID_GA7_INT8_LSTM` | 7 | **79.98** | **78.49** | 96.55 | **40.32** | 3.45 | 0.9032 | 0.8854 | **115.16** | 0.0061 |
| **UNSW-NB15 (Official Train → Test Shift)** | `DL_IID_GA7_INT8_Full` | 7 | **79.29** | **77.61** | 96.82 | **42.19** | 3.18 | 0.9015 | 0.8843 | **89.83** | 0.0097 |
| **UNSW-NB15 10-Class (Official Shift)** | `DL_IID_All42_INT8_10Class` | 42 | **74.02** | **42.59** | 48.04 *(macro)* | — | — | 0.9540 | — | 136.66 | 0.0059 |
| CICIDS2017 Temporal (Tue+Wed In-Dist Val) | `Static_DL_IID_INT8` | 78 | 98.13 | 97.22 | 99.64 | 2.27 | 0.36 | 0.9991 | 0.9965 | 150.66 | 0.0065 |
| **CICIDS2017 Temporal (→ Thu WebAttacks)** | `Static_DL_IID_INT8` | 78 | 97.52* | **54.87** | **8.29** | 0.80 | **91.71** | 0.8809 | 0.1423 | 150.66 | 0.0073 |
| **CICIDS2017 Temporal (→ Fri DDoS)** | `Static_DL_IID_INT8` | 78 | **69.35** | **69.34** | **52.90** | 0.80 | **47.10** | 0.9757 | 0.9833 | 150.66 | 0.0078 |
| **CICIDS2017 Temporal (→ Fri PortScan)** | `Static_DL_IID_INT8` | 78 | **41.64** | **29.43** | **0.04** | 1.21 | **99.96** | 0.4123 | 0.5504 | 150.66 | 0.0066 |

*\*Note: On Thursday WebAttacks, 98.1% of flows are Benign, so 97.52% accuracy conceals an 8.29% attack recall (91.71% FNR) and 54.87% Macro-F1.*

---

## 3. Minority-Class Collapse in UNSW-NB15 10-Class Evaluation

Per-class F1 and Recall of static `DL_IID_All42_INT8_10Class` under the official UNSW-NB15 train→test shift (`results/logs/unsw_baseline_artifacts.json`):

| Attack Class | Official Test Support | Per-Class F1 (%) | Per-Class Recall (%) | Status |
|---|---:|---:|---:|---|
| Generic | 18,871 | 97.23 | 94.62 | Strong |
| Normal | 37,000 | 81.48 | 70.61 | Moderate |
| Reconnaissance | 3,496 | 72.78 | 83.30 | Moderate |
| Exploits | 11,132 | 68.30 | 90.16 | Moderate |
| Shellcode *(minority)* | 378 | **39.55** | 64.55 | Weak |
| Fuzzers | 6,062 | **37.98** | 59.72 | Weak |
| Worms *(minority)* | 44 | **21.43** | **13.64** | Severe Collapse |
| DoS | 4,089 | **6.18** | **3.33** | Severe Collapse |
| Backdoor *(minority)* | 583 | **1.01** | **0.51** | Near-Total Collapse |
| Analysis *(minority)* | 677 | **0.00** | **0.00** | Total Collapse |

---

## 4. Key Discrepancies Explained & Scientific Takeaways

1. **Leakage Explains 99.99% → 94.71% on UNSW-NB15:** Stripping `attack_cat` and `id` drops random-split accuracy by 5.1 percentage points.
2. **Natural Capture Shift Explains 94.71% → 84.77% (and 31.65% FPR):** Evaluating on the official UNSW-NB15 test partition exposes a 9.9-point Macro-F1 drop and near-tripling of false positives (11.6% → 31.7%).
3. **Offline GA Pruning Amplifies Shift Fragility:** Pruning 42 → 7 features via offline GA hurts official-test Macro-F1 by an additional **-5.40 percentage points** (`83.90% → 78.50%`) and pushes FPR to `40.3%`, demonstrating that aggressive static feature pruning trades robustness under distribution shift for minor (~17 KB) FP32 savings.
4. **INT8 LSTM Quantization Is Virtually Lossless:** Dynamic INT8 quantization of `{nn.LSTM}` reduces storage by **~62%** (`301.5 KB → 115.2 KB`) with only `0.01%` Macro-F1 loss (`78.50% → 78.49%`), whereas quantizing linear layers too (`89.83 KB`) incurs a `0.88%` Macro-F1 drop.
5. **Catastrophic Real-World Temporal Decay on CICIDS2017:** A static `DL-IID` model trained cleanly on Tuesday+Wednesday misses **91.7% of Thursday WebAttacks**, **47.1% of Friday DDoS**, and **99.96% of Friday PortScan** flows—validating our core motivation for Phase 4–8 adaptive learning!
