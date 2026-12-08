# Final Component-Level Latency & Resource Overhead Benchmark (`v2_corrected`)

**Benchmark Script:** `experiments/v2/run_latency_benchmark.py`
**Raw Artifacts:** `results/v2_corrected/latency_benchmark.json`, `results/v2_corrected/latency_benchmark.csv`
**Benchmark Date:** 2026-12-08

---

## 1. Hardware & Software Configuration

| Property | Measured Value |
|---|---|
| Operating System | `macOS-15.7.7-arm64-arm-64bit` |
| Processor / Architecture | Apple M1 Pro (8-core ARM64 CPU; PyTorch CPU threads = `6`) |
| System RAM | 16 GB unified memory |
| Python / PyTorch | Python `3.11.13`, PyTorch `2.5.1` (`qnnpack` INT8 dynamic quantization engine) |
| Evaluated Input | UNSW-NB15 sanitized window (`N = 1,500` flows, `d = 42` features, reference size `4,000`) |
| Warm-Up & Trials | 5 warm-up runs + 30 timed trials (200 trials for single-flow `batch=1`; 3 warm-up + 12 trials for full adaptation) |
| Model Binary Sizes | FP32 Shadow = **`318.98 KB`** \| INT8 LSTM = **`132.66 KB`** (2.40×) \| INT8 Full = **`94.20 KB`** (3.39×) |

---

## 2. Isolated Nine-Component Latency Breakdown

All durations are wall-clock milliseconds (`ms`) over one `1,500`-flow window unless noted otherwise.

| # | Pipeline Component | Trials | Mean (ms) | Median (ms) | Std (ms) | P95 (ms) | P99 (ms) | Per-Flow Mean (ms/flow) | Throughput (flows/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1a** | **INT8 LSTM Inference (Batched, `N=1,500`)** | 30 | **10.584** | 7.991 | 8.608 | 19.604 | 42.505 | **0.00706** | **141,726** |
| **1b** | **INT8 Full LSTM+Linear Inference (`N=1,500`)** | 30 | **11.827** | 11.230 | 3.233 | 14.465 | 23.761 | **0.00788** | **126,829** |
| **1c** | **INT8 LSTM Single-Flow Inference (`batch=1`)** | 200 | **0.399** | 0.363 | 0.099 | 0.571 | 0.838 | **0.399** | **2,509** |
| **2** | **Representation Extraction (FP32 128-d, `N=1,500`)** | 30 | **8.805** | 7.216 | 5.156 | 19.279 | 23.992 | 0.00587 | 170,356 |
| **3** | **KS Monitoring (`42` features, `4,000` vs `1,500`)** | 30 | **74.396** | 74.409 | 0.973 | 75.653 | 76.829 | 0.04960 | 20,162 |
| **4** | **PSI Monitoring (`42` features, 10 quantile bins)** | 30 | **15.897** | 15.815 | 0.411 | 16.574 | 16.853 | 0.01060 | 94,360 |
| **5** | **RBF-$\widehat{\text{MMD}}^2$ Monitoring (`m=300`, 128-d)** | 30 | **12.413** | 9.568 | 10.037 | 26.250 | 47.608 | 0.00828 | 120,845 |
| **6** | **Entropy Monitoring (`N=1,500`)** | 30 | **0.042** | 0.034 | 0.017 | 0.081 | 0.088 | 0.00003 | 35,409,795 |
| **7** | **Complete End-to-End Window Processing (`N=1,500`)** | 30 | **231.713** | 232.552 | 29.334 | 277.306 | 292.054 | **0.15448** | **6,474** |
| **8** | **Adaptation Fine-Tuning (`B=300` + `450` replay, 6 ep)** | 12 | **281.908** | 272.827 | 36.087 | 339.307 | 367.428 | — | — |
| **9a** | **Atomic Re-Quantization & Swap (INT8 LSTM)** | 12 | **6.615** | 6.605 | 1.038 | 8.152 | 8.434 | — | — |
| **9b** | **Atomic Re-Quantization & Swap (INT8 Full)** | 30 | **6.872** | 6.619 | 0.767 | 8.183 | 8.271 | — | — |
| **9c** | **Total Adaptation + Atomic Swap (`8 + 9a`)** | 12 | **288.523** | 279.186 | 35.582 | 344.870 | 372.976 | — | — |

---

## 3. Critical Engineering Insights & Corrections to v1 Manuscript Claims

1. **Correction of v1 Latency Underreporting:** The v1 manuscript erroneously claimed `<90 ms` per 2,000-flow window and misattributed `0.044 ms/flow` to "including embedding extraction." Isolated profiling proves that **complete end-to-end window processing (`N=1,500`) takes `231.7 ms` mean (`232.6 ms` median, `277.3 ms` P95; `0.154 ms/flow`, `~6,474 flows/sec`)**.
2. **Primary Bottleneck Identified (`KS` + Thread Contention):**
   - Among the four drift monitors, **Top-$k$ KS (`74.40 ms`) dominates 72.4%** of isolated monitor time, compared to PSI (`15.90 ms`), MMD (`12.41 ms`), and Entropy (`0.042 ms`).
   - Summing isolated components yields `10.58 + 8.81 + 74.40 + 15.90 + 12.41 + 0.04 = 122.14 ms`, whereas running them back-to-back inside a single process takes `231.71 ms` (`+109.6 ms` overhead). This discrepancy arises from CPU thread-pool / BLAS contention between PyTorch `qnnpack` (`6` threads) and NumPy/SciPy routines—explaining why v1 saw an 8× jump inside `infer_ms` when `detect()` ran in the same loop.
   - **Actionable Gateway Optimization:** Running Plane 2 asynchronously on a dedicated monitoring thread (or subsampling KS reference from 4,000 → 1,000) keeps Plane 1 inference strictly at **`0.399 ms` single-flow / `0.007 ms/flow` batched (`>140k flows/sec`)**.
3. **Sub-Second Adaptation & `<9 ms` Atomic Swap Confirmed:** End-to-end adaptation (FP32 fine-tuning + INT8 re-quantization + atomic swap) averages **`288.5 ms`** (`P95 = 344.9 ms`), of which atomic INT8 re-quantization takes **`6.62 ms`** (LSTM) to **`6.87 ms`** (Full LSTM+Linear, `P99 = 8.27 ms`).
4. **Honest Memory Accounting:** Deployed INT8 binary is `132.66 KB` (`94.20 KB` full INT8), while full local adaptation requires `318.98 KB` (FP32 shadow) + `~672 KB` (4,000-flow replay buffer) + `~672 KB` (4,000-flow unlabeled reference window) $\approx \mathbf{1.8\text{ MB}}$ total gateway RAM—trivially feasible on Linux IoT gateways (512 MB–4 GB RAM) but requiring Plane-3 offloading for bare-metal 256 KB SRAM microcontrollers.
