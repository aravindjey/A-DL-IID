# Isolated Nine-Component Latency Profile on Apple M1 Pro ARM64 (PyTorch 2.5.1 qnnpack)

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
| 8. Adaptation Fine-Tuning (B=300, 6 ep) | 12 | 281.91 | 272.83 | 36.09 | 339.31 | 367.43 | -- | -- |
| 9a. Re-Quantization & Swap (LSTM INT8) | 12 | 6.62 | 6.61 | 1.04 | 8.15 | 8.43 | -- | -- |
| 9c. Total Adaptation + Atomic Swap | 12 | 288.52 | 279.19 | 35.58 | 344.87 | 372.98 | -- | -- |
