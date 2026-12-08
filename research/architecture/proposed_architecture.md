# Phase 5: Proposed Adaptive Lightweight Architecture (`A-DL-IID`)

## 1. Design Philosophy & Continuity with Khan et al. (2025)

Rather than discarding the compact `DL-IID` backbone (`DNNBiLSTM` + INT8 dynamic quantization) for a heavy Transformer or GNN, **A-DL-IID** preserves the exact lightweight neural architecture of Khan et al. (2025) while resolving its three operational blind spots:
1. **Static Freeze Under Drift** → Solved via **Label-Free Multi-Signal Drift Monitoring** + **Class-Balanced Reservoir Replay Adaptation**.
2. **INT8 Non-Differentiability** → Solved via a **Dual-Tier Shadow-FP32 / Deployed-INT8 Lifecycle** with atomic sub-10 ms post-adaptation re-quantization.
3. **Single-Instance Static XAI** → Extended with **Quantitative Pre-Drift vs. Post-Adaptation LIME & SHAP Attribution Auditing**.

---

## 2. System Architecture Diagram

```mermaid
flowchart LR
    subgraph EdgeStream["Live IoT Traffic Stream"]
        W["Incoming Flow Window W_t<br/>(Leakage-Free Standardized Features)"]
    end

    subgraph FastPath["Deployed Edge Inference Path (~108–132 KB INT8)"]
        QModel["INT8 Dynamically Quantized<br/>DL-IID (DNN-BiLSTM)<br/>FC(128)-FC(64)-BiLSTM(64x2)-FC(C)"]
        Alert["Real-Time Intrusion Decisions<br/>y_hat_t, p_t(y|x)"]
    end

    subgraph Monitor["Label-Free Drift Monitor (No Labels Needed)"]
        FeatShift["Feature Shift:<br/>Top-k KS & Top-k PSI"]
        RepShift["Representation Shift:<br/>128-d BiLSTM RBF-MMD^2"]
        EntShift["Uncertainty Shift:<br/>Normalized Entropy z-score"]
        Gate{"Composite Drift Gate<br/>S_t >= 1.0 (with Cooldown)"}
    end

    subgraph AdaptPath["Selective Adaptation & Replay Engine (Triggered Only on Drift)"]
        Query["Uncertainty-Stratified<br/>Budgeted Query (B_L samples)"]
        Replay["Class-Balanced Reservoir<br/>Replay Buffer M (<= 4000)"]
        Shadow["FP32 Shadow DNN-BiLSTM<br/>Class-Weighted CE + Proximal L2"]
        ReQuant["Atomic INT8 Dynamic<br/>Re-Quantization (< 10 ms)"]
    end

    subgraph XAI["XAI Drift Audit Module"]
        Audit["Pre-Drift vs Post-Adaptation<br/>LIME & SHAP Rank Audit"]
    end

    W --> QModel
    QModel --> Alert
    W --> FeatShift
    QModel --> RepShift
    Alert --> EntShift
    FeatShift --> Gate
    RepShift --> Gate
    EntShift --> Gate
    Gate -- "No Drift (Stay Frozen)" --> EdgeStream
    Gate -- "Drift Alarm!" --> Query
    Query --> Shadow
    Replay --> Shadow
    Shadow --> ReQuant
    ReQuant -- "Atomic Weight Swap" --> QModel
    Query -- "Reservoir Update" --> Replay
    QModel --> Audit
```

---

## 3. Detailed Component Specifications

### Component 1: Leakage-Safe Feature Processing & GA Stability Audit
- Drops all identifier/shortcut columns (`id`, `attack_cat` for binary, `Flow ID`, `Source IP`, `Destination IP`, `Timestamp`).
- Fits median imputers, unknown-safe `OrdinalEncoder`, and `StandardScaler` strictly on initial training data; applies `[-20, 20]` outlier clipping to prevent activation overflow under severe traffic spikes.
- Evaluates **both** full sanitized features and GA-selected feature subsets under drift to test explicitly whether static offline GA pruning degrades resilience to unseen attacks or covariate shifts.

### Component 2: Preserved `DNN-BiLSTM` Backbone (`DLB`)
- Identical layer topology to Khan et al. (2025) Table 5:
  `Linear(d, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Unsqueeze(1) -> BiLSTM(64, 64, bidirectional=True) -> Linear(128, C)`
- Fixes the double-softmax bug (`original_double_softmax=False`) so `CrossEntropyLoss` optimizes raw logits directly and `Softmax` produces calibrated probabilities for entropy monitoring and LIME/SHAP.

### Component 3: Label-Free Multi-Signal Drift Monitor (`HybridLabelFreeDriftDetector`)
- Monitors every incoming traffic window $W_t$ **without requiring true labels**:
  1. **Top-$k$ Two-Sample KS Statistic** ($D_{\text{KS}}^{(k)}$): Detects marginal input feature shifts.
  2. **Top-$k$ Population Stability Index** ($\text{PSI}^{(k)}$): Quantifies symmetric divergence across quantile bins.
  3. **Representation-Space Unbiased RBF $\text{MMD}^2$**: Operates on the 128-dim penultimate BiLSTM embeddings $z = \phi_\theta(x)$ using median-heuristic kernel bandwidth.
  4. **Normalized Predictive Entropy Shift ($z_H$)**: Measures excess classification uncertainty on $W_t$ relative to the stationary validation baseline.
- Auto-calibrates thresholds ($\mu_{\text{null}} + 3.5\sigma_{\text{null}} + \delta$) on stationary validation sub-windows prior to deployment to control false alarms, plus a 1-window cooldown hysteresis.

### Component 4: Selective Replay Adaptation & Dual-Tier INT8 Re-Quantization
- **Budgeted Uncertainty-Stratified Querying:** On drift alarm only, selects at most $B_L$ samples (60% highest predictive entropy near the decision boundary + 40% uniform random samples for unbiased distribution coverage) for analyst verification, cutting labeling load by ~80%–95% vs. full supervised streaming.
- **Class-Balanced Reservoir Replay Buffer ($\mathcal{M}$):** Fixed capacity ($M = 4000$ vectors, ~650 KB raw float32) split evenly across all observed classes (retaining 50% historical + 50% recent per class) to protect minority attacks (`Worms`, `Shellcode`, `Backdoor`, `Analysis`) and prevent catastrophic forgetting on recurring regimes.
- **Proximal Regularized Fine-Tuning:** Updates FP32 shadow weights for $E_{\text{adapt}} = 6$ epochs using inverse-frequency class-weighted cross-entropy plus proximal anchoring $\frac{\lambda}{2}\|\theta - \theta_{\text{prev}}\|_2^2$ and gradient norm clipping (`max_norm=5.0`).
- **Atomic Re-Quantization:** Converts updated FP32 shadow weights to INT8 (`torch.ao.quantization.quantize_dynamic`) and swaps the deployed inference model atomically. We evaluate both `{nn.LSTM}` quantization (exact Khan et al. parity, ~110–132 KB) and `{nn.LSTM, nn.Linear}` full dynamic quantization (~80–95 KB).

### Component 5: Explainability Auditing (LIME & SHAP)
- Computes aggregated local explanations via both **LIME** and **KernelSHAP** across normal and malicious samples at three lifecycle checkpoints: (1) pre-drift baseline, (2) drifted pre-adaptation, and (3) post-adaptation.
- Quantifies explanation stability using Spearman rank correlation ($\rho$), cosine similarity, and Top-10 Jaccard feature overlap.

---

## 4. Computational Complexity & Design Trade-Offs

| Operation | Complexity per Window $W_t$ (size $N$, dim $d$, hidden $h=64$) | Trigger Frequency | Edge Feasibility |
|---|---|---|---|
| INT8 Forward Inference | $O(N (d \cdot 128 + 128 \cdot 64 + 8 h^2))$ | Every window | Sub-millisecond/sample on CPU; ~110–132 KB storage |
| Label-Free Drift Monitor (KS + PSI + MMD + Entropy) | $O(d N \log N + m^2 h)$ ($m \le 300$ subsample for MMD) | Every window | ~15–40 ms per 1,500-flow window on CPU |
| Selective Replay Adaptation + INT8 Re-Quantization | $O(E_{\text{adapt}} \cdot (B_L + R) \cdot P)$ ($P \approx 75\text{k}$ params) | **Only on drift alarms** | ~0.4–1.5 s per drift event on CPU; < 10 ms re-quantization |
| Replay Buffer Storage | $O(M \cdot d)$ ($M=4000, d=42 \implies \approx 656\text{ KB}$) | Persistent in RAM | Easily fits on Raspberry Pi / edge IoT gateways |

**Key Trade-Offs:**
- *Zero-Label Self-Training vs. Budgeted Analyst Verification:* Pure pseudo-labeling requires zero labels but risks confirmation-bias collapse under real concept drift (unseen attacks); we explicitly test both in ablations.
- *Static GA Pruning vs. Full Features:* GA slightly shrinks the first linear layer (~10–15 KB) but may discard features critical for detecting future unseen attacks; we evaluate both explicitly in Phase 7–8.
