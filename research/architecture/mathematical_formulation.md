# Phase 6: Mathematical Formulation of `A-DL-IID`

## 1. Input Space, Streaming Traffic & Distribution Shift

Let $\mathcal{X} \subseteq \mathbb{R}^d$ denote the leakage-sanitized $d$-dimensional network flow feature space (after train-only standardization and outlier clipping), and let $\mathcal{Y} = \{0, 1, \dots, C-1\}$ denote the intrusion label space ($C = 2$ for binary benign/attack detection; $C = 10$ for UNSW-NB15 multi-class attack categorization).

An evolving IoT network generates a chronological sequence of traffic windows $\{W_t\}_{t=0}^{T-1}$, where each window $W_t = \{(x_{t,i}, y_{t,i})\}_{i=1}^{N}$ is drawn from an underlying time-varying joint distribution $P_t(X, Y)$:
$$P_t(X, Y) = P_t(Y \mid X)\, P_t(X) = P_t(X \mid Y)\, P_t(Y)$$

The initial model is trained on a labeled historical dataset $\mathcal{D}_0 \sim P_0(X, Y)$. Non-stationarity occurs between windows $t$ and $t'$ whenever $P_t(X, Y) \neq P_{t'}(X, Y)$, decomposing into:
- **Covariate Shift:** $P_t(X) \neq P_{t'}(X),\; P_t(Y \mid X) = P_{t'}(Y \mid X)$.
- **Prior Shift:** $P_t(Y) \neq P_{t'}(Y),\; P_t(X \mid Y) = P_{t'}(X \mid Y)$.
- **Real Concept Drift:** $P_t(Y \mid X) \neq P_{t'}(Y \mid X)$.

---

## 2. Intrusion Classification Function & Dynamic Quantization

The shadow FP32 `DNN-BiLSTM` classifier $f_\theta : \mathbb{R}^d \to \mathbb{R}^C$ with parameters $\theta = (\theta_{\text{DNN}}, \theta_{\text{BiLSTM}}, \theta_{\text{cls}})$ maps an input flow $x \in \mathbb{R}^d$ through a representation encoder $\phi_\theta : \mathbb{R}^d \to \mathbb{R}^{2h}$ ($h = 64$):
$$u_1 = \operatorname{ReLU}(W_1 x + b_1) \in \mathbb{R}^{128}, \qquad u_2 = \operatorname{ReLU}(W_2 u_1 + b_2) \in \mathbb{R}^{64}$$
$$z = \phi_\theta(x) = \big[\overrightarrow{\operatorname{LSTM}}(u_2);\; \overleftarrow{\operatorname{LSTM}}(u_2)\big] \in \mathbb{R}^{2h}$$
where forward and backward gates follow standard LSTM recurrence (Eqs. 1–13 of Khan et al., 2025) over the reshaped singleton step $(1, 64)$, followed by linear classification logits and calibrated softmax probabilities:
$$f_\theta(x) = W_3 z + b_3 \in \mathbb{R}^C, \qquad p_\theta(y = c \mid x) = \frac{\exp(f_\theta(x)_c)}{\sum_{k=0}^{C-1} \exp(f_\theta(x)_k)}$$

**Post-Training Dynamic Quantization Operator $\mathcal{Q}_8$:**
To meet IoT edge memory constraints, each targeted weight tensor $W \in \theta_{\text{BiLSTM}}$ (and optionally $\theta_{\text{DNN}}, \theta_{\text{cls}}$) is mapped via symmetric/affine per-tensor INT8 quantization:
$$\widehat{W} = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{W}{s_W}\right) + z_W,\; -128,\; 127\right), \qquad \widetilde{W} = s_W (\widehat{W} - z_W)$$
yielding the deployed lightweight classifier $f_{\tilde{\theta}} = \mathcal{Q}_8(f_\theta)$ with quantization perturbation $\Delta \theta = \tilde{\theta} - \theta$, where activations are quantized dynamically at runtime. Under Lipschitz continuity of $f_\theta$ with constant $L_f$, the logit perturbation satisfies $\|f_{\tilde{\theta}}(x) - f_\theta(x)\|_2 \le L_f \|\Delta\theta\|_2 \|x\|_2$, preserving decision boundaries when quantization error is small relative to classification margin.

---

## 3. Label-Free Multi-Signal Drift Detection Function

At deployment time, true labels $Y_t$ are **not** immediately observed. Let $W_{\text{ref}}$ be the reference unlabeled traffic window (with penultimate representations $Z_{\text{ref}} = \{\phi_\theta(x) : x \in W_{\text{ref}}\}$ and baseline entropy statistics $(\mu_H, \sigma_H)$). Given incoming unlabeled window $W_t$, the drift monitor $g(W_t; W_{\text{ref}}, f_{\tilde{\theta}})$ computes four complementary label-free statistics:

1. **Top-$k$ Multivariate Kolmogorov–Smirnov Statistic:**
   For each feature $j \in \{1, \dots, d\}$ with empirical CDFs $\hat{F}_{\text{ref}, j}$ and $\hat{F}_{t, j}$:
   $$D_j(W_t) = \sup_{u \in \mathbb{R}} \big|\hat{F}_{\text{ref}, j}(u) - \hat{F}_{t, j}(u)\big|, \qquad D_{\text{KS}}^{(k)}(W_t) = \frac{1}{k} \sum_{r=1}^{k} D_{(d-r+1)}(W_t)$$
   where $D_{(1)} \le \dots \le D_{(d)}$ are the order statistics.

2. **Top-$k$ Population Stability Index (PSI):**
   Partitioning feature $j$ into $B=10$ reference quantile bins with proportions $q_{j,b}$ (reference) and $p_{j,b}$ (current):
   $$\operatorname{PSI}_j(W_t) = \sum_{b=1}^{B} (p_{j,b} - q_{j,b}) \ln\!\left(\frac{p_{j,b}}{q_{j,b}}\right), \qquad \operatorname{PSI}^{(k)}(W_t) = \frac{1}{k} \sum_{r=1}^{k} \operatorname{PSI}_{(d-r+1)}(W_t)$$

3. **Unbiased Representation-Space RBF Maximum Mean Discrepancy ($\widehat{\operatorname{MMD}}^2$):**
   On $m$-sample subsets $Z_{\text{ref}}$ and $Z_t$ in $\mathbb{R}^{2h}$ with Gaussian RBF kernel $k_\gamma(z, z') = \exp(-\gamma \|z - z'\|_2^2)$ ($\gamma = (2 \cdot \operatorname{median}(\|z_i - z'_j\|_2^2))^{-1}$):
   $$\widehat{\operatorname{MMD}}^2(Z_{\text{ref}}, Z_t) = \frac{1}{m(m-1)} \sum_{i \neq j} k_\gamma(z_i, z_j) + \frac{1}{m(m-1)} \sum_{i \neq j} k_\gamma(z'_i, z'_j) - \frac{2}{m^2} \sum_{i,j} k_\gamma(z_i, z'_j)$$
   Because $k_\gamma$ is a characteristic kernel, $\operatorname{MMD}^2(P_Z, Q_Z) = 0 \iff P_Z = Q_Z$ (Gretton et al., 2012), enabling multivariate detection of structural shifts in learned attack representations.

4. **Normalized Predictive Entropy Excursion ($z_H$):**
   $$H(x) = -\frac{1}{\ln C} \sum_{c=0}^{C-1} p_{\tilde{\theta}}(y=c \mid x) \ln p_{\tilde{\theta}}(y=c \mid x) \in [0, 1], \qquad z_H(W_t) = \frac{\frac{1}{N}\sum_{x \in W_t} H(x) - \mu_H}{\sigma_H}$$

**Calibrated Composite Trigger:**
Given stationary-calibrated thresholds $(\tau_{\text{KS}}, \tau_{\text{PSI}}, \tau_{\text{MMD}}, \tau_H)$ and cooldown counter $c_t$:
$$S(W_t) = 0.30\,\frac{D_{\text{KS}}^{(k)}}{\tau_{\text{KS}}} + 0.20\,\frac{\operatorname{PSI}^{(k)}}{\tau_{\text{PSI}}} + 0.30\,\frac{\widehat{\operatorname{MMD}}^2}{\tau_{\text{MMD}}} + 0.20\,\frac{\max(z_H, 0)}{\tau_H}$$
$$a_t = \mathbb{I}\!\left[c_t > c_{\min} \;\wedge\; \Big(S(W_t) \ge 1.0 \;\vee\; \big(\widehat{\operatorname{MMD}}^2 > \tau_{\text{MMD}} \wedge (D_{\text{KS}}^{(k)} > \tau_{\text{KS}} \vee z_H > \tau_H)\big) \;\vee\; \max_m r_m \ge 1.5\Big)\right]$$
where $r_m$ denotes individual threshold ratios.

---

## 4. Selective Adaptation & Continual Optimization Objective

When $a_t = 1$, `A-DL-IID` queries a bounded labeled batch $\mathcal{B}_t \subset W_t$ of size $|\mathcal{B}_t| \le B_L$ using uncertainty-stratified sampling (top $0.6 B_L$ samples by $H(x)$ plus $0.4 B_L$ uniform random samples) and draws a class-balanced replay batch $\mathcal{R}_t \sim \mathcal{M}_{t-1}$ of size $|\mathcal{R}_t| = \lfloor \rho B_L \rfloor$ from the bounded reservoir buffer ($|\mathcal{M}| \le M$).

Let $\theta^{(t-1)}$ denote the FP32 shadow parameters before adaptation and $\mathcal{U}_t = \mathcal{B}_t \cup \mathcal{R}_t$. The updated parameters $\theta^{(t)}$ minimize the **class-weighted proximal continual loss**:
$$\mathcal{L}_{\text{adapt}}\big(\theta;\; \mathcal{U}_t, \theta^{(t-1)}\big) = \frac{1}{|\mathcal{U}_t|} \sum_{(x, y) \in \mathcal{U}_t} w_y\, \ell_{\text{CE}}\big(f_\theta(x), y\big) + \frac{\lambda}{2} \big\|\theta - \theta^{(t-1)}\big\|_2^2$$
where the clipped inverse-frequency class weight
$$w_y = \operatorname{clip}\!\left(\frac{|\mathcal{U}_t|}{C_{\text{active}} \cdot n_y},\; 0.5,\; 5.0\right)$$
protects minority attack classes against majority-class gradient dominance, and the proximal anchor $\frac{\lambda}{2}\|\theta - \theta^{(t-1)}\|_2^2$ bounds parameter drift in directions unexcited by $\mathcal{U}_t$ to mitigate catastrophic forgetting (cf. Kirkpatrick et al. / Masana et al., 2022).

After $E_{\text{adapt}}$ Adam steps yielding $\theta^{(t)}$, the system atomically updates:
1. Deployed edge classifier: $f_{\tilde{\theta}^{(t)}} \leftarrow \mathcal{Q}_8(f_{\theta^{(t)}})$.
2. Replay memory: $\mathcal{M}_t \leftarrow \operatorname{ReservoirUpdate}(\mathcal{M}_{t-1}, \mathcal{B}_t; M)$.
3. Reference distribution: $W_{\text{ref}} \leftarrow W_t$.

---

## 5. Evaluation Objective & Adaptation Metrics

Over a stream of $T$ windows with drift onset $t_0$, we evaluate every method prequentially (**test on $W_t$ strictly BEFORE any update from $W_t$**) via:
1. **Overall & Post-Drift Detection Quality:** Mean Macro-F1, Attack F1, Benign Recall ($1 - \text{FPR}$), Attack Recall ($1 - \text{FNR}$), ROC-AUC, and PR-AUC across all windows and specifically post-drift ($t \ge t_0$).
2. **Performance Degradation ($\Delta_{\text{deg}}$):** $\text{Macro-F1}_{\text{pre}} - \min_{t \ge t_0} \text{Macro-F1}_t$.
3. **Performance Recovery ($\Delta_{\text{rec}}$):** $\text{Macro-F1}_{\text{post-adapt}} - \text{Macro-F1}_{\text{static, post}}$.
4. **Recovery Time ($T_{\text{rec}}$):** Number of windows after $t_0$ until $\text{Macro-F1}_t$ recovers within 95% of pre-drift performance (or its asymptotic adapted level).
5. **Forgetting on Recurring Regimes:** $\text{Macro-F1}(R_A, \text{first visit}) - \text{Macro-F1}(R_A, \text{revisit})$.
6. **Efficiency & Labeling Cost:** Serialized model size (KB), inference latency (ms/sample), total adaptation + re-quantization wall-clock time (s), total human labels queried ($\sum_t |\mathcal{B}_t|$), and false-alarm rate on stationary stream `S0`.
