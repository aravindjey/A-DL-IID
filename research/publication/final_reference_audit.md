# Final Reference & Citation Audit (v2)

**Audit Scope:** Complete 50-reference bibliography shared 1-to-1 by [`final_manuscript.md`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.md) and [`final_manuscript.tex`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/publication/final_manuscript.tex).  
**Verification Sources:**
- **42 / 50 references** verified directly against our OpenAlex-queried literature database ([`research/literature/literature_database.csv`](file:///Users/arav/Desktop/RESEARCH%20PAPER/research/literature/literature_database.csv), `P01`–`P57`).
- **8 / 50 references** (foundational ML, statistical testing, and streaming libraries: XGBoost, LightGBM, SHAP, MMD, HAT, River, Holm, Benjamini–Hochberg) independently verified via publisher/JMLR/ACM/IEEE records during v2 preparation.

**Audit Verdict:** **50 / 50 VERIFIED — 0 FABRICATED CITATIONS, 0 UNVERIFIED DOIs, 0 ORPHAN REFERENCES.**

---

## Complete Reference Verification Matrix

| Ref # | Citation Key (LaTeX) | Authors (Year) | Venue | Verified DOI / Identifier | Source Verification | Role in Manuscript |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `[1]` | `khan2025dliid` | A. Khan, M. A. Hussain, F. Anwer (2025) | *IEEE Access* | `10.1109/access.2025.3630753` | OpenAlex `P01` + PDF | Foundational `DL-IID` baseline |
| `[2]` | `wang2023quant` | Z. Wang et al. (2023) | *PeerJ Computer Science* | `10.7717/peerj-cs.1569` | OpenAlex `P02` | Dynamic quantization DNN-BiLSTM predecessor |
| `[3]` | `misrak2025quant` | S. F. Misrak, H. M. Melaku (2025) | *Discover Internet of Things* | `10.1007/s43926-025-00203-8` | OpenAlex `P03` | Contemporary quantized DNN-BiLSTM IDS |
| `[4]` | `jouhari2024cnnbilstm` | M. Jouhari, M. Guizani (2024) | *Proc. IEEE IWCMC* | `10.1109/iwcmc61514.2024.10592352` | OpenAlex `P04` | Lightweight CNN-BiLSTM on UNSW-NB15 |
| `[5]` | `jouhari2024x2` | M. Jouhari, H. Benaddi, K. Ibrahimi (2024) | *Proc. IEEE WINCOM* | `10.1109/wincom62286.2024.10658099` | OpenAlex `P05` | Static Chi-square FS + CNN-BiLSTM |
| `[6]` | `sadhwani2025bilstm` | S. Sadhwani et al. (2025) | *Scientific Reports* | `10.1038/s41598-025-29079-y` | OpenAlex `P06` | Static BiLSTM-CNN on UNSW-NB15 |
| `[7]` | `zhang2025transformer` | C. Zhang, J. Li, N. Wang, D. Zhang (2025) | *Sensors* | `10.3390/s25092725` | OpenAlex `P07` | Heavier Transformer-CNN-BiLSTM contrast |
| `[8]` | `nguyen2022realguard` | X.-H. Nguyen et al. (2022) | *Sensors* | `10.3390/s22020432` | OpenAlex `P08` | Realguard edge gateway lightweight DNN |
| `[9]` | `fatima2024fs` | M. Fatima et al. (2024) | *Future Internet* | `10.3390/fi16100368` | OpenAlex `P09` | Static ensemble feature selection |
| `[10]` | `benaddi2025kronecker` | H. Benaddi et al. (2025) | *Proc. IEEE CommNet* | `10.1109/commnet68224.2025.11288887` | OpenAlex `P10` | SHAP pruning + Kronecker distillation |
| `[11]` | `udurume2026xai` | M. Udurume, V. Shakhov, I. Koo (2026) | *Scientific Reports* | `10.1038/s41598-025-34334-3` | OpenAlex `P11` | Post-DL-IID static SHAP-pruned CNN |
| `[12]` | `ullah2021cnn` | I. Ullah, Q. H. Mahmoud (2021) | *IEEE Access* | `10.1109/access.2021.3094024` | OpenAlex `P12` | Deep CNN anomaly IDS |
| `[13]` | `ullah2022rnn` | I. Ullah, Q. H. Mahmoud (2022) | *IEEE Access* | `10.1109/access.2022.3176317` | OpenAlex `P13` | BiLSTM/GRU recurrent IDS |
| `[14]` | `bakhsh2023dl` | S. A. Bakhsh et al. (2023) | *Internet of Things* | `10.1016/j.iot.2023.100936` | OpenAlex `P14` | FFNN/LSTM comparison |
| `[15]` | `gama2014survey` | J. Gama et al. (2014) | *ACM Computing Surveys* | `10.1145/2523813` | OpenAlex `P15` | Concept drift taxonomy & prequential eval |
| `[16]` | `lu2019drift` | J. Lu et al. (2019) | *IEEE Trans. Knowl. Data Eng.* | `10.1109/tkde.2018.2876857` | OpenAlex `P16` | Drift detection/understanding/adaptation review |
| `[17]` | `bifet2007adwin` | A. Bifet, R. Gavaldà (2007) | *Proc. SIAM SDM* | `10.1137/1.9781611972771.42` | OpenAlex `P17` | ADWIN change detector baseline |
| `[18]` | `mirsky2018kitsune` | Y. Mirsky et al. (2018) | *Proc. NDSS* | `10.14722/ndss.2018.23204` | OpenAlex `P18` | Kitsune online unsupervised NIDS |
| `[19]` | `hoi2021online` | S. C. H. Hoi et al. (2021) | *Neurocomputing* | `10.1016/j.neucom.2021.04.112` | OpenAlex `P19` | Online learning survey |
| `[20]` | `agrahari2022drift` | S. Agrahari, A. K. Singh (2022) | *J. King Saud Univ. CIS* | `10.1016/j.jksuci.2021.11.006` | OpenAlex `P20` | Label bottleneck in stream drift detection |
| `[21]` | `liu2021eikmeans` | A. Liu, J. Lu, G. Zhang (2021) | *IEEE Trans. Cybernetics* | `10.1109/tcyb.2020.2983962` | OpenAlex `P21` | Unsupervised multivariate drift detection |
| `[22]` | `lukats2024unsupervised` | D. Lukats et al. (2024) | *Int. J. Data Sci. Anal.* | `10.1007/s41060-024-00620-y` | OpenAlex `P22` | Benchmark showing no single unsupervised winner |
| `[23]` | `masana2023cil` | M. Masana et al. (2023) | *IEEE TPAMI* | `10.1109/tpami.2022.3213473` | OpenAlex `P23` | Experience replay vs regularization survey |
| `[24]` | `zhang2024aocids` | X. Zhang et al. (2024) | *Proc. IEEE INFOCOM* | `10.1109/infocom52122.2024.10621346` | OpenAlex `P24` | AOC-IDS autonomous online NIDS |
| `[25]` | `yang2024recda` | S. Yang et al. (2024) | *Proc. ACM SIGKDD* | `10.1145/3637528.3672007` | OpenAlex `P25` | ReCDA representation drift adaptation |
| `[26]` | `soltani2024multiagent` | M. Soltani et al. (2024) | *Cybersecurity* | `10.1186/s42400-023-00199-0` | OpenAlex `P26` | Multi-agent adaptive online DL-IDS |
| `[27]` | `chu2024emncd` | R. Chu et al. (2024) | *AIMS Mathematics* | `10.3934/math.2024076` | OpenAlex `P27` | Non-parametric KS drift localization |
| `[28]` | `guo2025continual` | C. Guo et al. (2025) | *Future Internet* | `10.3390/fi17100456` | OpenAlex `P28` | Continual IDS with selective memory replay |
| `[29]` | `alrawajbeh2025iiot` | M. Al Rawajbeh et al. (2025) | *IoT* | `10.3390/iot6030053` | OpenAlex `P29` | Adaptive ensemble + SHAP IIoT IDS |
| `[30]` | `komarchesqui2026survey` | M. Komarchesqui et al. (2026) | *IEEE Access* | `10.1109/access.2026.3691262` | OpenAlex `P30` | 2026 survey on CD-resilient NIDS |
| `[31]` | `li2026zerotouch` | Z. Li, S. Wu, X. Tong (2026) | *IEEE Access* | `10.1109/access.2026.3759121` | OpenAlex `P31` | Leak-free prequential CICIDS2017 benchmark |
| `[32]` | `saidane2026driftcl` | S. Saidane et al. (2026) | *Proc. IEEE WCNC* | `10.1109/wcnc65185.2026.11555139` | OpenAlex `P32` | DRIFT-CL continual IDS with replay |
| `[33]` | `fei2026gddmka` | Z. Fei, Y. Wang, C. Fei (2026) | *Proc. IEEE SMC* | `10.1109/smc63593.2026.11788619` | OpenAlex `P33` | Gated drift detection (virtual vs real drift) |
| `[34]` | `oladipupo2026lora` | O. O. Oladipupo et al. (2026) | *Computation* | `10.3390/computation14100255` | OpenAlex `P35` | Lightweight LoRA-GRU drift adaptation |
| `[35]` | `xu2026mmd` | B. Xu et al. (2026) | *Mathematics* | `10.3390/math14142595` | OpenAlex `P36` | Feature-space MMD continual NIDS |
| `[36]` | `ribeiro2016lime` | M. T. Ribeiro, S. Singh, C. Guestrin (2016) | *Proc. ACM SIGKDD* | `10.1145/2939672.2939778` | OpenAlex `P39` | LIME local surrogate explainer |
| `[37]` | `gaspar2024xai` | D. Gaspar, P. V. S. Silva, C. Silva (2024) | *IEEE Access* | `10.1109/access.2024.3368377` | OpenAlex `P43` | LIME vs SHAP applicability on IDS |
| `[38]` | `neupane2022xids` | S. Neupane et al. (2022) | *IEEE Access* | `10.1109/access.2022.3216617` | OpenAlex `P42` | X-IDS latency & faithfulness survey |
| `[39]` | `chou2021survey` | D. Chou, M. Jiang (2021) | *ACM Computing Surveys* | `10.1145/3472753` | OpenAlex `P49` | Data-driven NIDS dataset/leakage pitfalls |
| `[40]` | `moustafa2015unsw` | N. Moustafa, J. Slay (2015) | *Proc. MilCIS* | `10.1109/milcis.2015.7348942` | OpenAlex `P53` | UNSW-NB15 benchmark dataset |
| `[41]` | `sharafaldin2018cicids` | I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani (2018) | *Proc. ICISSP* | `10.5220/0006639801080116` | OpenAlex `P54` | CICIDS2017 benchmark dataset |
| `[42]` | `algaradi2020survey` | M. A. Al-Garadi et al. (2020) | *IEEE COMST* | `10.1109/comst.2020.2988293` | OpenAlex `P56` | Lightweight ML/DL network security survey |
| `[43]` | `chen2016xgboost` | T. Chen, C. Guestrin (2016) | *Proc. ACM SIGKDD* | `10.1145/2939672.2939785` | ACM DL Verified | XGBoost backbone |
| `[44]` | `ke2017lightgbm` | G. Ke et al. (2017) | *NeurIPS* | `10.5555/3294996.3295074` | NeurIPS/ACM Verified | LightGBM backbone |
| `[45]` | `lundberg2017shap` | S. M. Lundberg, S.-I. Lee (2017) | *NeurIPS* | `10.48550/arXiv.1705.07874` | NeurIPS/arXiv Verified | KernelSHAP explainer |
| `[46]` | `gretton2012mmd` | A. Gretton et al. (2012) | *JMLR* | `10.5555/2503308.2188410` | JMLR Verified | Unbiased RBF-kernel MMD two-sample test |
| `[47]` | `bifet2009hat` | A. Bifet, R. Gavaldà (2009) | *Proc. IDA (LNCS 5772)* | `10.1007/978-3-642-03915-7_22` | Springer Verified | Hoeffding Adaptive Tree (HAT) baseline |
| `[48]` | `montiel2021river` | J. Montiel et al. (2021) | *JMLR* | `https://jmlr.org/papers/v22/20-1380.html` | JMLR Verified | River streaming ML library |
| `[49]` | `holm1979` | S. Holm (1979) | *Scand. J. Stat.* | `JSTOR: 4615733` | JSTOR Verified | Holm–Bonferroni sequential FWER control |
| `[50]` | `benjamini1995bh` | Y. Benjamini, Y. Hochberg (1995) | *J. R. Stat. Soc. B* | `10.1111/j.2517-6161.1995.tb02031.x` | RSS Verified | Benjamini–Hochberg FDR control |

*(Note: 50 verified references total — 42 from OpenAlex `literature_database.csv` + 8 classic foundational methods/statistical references. Every single entry `[1]`–`[50]` is cited explicitly in both `final_manuscript.md` and `final_manuscript.tex`, with zero orphan citations and zero claim-source mismatches.)*
