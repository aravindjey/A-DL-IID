# Leakage-Free Data Split & Stream Disjointness Audit (v2)

**Audit Version:** v2 Corrected (`code_hash = 029fe4e5bad65c99`)  
**Verification Scope:** 10 seeds (`42, 100, 202, 303, 404, 505, 606, 707, 808, 909`) × 8 scenarios = **100 programmatic zero-overlap certificates** (`20` 5-way split certificates + `80` stream disjointness certificates)  
**Primary Source Code:** [`src/data/disjoint_splits.py`](file:///Users/arav/Desktop/RESEARCH%20PAPER/src/data/disjoint_splits.py), [`src/drift/drift_simulator.py`](file:///Users/arav/Desktop/RESEARCH%20PAPER/src/drift/drift_simulator.py), [`experiments/v2/run_v2_comparative.py`](file:///Users/arav/Desktop/RESEARCH%20PAPER/experiments/v2/run_v2_comparative.py)  
**Machine-Readable Audit Log:** [`results/v2_corrected/leakage_audit_v2.json`](file:///Users/arav/Desktop/RESEARCH%20PAPER/results/v2_corrected/leakage_audit_v2.json)  
**Regression Tests:** [`tests/test_v2_corrections.py`](file:///Users/arav/Desktop/RESEARCH%20PAPER/tests/test_v2_corrections.py) (`11 / 11` passing)

---

## 1. Purpose and v1 Defects Corrected

The independent pre-submission audit identified three structural leakage defects in the v1 synthetic evaluation harness:

1. **Evaluation-Pool Contamination of Reference & Replay Buffers (v1):** In v1 synthetic UNSW-NB15 scenarios, the drift monitor's reference buffer (`X_ref`) and initial experience replay buffer (`X_replay_init`) were drawn from the same held-out test/evaluation pool (`X_te`) from which synthetic stream windows were subsequently sampled.
2. **Inter-Window Bootstrap Duplication (v1):** In v1 `build_controlled_stream()`, windows were drawn independently with replacement (`rng.choice`), allowing identical evaluation flows to reappear across multiple windows (including both pre-drift and post-drift windows).
3. **Confounded Unseen-Attack Stream Construction (v1):** The v1 `UNSW_unseen_attack_emergence` stream mixed three distinct shifts simultaneously: unseen attack families, official train-to-test capture shift, and an undocumented `0.55` synthetic covariate shift.

Version 2 eliminates all three defects via **globally unique integer sample identifiers**, **5-way stratified disjoint splitting**, **strictly non-overlapping stream window slicing**, and **programmatic runtime assertions** that raise `AssertionError` on any non-zero overlap.

---

## 2. Global Sample ID Namespace

Every raw flow record is assigned a globally unique, non-overlapping 64-bit integer sample identifier (`sample_ids`) prior to splitting or preprocessing:

| Data Partition | Global `sample_ids` Range | Raw Flow Count | Role in v2 Evaluation |
| :--- | :--- | ---: | :--- |
| UNSW-NB15 Official Training CSV (`UNSW_NB15_training-set.csv`) | `[0, 175,340]` | 175,341 | 5-way disjoint split for `UNSW_Full` (5 scenarios) and `UNSW_KnownOnly` + same-capture unseen attack pool (2 scenarios) |
| UNSW-NB15 Official Testing CSV (`UNSW_NB15_testing-set.csv`) | `[1,000,000, 1,082,331]` | 82,332 | Strictly post-drift windows `w = 6..17` of `UNSW_natural_official_shift` ONLY |
| CICIDS2017 Tuesday (chronologically subsampled) | `[2,000,000, 2,044,999]` | 45,000 | Initial pool (part of `init_df`) |
| CICIDS2017 Wednesday first 70% (chronologically subsampled) | `[3,000,000, 3,031,498]` | 31,499 | Initial pool (part of `init_df`) |
| CICIDS2017 Wednesday final 30% (`Wed_InDist`) | `[3,031,499, 3,044,999]` | 13,501 | Stream windows `w = 0..2` (`Wed_InDist`) |
| CICIDS2017 Thursday WebAttacks (`Thu_WebAttacks`) | `[4,000,000, 4,023,999]` | 24,000 | Stream windows `w = 3..6` (`Thu_WebAttacks`) |
| CICIDS2017 Friday DDoS (`Fri_DDoS`) | `[5,000,000, 5,023,999]` | 24,000 | Stream windows `w = 7..10` (`Fri_DDoS`) |
| CICIDS2017 Friday PortScan (`Fri_PortScan`) | `[6,000,000, 6,023,999]` | 24,000 | Stream windows `w = 11..14` (`Fri_PortScan`) |

---

## 3. Strictly Disjoint Partition Design

### 3.1 Five-Way Disjoint Partition (`make_disjoint_five_way_split`)

Implemented in [`src/data/disjoint_splits.py`](file:///Users/arav/Desktop/RESEARCH%20PAPER/src/data/disjoint_splits.py#L57-L96), every seed constructs five mutually exclusive stratified partitions before fitting any preprocessor, feature selector, model, drift detector, or replay buffer:

| Split Role | Fraction | Permitted Usage ONLY | `UNSW_Full` Count | `UNSW_KnownOnly` Count | `CICIDS2017` Init Split |
| :--- | :---: | :--- | ---: | ---: | ---: |
| `train` | 60% (CICIDS: 70%) | Preprocessor fitting (`fit_transform`), GA feature selection (seed 42 only), base model & baseline fitting | 105,204 | 88,545 | 53,549 |
| `val` | 10% (CICIDS: 14%) | Early stopping & GA validation fitness ONLY | 17,534 | 14,758 | 10,710 |
| `ref_cal` | 5% (CICIDS: 8%) | Unlabeled drift-detector reference distribution & stationary threshold calibration (`[:4000]`) ONLY | 8,767 | 7,379 | 6,120 |
| `replay_init` | 5% (CICIDS: 8%) | Initial labeled experience-replay reservoir seeding (`[:4000]`) ONLY | 8,767 | 7,379 | 6,120 |
| `stream_pool` | 20% (CICIDS: future days) | Non-overlapping stream evaluation windows ONLY | 35,069 | 29,516 | 85,501 raw (30,000 streamed) |
| **Total** | **100%** | **All 10 pairwise intersections asserted `== 0`** | **175,341** | **147,577** | **162,000** |

**Note on `UNSW_KnownOnly` + Same-Capture Unseen Attacks:** From the `175,341` flows in `UNSW_NB15_training-set.csv`, `147,577` belong to `Normal` + known attacks (`Generic`, `Exploits`, `Fuzzers`, `DoS`, `Reconnaissance`) and `27,764` belong to held-out unseen attack families (`Analysis`, `Backdoor`, `Shellcode`, `Worms`). All `27,764` unseen-attack rows are excluded from `train`, `val`, `ref_cal`, and `replay_init`, and are drawn exclusively from the **same official training capture** (`ids_unsw_tr[unseen_pos]`) into post-drift windows `w = 6..17`, isolating pure unseen-attack emergence from official train-to-test capture shift.

---

## 4. Non-Overlapping Stream Window Construction & Verification Summary

Every scenario constructs strictly non-overlapping windows without replacement (`disjoint_windows=True` in `build_controlled_stream()`, non-overlapping slices in `build_disjoint_unseen_attack_stream()`, `UNSW_natural_official_shift`, and chronological `CICIDS2017_natural_multiday`). Every window carries its exact `sample_ids` array and is validated by `verify_stream_disjointness()` ([`src/data/disjoint_splits.py`](file:///Users/arav/Desktop/RESEARCH%20PAPER/src/data/disjoint_splits.py#L99-L136)) **before** any model evaluates the stream.

### Programmatic Verification Across All 10 Seeds (`leakage_audit_v2.json`)

| Scenario | Seeds Verified | Windows / Stream | Flows / Window | Total Streamed Flows | Unique Flow IDs | Max Inter-Window Duplicates | Overlap with `train` / `val` / `ref_cal` / `replay_init` | Certificate Status |
| :--- | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: |
| `UNSW_stationary` | 10 / 10 | 18 | 1,500 | 27,000 | 27,000 | **0** | **0 / 0 / 0 / 0** | PASS |
| `UNSW_natural_official_shift` | 10 / 10 | 18 | 1,500 | 27,000 | 27,000 | **0** | **0 / 0 / 0 / 0** | PASS |
| `UNSW_pure_sudden_covariate` | 10 / 10 | 18 | 1,500 | 27,000 | 27,000 | **0** | **0 / 0 / 0 / 0** | PASS |
| `UNSW_gradual_covariate` | 10 / 10 | 18 | 1,500 | 27,000 | 27,000 | **0** | **0 / 0 / 0 / 0** | PASS |
| `UNSW_recurring_regime` | 10 / 10 | 18 | 1,500 | 27,000 | 27,000 | **0** | **0 / 0 / 0 / 0** | PASS |
| `UNSW_pure_unseen_attacks` | 10 / 10 | 18 | 1,200 | 21,600 | 21,600 | **0** | **0 / 0 / 0 / 0** | PASS |
| `UNSW_unseen_plus_covariate` | 10 / 10 | 18 | 1,200 | 21,600 | 21,600 | **0** | **0 / 0 / 0 / 0** | PASS |
| `CICIDS2017_natural_multiday` | 10 / 10 | 15 | 2,000 | 30,000 | 30,000 | **0** | **0 / 0 / 0 / 0** | PASS |

- **Total 5-Way Partition Certificates Checked:** `20 / 20` (`10` seeds × `UNSW_Full` + `10` seeds × `UNSW_KnownOnly`) — **all 10 pairwise intersections strictly `0`**.
- **CICIDS2017 4-Way Init Disjointness Assertions:** `10 / 10` seeds asserted strictly `0` across all 6 pairwise combinations of `train`, `val`, `ref_cal`, and `replay_init`.
- **Total Stream Disjointness Certificates Checked:** `80 / 80` — **0 inter-window duplicates and 0 forbidden-split overlaps across all 2,082,000 streamed flow evaluations per model**.

---

## 5. Residual Limitations Disclosed

1. **Exact-Row Duplicates in Public Raw CSVs:** The global ID check guarantees that no row index appears in more than one split or more than one window. Like all public benchmarks built on `UNSW-NB15` and `CICIDS2017`, two distinct raw CSV rows may occasionally share identical feature vectors (e.g., repeated background keep-alive flows). Deduplicating identical raw feature rows is an orthogonal dataset-cleaning choice and is not claimed to have been performed here; our guarantee is strict **record-level zero overlap** across all five splits and all stream windows.
2. **GA Feature Subset Reuse Across Seeds:** Within v2, GA feature selection is executed on seed 42's strictly isolated `train`/`val` splits (`UNSW_Full`: 9 features; `UNSW_Known`: 8 features; `CICIDS2017`: 30 features) and cached for seeds 100–909. Because seeds 100–909 re-split `UNSW_NB15_training-set.csv`, seed 42's `train`/`val` rows partially overlap with other seeds' `stream_pool` solely through the 8–9 binary feature-mask indices selected on seed 42 (not weights or scalers). Notably, `Static_DL_IID_GA_INT8` is a *baseline* that consistently underperforms full-feature `Static_DL_IID_INT8` and `A-DL-IID` across all 8 scenarios, so this caching cannot inflate any proposed-method result.
