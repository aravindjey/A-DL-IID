"""Priority 6: Isolated Component-Level Latency & Overhead Benchmark (v2).

Independently benchmarks with warm-up iterations and 30 repeated trials:
  1. INT8 inference (batch=512 over 1,500-flow window + single-flow latency)
  2. Representation extraction (FP32 128-d BiLSTM embedding)
  3. KS monitoring (Top-k two-sample KS across d features)
  4. PSI monitoring (Top-k 10-bin PSI across d features)
  5. MMD monitoring (Unbiased RBF-MMD^2, m=300)
  6. Entropy monitoring (Normalized predictive Shannon entropy)
  7. Complete window-processing time (INT8 + embedding + all 4 drift monitors)
  8. Adaptation fine-tuning time (FP32 shadow, B=300 + 450 replay, 6 epochs)
  9. Re-quantization and atomic model-swap time (INT8 LSTM-only & INT8 Full)

Reports mean, median, std, P95, P99, and full hardware/software specs.
"""

from __future__ import annotations

import copy
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.adaptation.replay import ClassBalancedReplayBuffer
from src.adaptation.updater import AdaptationConfig, adapt_dliid_model
from src.data.disjoint_splits import make_disjoint_five_way_split
from src.data.loaders import load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.drift.detectors import (
    HybridLabelFreeDriftDetector,
    compute_multivariate_ks,
    compute_multivariate_psi,
    compute_prediction_entropy,
    compute_rbf_mmd2,
)
from src.models.original_dliid import DNNBiLSTM, measure_model_size_kb, quantize_dliid_dynamic
from src.utils.logging import save_json
from src.utils.reproducibility import configure_quantization_engine, set_global_seed


def summarize_timings(vals_ms: list[float], n_samples_per_iter: int | None = None) -> dict[str, float]:
    arr = np.asarray(vals_ms, dtype=np.float64)
    out = {
        "n_trials": int(len(arr)),
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "std_ms": float(np.std(arr, ddof=1)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }
    if n_samples_per_iter is not None and n_samples_per_iter > 0:
        out["mean_ms_per_sample"] = float(out["mean_ms"] / n_samples_per_iter)
        out["median_ms_per_sample"] = float(out["median_ms"] / n_samples_per_iter)
        out["p95_ms_per_sample"] = float(out["p95_ms"] / n_samples_per_iter)
        out["throughput_samples_per_sec"] = float(1000.0 * n_samples_per_iter / max(out["mean_ms"], 1e-9))
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "results/v2_corrected"
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_quantization_engine()
    set_global_seed(42)

    tr_df, _ = load_unsw_nb15(
        root / "data/raw/unsw_nb15/UNSW_NB15_training-set.csv",
        root / "data/raw/unsw_nb15/UNSW_NB15_testing-set.csv",
    )
    X_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    y_all = tr_df["label"].to_numpy(dtype=np.int64)
    split = make_disjoint_five_way_split(y_all, seed=42, dataset_tag="UNSW_latency_bench")
    prep = TabularIDSPreprocessor()
    prep.fit(X_df.iloc[split.train_idx])
    X_ref = prep.transform(X_df.iloc[split.ref_cal_idx[:4000]])
    X_rep = prep.transform(X_df.iloc[split.replay_init_idx[:4000]])
    y_rep = y_all[split.replay_init_idx[:4000]]
    X_win = prep.transform(X_df.iloc[split.stream_pool_idx[:1500]])
    y_win = y_all[split.stream_pool_idx[:1500]]

    d = X_win.shape[1]
    win_n = len(X_win)
    fp32_model = DNNBiLSTM(d, 64, 1, 2, original_double_softmax=False).cpu().eval()
    int8_lstm = quantize_dliid_dynamic(fp32_model, quantize_linear=False).eval()
    int8_full = quantize_dliid_dynamic(fp32_model, quantize_linear=True).eval()

    with torch.no_grad():
        Z_ref = fp32_model.extract_representation(torch.as_tensor(X_ref, dtype=torch.float32)).numpy()
        P_ref = F.softmax(int8_lstm(torch.as_tensor(X_ref, dtype=torch.float32)), dim=1).numpy()
        Z_win = fp32_model.extract_representation(torch.as_tensor(X_win, dtype=torch.float32)).numpy()
        P_win = F.softmax(int8_lstm(torch.as_tensor(X_win, dtype=torch.float32)), dim=1).numpy()

    det = HybridLabelFreeDriftDetector(mode="hybrid", cooldown_windows=1)
    det.fit_reference(X_ref, Z_ref, P_ref, calibrate_thresholds=True, seed=42)

    warmup = 5
    trials = 30
    results: dict[str, Any] = {}

    def _run_int8_batched(model: torch.nn.Module, X: np.ndarray, bs: int = 512) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                bx = torch.as_tensor(X[s : s + bs], dtype=torch.float32)
                out.append(F.softmax(model(bx), dim=1).numpy())
        return np.concatenate(out, axis=0)

    def _run_embed_batched(model: DNNBiLSTM, X: np.ndarray, bs: int = 512) -> np.ndarray:
        out = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                bx = torch.as_tensor(X[s : s + bs], dtype=torch.float32)
                out.append(model.extract_representation(bx).numpy())
        return np.concatenate(out, axis=0)

    # 1a. INT8 LSTM batched inference (1,500-flow window)
    for _ in range(warmup):
        _run_int8_batched(int8_lstm, X_win)
    t_list = []
    for _ in range(trials):
        t0 = time.perf_counter()
        _run_int8_batched(int8_lstm, X_win)
        t_list.append((time.perf_counter() - t0) * 1000.0)
    results["1a_int8_lstm_inference_batched_1500"] = summarize_timings(t_list, win_n)

    # 1b. INT8 Full (LSTM+Linear) batched inference
    for _ in range(warmup):
        _run_int8_batched(int8_full, X_win)
    t_list = []
    for _ in range(trials):
        t0 = time.perf_counter()
        _run_int8_batched(int8_full, X_win)
        t_list.append((time.perf_counter() - t0) * 1000.0)
    results["1b_int8_full_inference_batched_1500"] = summarize_timings(t_list, win_n)

    # 1c. INT8 LSTM single-sample inference (batch=1)
    x1 = torch.as_tensor(X_win[:1], dtype=torch.float32)
    with torch.no_grad():
        for _ in range(20):
            _ = int8_lstm(x1)
        t_list = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = int8_lstm(x1)
            t_list.append((time.perf_counter() - t0) * 1000.0)
    results["1c_int8_lstm_inference_single_flow"] = summarize_timings(t_list, 1)

    # 2. Representation extraction (FP32 128-d BiLSTM embedding)
    for _ in range(warmup):
        _run_embed_batched(fp32_model, X_win)
    t_list = []
    for _ in range(trials):
        t0 = time.perf_counter()
        _run_embed_batched(fp32_model, X_win)
        t_list.append((time.perf_counter() - t0) * 1000.0)
    results["2_representation_extraction_fp32_1500"] = summarize_timings(t_list, win_n)

    # 3. KS monitoring
    for _ in range(warmup):
        compute_multivariate_ks(det.X_ref_, X_win, top_k=5)
    t_list = []
    for _ in range(trials):
        t0 = time.perf_counter()
        compute_multivariate_ks(det.X_ref_, X_win, top_k=5)
        t_list.append((time.perf_counter() - t0) * 1000.0)
    results["3_ks_monitoring_1500"] = summarize_timings(t_list, win_n)

    # 4. PSI monitoring
    for _ in range(warmup):
        compute_multivariate_psi(det.X_ref_, X_win, top_k=5)
    t_list = []
    for _ in range(trials):
        t0 = time.perf_counter()
        compute_multivariate_psi(det.X_ref_, X_win, top_k=5)
        t_list.append((time.perf_counter() - t0) * 1000.0)
    results["4_psi_monitoring_1500"] = summarize_timings(t_list, win_n)

    # 5. MMD monitoring (m=300)
    for i in range(warmup):
        compute_rbf_mmd2(det.Z_ref_, Z_win, max_samples=300, seed=42 + i)
    t_list = []
    for i in range(trials):
        t0 = time.perf_counter()
        compute_rbf_mmd2(det.Z_ref_, Z_win, max_samples=300, seed=100 + i)
        t_list.append((time.perf_counter() - t0) * 1000.0)
    results["5_mmd_monitoring_m300"] = summarize_timings(t_list, win_n)

    # 6. Entropy monitoring
    for _ in range(warmup):
        _ = float(np.mean(compute_prediction_entropy(P_win)))
    t_list = []
    for _ in range(trials):
        t0 = time.perf_counter()
        _ = float(np.mean(compute_prediction_entropy(P_win)))
        t_list.append((time.perf_counter() - t0) * 1000.0)
    results["6_entropy_monitoring_1500"] = summarize_timings(t_list, win_n)

    # 7. Complete window-processing time (INT8 infer + FP32 embed + KS + PSI + MMD + Entropy)
    for i in range(warmup):
        p = _run_int8_batched(int8_lstm, X_win)
        z = _run_embed_batched(fp32_model, X_win)
        det.detect(X_win, z, p, seed=42 + i)
    t_list = []
    for i in range(trials):
        t0 = time.perf_counter()
        p = _run_int8_batched(int8_lstm, X_win)
        z = _run_embed_batched(fp32_model, X_win)
        det.detect(X_win, z, p, seed=200 + i)
        t_list.append((time.perf_counter() - t0) * 1000.0)
    results["7_complete_window_processing_1500"] = summarize_timings(t_list, win_n)

    # 8 & 9. Adaptation fine-tuning time & Atomic INT8 re-quantization + swap time
    adapt_cfg = AdaptationConfig(
        label_budget_per_trigger=300, replay_ratio=1.5, adapt_epochs=6,
        adapt_batch_size=64, adapt_lr=5e-4, proximal_lambda=1e-3,
    )
    ft_times, rq_lstm_times, rq_full_times, tot_adapt_times = [], [], [], []
    for i in range(15):
        m_copy = copy.deepcopy(fp32_model)
        rb = ClassBalancedReplayBuffer(max_size=4000, seed=42 + i)
        rb.add(X_rep, y_rep)
        _, _, ov = adapt_dliid_model(m_copy, X_win[:300], y_win[:300], rb, adapt_cfg, seed=42 + i)
        if i >= 3:  # skip 3 warm-up runs
            ft_times.append(ov["finetune_time_sec"] * 1000.0)
            rq_lstm_times.append(ov["requantize_time_sec"] * 1000.0)
            tot_adapt_times.append(ov["total_adapt_time_sec"] * 1000.0)

    # Standalone INT8 Full re-quantization timing
    for _ in range(warmup):
        _ = quantize_dliid_dynamic(fp32_model, quantize_linear=True)
    for _ in range(trials):
        t0 = time.perf_counter()
        _ = quantize_dliid_dynamic(fp32_model, quantize_linear=True)
        rq_full_times.append((time.perf_counter() - t0) * 1000.0)

    results["8_adaptation_finetune_B300_6ep"] = summarize_timings(ft_times)
    results["9a_requantize_swap_int8_lstm"] = summarize_timings(rq_lstm_times)
    results["9b_requantize_swap_int8_full"] = summarize_timings(rq_full_times)
    results["9c_total_adaptation_plus_swap"] = summarize_timings(tot_adapt_times)

    env_meta = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "quant_engine": torch.backends.quantized.engine,
        "torch_num_threads": torch.get_num_threads(),
        "window_size": win_n,
        "n_features": d,
        "fp32_size_kb": float(measure_model_size_kb(fp32_model)),
        "int8_lstm_size_kb": float(measure_model_size_kb(int8_lstm)),
        "int8_full_size_kb": float(measure_model_size_kb(int8_full)),
    }

    payload = {"environment": env_meta, "components": results}
    save_json(payload, out_dir / "latency_benchmark.json")

    rows = []
    for k, v in results.items():
        rows.append({"component": k, **v})
    df_lat = pd.DataFrame(rows)
    df_lat.to_csv(out_dir / "latency_benchmark.csv", index=False)
    print(df_lat[["component", "n_trials", "mean_ms", "median_ms", "std_ms", "p95_ms", "p99_ms"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
