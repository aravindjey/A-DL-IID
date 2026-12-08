"""Paired statistical hypothesis tests, effect sizes, and confidence intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def summarize_runs(values: list[float] | np.ndarray, confidence: float = 0.95) -> dict[str, float]:
    """Compute mean, std, median, and t-distribution confidence interval across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        se = std / np.sqrt(n)
        t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
        ci_half = t_crit * se
    else:
        ci_half = 0.0
    return {
        "n": int(n),
        "mean": mean,
        "std": std,
        "median": float(np.median(arr)),
        "ci95_low": mean - ci_half,
        "ci95_high": mean + ci_half,
    }


def paired_comparison(
    proposed: list[float] | np.ndarray,
    baseline: list[float] | np.ndarray,
) -> dict[str, Any]:
    """Run paired t-test, Wilcoxon signed-rank test, and Cohen's d on matched-seed runs."""
    a = np.asarray(proposed, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Paired arrays must have equal length.")
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohens_d = float(mean_diff / std_diff) if std_diff > 1e-12 else (float("inf") if mean_diff != 0 else 0.0)

    if len(diff) >= 2 and std_diff > 1e-12:
        t_stat, t_p = stats.ttest_rel(a, b)
    else:
        t_stat, t_p = 0.0, 1.0

    try:
        if np.allclose(diff, 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_stat, w_p = stats.wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")

    return {
        "mean_proposed": float(np.mean(a)),
        "mean_baseline": float(np.mean(b)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "cohens_d": cohens_d,
        "paired_t_stat": float(t_stat),
        "paired_t_p": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(w_p),
        "significant_p05": bool(t_p < 0.05),
    }
