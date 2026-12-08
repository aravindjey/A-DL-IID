"""Data integrity and leakage prevention checks."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.data.preprocessing import LEAKY_IDENTIFIERS


def assert_no_leakage_columns(columns: Iterable[str], forbidden_extra: Iterable[str] = ()) -> None:
    """Fail loudly if identifier or target-leakage columns remain in feature matrix."""
    forbidden = set(LEAKY_IDENTIFIERS) | {c.lower() for c in forbidden_extra}
    present = [c for c in columns if str(c).strip().lower() in forbidden]
    if present:
        raise ValueError(f"Data leakage violation: forbidden columns found in features: {present}")


def assert_finite_array(arr: np.ndarray, name: str = "array") -> None:
    """Verify array contains no NaN or Inf values."""
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"{name} contains {n_bad} non-finite values.")


def summarize_dataset_split(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, object]:
    """Produce a compact verifiable summary of a preprocessed dataset split."""
    assert_finite_array(X, f"{name}.X")
    vals, counts = np.unique(y, return_counts=True)
    return {
        "split": name,
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "class_counts": {str(v): int(c) for v, c in zip(vals, counts)},
    }
