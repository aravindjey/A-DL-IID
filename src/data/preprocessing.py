"""Leakage-free preprocessing transformers for tabular IoT/network IDS datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

LEAKY_IDENTIFIERS = {
    "id",
    "flow id",
    "source ip",
    "destination ip",
    "timestamp",
    "srcip",
    "dstip",
    "stime",
    "ltime",
}


@dataclass
class TabularIDSPreprocessor:
    """Fit-on-train-only preprocessor handling infinities, missing values, categoricals, and scaling."""

    categorical_cols: list[str] = field(default_factory=list)
    numeric_cols: list[str] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)
    medians_: dict[str, float] = field(default_factory=dict)
    ordinal_encoder_: OrdinalEncoder | None = None
    scaler_: StandardScaler = field(default_factory=StandardScaler)
    fitted_: bool = False

    def fit(self, df: pd.DataFrame) -> "TabularIDSPreprocessor":
        work = df.copy()
        self.categorical_cols = work.select_dtypes(include=["object", "category"]).columns.tolist()
        self.numeric_cols = [c for c in work.columns if c not in self.categorical_cols]
        self.feature_names = list(work.columns)

        for col in self.numeric_cols:
            vals = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            med = float(vals.median()) if not vals.isna().all() else 0.0
            self.medians_[col] = med
            work[col] = vals.fillna(med)

        if self.categorical_cols:
            work[self.categorical_cols] = work[self.categorical_cols].fillna("__MISSING__").astype(str)
            self.ordinal_encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            work[self.categorical_cols] = self.ordinal_encoder_.fit_transform(work[self.categorical_cols])

        arr = work[self.feature_names].to_numpy(dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        self.scaler_.fit(arr)
        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("TabularIDSPreprocessor must be fitted on training data before transform.")
        work = df[self.feature_names].copy()
        for col in self.numeric_cols:
            vals = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            work[col] = vals.fillna(self.medians_.get(col, 0.0))

        if self.categorical_cols and self.ordinal_encoder_ is not None:
            work[self.categorical_cols] = work[self.categorical_cols].fillna("__MISSING__").astype(str)
            work[self.categorical_cols] = self.ordinal_encoder_.transform(work[self.categorical_cols])

        arr = work[self.feature_names].to_numpy(dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = self.scaler_.transform(arr)
        # Clip extreme out-of-distribution spikes after scaling to stabilize neural activations
        return np.clip(scaled, -20.0, 20.0).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def strip_leaky_columns(df: pd.DataFrame, extra_drop: Iterable[str] = ()) -> pd.DataFrame:
    """Drop known identifier/shortcut/target-leak columns case-insensitively."""
    drop_lower = set(LEAKY_IDENTIFIERS) | {c.lower() for c in extra_drop}
    keep = [c for c in df.columns if c.strip().lower() not in drop_lower]
    return df[keep].copy()
