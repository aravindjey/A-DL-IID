"""Dataset loaders for RF Fingerprinting, UNSW-NB15, and CICIDS2017."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd


def load_rf_fingerprinting(csv_path: str | Path, replicate_header_bug: bool = False) -> pd.DataFrame:
    """Load the 450-device 7-feature RF fingerprinting dataset.

    If `replicate_header_bug=True`, loads with default `header=0` (44,999 rows),
    matching `DL_IID_with_XAI.ipynb` Cell 5 for exact reproduction.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"RF dataset not found at {path}")
    if replicate_header_bug:
        return pd.read_csv(path)
    df = pd.read_csv(path, header=None)
    df.columns = [f"rf_f{i}" for i in range(df.shape[1])]
    return df


def load_unsw_nb15(
    train_path: str | Path,
    test_path: str | Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the official UNSW-NB15 training (175,341) and testing (82,332) CSV files."""
    tr_p, te_p = Path(train_path), Path(test_path)
    if not tr_p.exists() or not te_p.exists():
        raise FileNotFoundError(f"UNSW-NB15 files missing: {tr_p}, {te_p}")
    return pd.read_csv(tr_p), pd.read_csv(te_p)


def load_cicids2017_day(parquet_path: str | Path) -> pd.DataFrame:
    """Load a single day parquet file from CICIDS2017 and normalize column whitespace."""
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"CICIDS2017 file not found at {path}")
    df = pd.read_parquet(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_cicids2017_multiday(
    day_paths: list[str | Path],
    max_rows_per_day: int | None = None,
    seed: int = 42,
) -> list[tuple[str, pd.DataFrame]]:
    """Load multiple CICIDS2017 days in chronological order for temporal drift studies.

    Preserves chronological order within each day when subsampling via stride or
    stratified-time index sorting.
    """
    days: list[tuple[str, pd.DataFrame]] = []
    for p in day_paths:
        path = Path(p)
        df = load_cicids2017_day(path)
        if max_rows_per_day is not None and len(df) > max_rows_per_day:
            # Preserve chronological ordering while capping memory/runtime
            step = max(len(df) // max_rows_per_day, 1)
            df = df.iloc[::step].iloc[:max_rows_per_day].reset_index(drop=True)
        days.append((path.stem, df))
    return days
