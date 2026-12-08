"""Programmatically verified 5-way strictly disjoint data splitting for leakage-free streaming IDS.

Guarantees zero sample overlap among:
  1. train        — model & preprocessor fitting ONLY
  2. val          — early stopping ONLY
  3. ref_cal      — unlabeled drift-monitor reference & threshold calibration ONLY
  4. replay_init  — initial labeled experience replay buffer seeding ONLY
  5. stream_pool  — non-overlapping evaluation stream windows ONLY
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass
class DisjointFiveWaySplit:
    """Index container with programmatic zero-overlap invariant checks."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    ref_cal_idx: np.ndarray
    replay_init_idx: np.ndarray
    stream_pool_idx: np.ndarray
    dataset_tag: str
    seed: int

    def verify(self) -> dict[str, Any]:
        sets = {
            "train": set(self.train_idx.tolist()),
            "val": set(self.val_idx.tolist()),
            "ref_cal": set(self.ref_cal_idx.tolist()),
            "replay_init": set(self.replay_init_idx.tolist()),
            "stream_pool": set(self.stream_pool_idx.tolist()),
        }
        names = list(sets.keys())
        overlaps: dict[str, int] = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ov = len(sets[names[i]] & sets[names[j]])
                overlaps[f"{names[i]}_x_{names[j]}"] = ov
                if ov != 0:
                    raise AssertionError(f"DATA LEAKAGE DETECTED: {names[i]} overlaps {names[j]} by {ov} samples!")
        return {
            "dataset_tag": self.dataset_tag,
            "seed": int(self.seed),
            "counts": {k: len(v) for k, v in sets.items()},
            "pairwise_overlaps": overlaps,
            "all_zero_overlap": all(v == 0 for v in overlaps.values()),
        }


def make_disjoint_five_way_split(
    y: np.ndarray,
    seed: int = 42,
    dataset_tag: str = "UNSW_NB15",
    train_frac: float = 0.60,
    val_frac: float = 0.10,
    ref_frac: float = 0.05,
    replay_frac: float = 0.05,
    stream_frac: float = 0.20,
    sample_ids: np.ndarray | None = None,
) -> DisjointFiveWaySplit:
    """Stratified 5-way disjoint partition returning global sample indices."""
    assert abs((train_frac + val_frac + ref_frac + replay_frac + stream_frac) - 1.0) < 1e-6
    n = len(y)
    ids = np.arange(n, dtype=np.int64) if sample_ids is None else np.asarray(sample_ids, dtype=np.int64)
    pos = np.arange(n, dtype=np.int64)

    # 1. Hold out stream_pool first
    rest, p_stream = train_test_split(pos, test_size=stream_frac, random_state=seed, stratify=y)
    # 2. Split rest into train vs (val + ref + replay)
    non_train_frac = (val_frac + ref_frac + replay_frac) / (1.0 - stream_frac)
    p_train, p_aux = train_test_split(rest, test_size=non_train_frac, random_state=seed + 1, stratify=y[rest])
    # 3. Split aux into val vs (ref + replay)
    ref_rep_frac = (ref_frac + replay_frac) / (val_frac + ref_frac + replay_frac)
    p_val, p_rr = train_test_split(p_aux, test_size=ref_rep_frac, random_state=seed + 2, stratify=y[p_aux])
    # 4. Split (ref + replay) into ref_cal vs replay_init
    rep_frac_rel = replay_frac / (ref_frac + replay_frac)
    p_ref, p_rep = train_test_split(p_rr, test_size=rep_frac_rel, random_state=seed + 3, stratify=y[p_rr])

    split = DisjointFiveWaySplit(
        train_idx=ids[p_train],
        val_idx=ids[p_val],
        ref_cal_idx=ids[p_ref],
        replay_init_idx=ids[p_rep],
        stream_pool_idx=ids[p_stream],
        dataset_tag=dataset_tag,
        seed=seed,
    )
    split.verify()
    return split


def verify_stream_disjointness(
    windows: list[Any],
    forbidden_id_sets: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Programmatically verify: (1) zero overlap between stream windows and any train/val/ref/replay split,
    and (2) zero sample duplication across distinct stream windows."""
    win_sets: list[set[int]] = []
    all_stream_ids: list[int] = []
    for w in windows:
        if getattr(w, "sample_ids", None) is None:
            raise ValueError(f"Window {w.window_id} missing sample_ids for leakage audit!")
        ids = [int(x) for x in w.sample_ids]
        win_sets.append(set(ids))
        all_stream_ids.extend(ids)

    n_total = len(all_stream_ids)
    n_unique = len(set(all_stream_ids))
    inter_window_dups = n_total - n_unique

    split_overlaps: dict[str, int] = {}
    stream_union = set(all_stream_ids)
    for name, arr in forbidden_id_sets.items():
        ov = len(stream_union & set(int(x) for x in arr))
        split_overlaps[name] = ov
        if ov != 0:
            raise AssertionError(f"STREAM LEAKAGE: stream overlaps `{name}` by {ov} samples!")

    if inter_window_dups != 0:
        raise AssertionError(f"INTER-WINDOW DUPLICATION: {inter_window_dups} duplicate samples across windows!")

    return {
        "n_windows": len(windows),
        "total_stream_samples": n_total,
        "unique_stream_samples": n_unique,
        "inter_window_duplicates": inter_window_dups,
        "forbidden_split_overlaps": split_overlaps,
        "verified_leak_free": True,
    }
