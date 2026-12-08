"""Controlled synthetic and natural non-stationary traffic stream generators (Phase 4).

Explicitly separates:
  - Naturally occurring distribution shifts (UNSW-NB15 official train->test,
    UNSW-NB15 unseen attack-family emergence, CICIDS2017 chronological multi-day shift)
  - Controlled synthetic covariate/prior/recurring/incremental drift transformations
    designed to preserve realistic feature-label semantics (no label-destroying random noise).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class StreamWindow:
    """Single chronological evaluation window in a streaming IDS experiment."""

    window_id: int
    X: np.ndarray
    y: np.ndarray
    attack_cats: np.ndarray | None
    regime_label: str
    is_drift_point: bool = False
    drift_type: str = "stationary"
    sample_ids: np.ndarray | None = None


def _apply_realistic_traffic_shift(
    X: np.ndarray,
    intensity: float,
    feature_indices: np.ndarray,
    direction: np.ndarray,
    noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply smooth, bounded network-condition shift (congestion/jitter/scale) to standardized features."""
    if intensity <= 0.0:
        return X.copy()
    Xs = X.copy()
    # Multiplicative + additive regime shift on targeted flow-rate/timing/size features
    Xs[:, feature_indices] = (
        Xs[:, feature_indices] * (1.0 + 0.35 * intensity * direction)
        + (0.9 * intensity * direction)
        + rng.normal(0.0, noise_scale * intensity, size=(len(X), len(feature_indices)))
    )
    return np.clip(Xs, -20.0, 20.0).astype(np.float32)


def build_controlled_stream(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    attack_cats: np.ndarray | None,
    scenario: str,
    n_windows: int = 20,
    window_size: int = 1500,
    seed: int = 42,
    pool_sample_ids: np.ndarray | None = None,
    disjoint_windows: bool = True,
) -> tuple[list[StreamWindow], dict[str, Any]]:
    """Generate a reproducible sequence of StreamWindows for controlled drift scenarios.

    When `disjoint_windows=True` and `len(X_pool) >= n_windows * window_size`, slices
    the pool strictly without replacement across all windows (0.0% inter-window overlap).
    """
    rng = np.random.default_rng(seed)
    n_features = X_pool.shape[1]
    shifted_cols = np.arange(0, n_features, 2)
    direction = rng.choice([-1.0, 1.0], size=len(shifted_cols))
    ids_pool = np.arange(len(X_pool), dtype=np.int64) if pool_sample_ids is None else np.asarray(pool_sample_ids, dtype=np.int64)

    t0 = n_windows // 3
    windows: list[StreamWindow] = []
    meta: dict[str, Any] = {
        "scenario": scenario,
        "n_windows": n_windows,
        "window_size": window_size,
        "drift_start_window": t0,
        "shifted_feature_indices": shifted_cols.tolist(),
        "seed": seed,
        "disjoint_windows": bool(disjoint_windows),
    }

    benign_idx = np.where(y_pool == 0)[0]
    attack_idx = np.where(y_pool == 1)[0]

    # Pre-shuffle pool once for strictly non-overlapping window slices
    use_disjoint = disjoint_windows and (scenario != "prior_shift") and (len(X_pool) >= n_windows * window_size)
    global_perm = rng.permutation(len(X_pool)) if use_disjoint else None

    for w in range(n_windows):
        if scenario == "prior_shift":
            atk_ratio = 0.25 if w < t0 else (0.80 if w < (2 * n_windows) // 3 else 0.30)
            n_atk = int(window_size * atk_ratio)
            n_ben = window_size - n_atk
            pick = np.concatenate([
                rng.choice(benign_idx, size=n_ben, replace=len(benign_idx) < n_ben),
                rng.choice(attack_idx, size=n_atk, replace=len(attack_idx) < n_atk),
            ])
            rng.shuffle(pick)
            Xw = X_pool[pick].copy()
            yw = y_pool[pick].copy()
            cw = attack_cats[pick].copy() if attack_cats is not None else None
            sw_ids = ids_pool[pick].copy()
            is_dp = w in (t0, (2 * n_windows) // 3)
            regime = f"prior_atk_{int(atk_ratio * 100)}pct"
            dtype = "prior_shift" if w >= t0 else "stationary"
        else:
            if global_perm is not None:
                pick = global_perm[w * window_size : (w + 1) * window_size]
            else:
                pick = rng.choice(len(X_pool), size=window_size, replace=len(X_pool) < window_size)
            Xw = X_pool[pick].copy()
            yw = y_pool[pick].copy()
            cw = attack_cats[pick].copy() if attack_cats is not None else None
            sw_ids = ids_pool[pick].copy()

            if scenario == "stationary":
                intensity = 0.0
                is_dp = False
                regime = "stationary"
                dtype = "stationary"
            elif scenario == "sudden_covariate":
                intensity = 0.0 if w < t0 else 1.5
                is_dp = w == t0
                regime = "pre_drift" if w < t0 else "post_sudden_shift"
                dtype = "sudden_covariate" if w >= t0 else "stationary"
            elif scenario == "gradual_covariate":
                # Strictly zero before t0; smooth raised-cosine S-ramp over 6 windows starting at t0
                if w < t0:
                    alpha = 0.0
                    intensity = 0.0
                else:
                    prog = min((w - t0 + 1) / 6.0, 1.0)
                    alpha = float(0.5 * (1.0 - np.cos(np.pi * prog)))
                    intensity = 1.6 * alpha
                is_dp = w == t0
                regime = "pre_drift" if w < t0 else f"gradual_{alpha:.2f}"
                dtype = "gradual_covariate" if w >= t0 else "stationary"
            elif scenario == "incremental_covariate":
                frac = max(0.0, (w - t0 + 1) / max(n_windows - t0, 1))
                intensity = 1.8 * frac if w >= t0 else 0.0
                is_dp = w == t0
                regime = "pre_drift" if w < t0 else f"inc_{frac:.2f}"
                dtype = "incremental_covariate" if w >= t0 else "stationary"
            elif scenario == "recurring_regime":
                block = (w // max(n_windows // 4, 1)) % 2
                intensity = 0.0 if block == 0 else 1.5
                is_dp = (w > 0) and (block != (((w - 1) // max(n_windows // 4, 1)) % 2))
                regime = "regime_A" if block == 0 else "regime_B"
                dtype = "recurring_covariate" if block == 1 else "stationary"
            else:
                raise ValueError(f"Unsupported controlled scenario: {scenario}")

            if intensity > 0.0:
                Xw = _apply_realistic_traffic_shift(
                    Xw, intensity=intensity, feature_indices=shifted_cols,
                    direction=direction, noise_scale=0.25, rng=rng,
                )

        windows.append(
            StreamWindow(
                window_id=w,
                X=Xw,
                y=yw,
                attack_cats=cw,
                regime_label=regime,
                is_drift_point=is_dp,
                drift_type=dtype,
                sample_ids=sw_ids,
            )
        )

    return windows, meta


def build_disjoint_unseen_attack_stream(
    X_normal_pool: np.ndarray,
    ids_normal_pool: np.ndarray,
    X_known_pool: np.ndarray,
    ids_known_pool: np.ndarray,
    X_unseen_pool: np.ndarray,
    ids_unseen_pool: np.ndarray,
    n_windows: int = 18,
    window_size: int = 1000,
    covariate_intensity: float = 0.0,
    seed: int = 42,
) -> tuple[list[StreamWindow], dict[str, Any]]:
    """Build strictly non-overlapping stream separating pure unseen attacks vs compound shift.

    Windows 0..t0-1: Normal + Known attacks ONLY (same capture, zero shift).
    Windows t0..2*t0-1: Normal + Unseen attacks ONLY (pure concept drift if covariate_intensity==0.0).
    Windows 2*t0..end: Normal + Mixed Known + Unseen attacks.
    Every single sample is drawn strictly without replacement across the entire stream.
    """
    rng = np.random.default_rng(seed)
    t0 = n_windows // 3
    t1 = (2 * n_windows) // 3

    perm_n = rng.permutation(len(X_normal_pool))
    perm_k = rng.permutation(len(X_known_pool))
    perm_u = rng.permutation(len(X_unseen_pool))
    ptr_n, ptr_k, ptr_u = 0, 0, 0

    shifted_cols = np.arange(0, X_normal_pool.shape[1], 3)
    direction = rng.choice([-1.0, 1.0], size=len(shifted_cols))

    def _take(X_arr: np.ndarray, id_arr: np.ndarray, perm: np.ndarray, ptr: int, count: int) -> tuple[np.ndarray, np.ndarray, int]:
        if ptr + count > len(perm):
            raise ValueError(f"Pool exhausted for disjoint stream: need {ptr + count}, have {len(perm)}")
        sel = perm[ptr : ptr + count]
        return X_arr[sel], id_arr[sel], ptr + count

    windows: list[StreamWindow] = []
    for w in range(n_windows):
        n_norm = window_size // 2
        n_atk = window_size - n_norm
        Xn, idn, ptr_n = _take(X_normal_pool, ids_normal_pool, perm_n, ptr_n, n_norm)

        if w < t0:
            Xa, ida, ptr_k = _take(X_known_pool, ids_known_pool, perm_k, ptr_k, n_atk)
            regime = "known_attacks_only"
            dtype = "stationary"
            is_dp = False
        elif w < t1:
            Xa, ida, ptr_u = _take(X_unseen_pool, ids_unseen_pool, perm_u, ptr_u, n_atk)
            regime = "unseen_attacks_wave"
            dtype = "pure_unseen_attacks" if covariate_intensity <= 0.0 else "unseen_plus_covariate"
            is_dp = w == t0
        else:
            nk = n_atk // 2
            nu = n_atk - nk
            Xak, idak, ptr_k = _take(X_known_pool, ids_known_pool, perm_k, ptr_k, nk)
            Xau, idau, ptr_u = _take(X_unseen_pool, ids_unseen_pool, perm_u, ptr_u, nu)
            Xa = np.concatenate([Xak, Xau], axis=0)
            ida = np.concatenate([idak, idau], axis=0)
            regime = "mixed_known_and_unseen"
            dtype = "pure_unseen_mixed" if covariate_intensity <= 0.0 else "unseen_plus_covariate_mixed"
            is_dp = w == t1

        Xw = np.concatenate([Xn, Xa], axis=0)
        yw = np.concatenate([np.zeros(len(Xn), dtype=np.int64), np.ones(len(Xa), dtype=np.int64)])
        idw = np.concatenate([idn, ida], axis=0)
        shuf = rng.permutation(len(yw))
        Xw, yw, idw = Xw[shuf].copy(), yw[shuf].copy(), idw[shuf].copy()

        if covariate_intensity > 0.0 and w >= t0:
            Xw = _apply_realistic_traffic_shift(
                Xw, intensity=covariate_intensity, feature_indices=shifted_cols,
                direction=direction, noise_scale=0.12, rng=rng,
            )

        windows.append(
            StreamWindow(
                window_id=w,
                X=Xw,
                y=yw,
                attack_cats=None,
                regime_label=regime,
                is_drift_point=is_dp,
                drift_type=dtype,
                sample_ids=idw,
            )
        )

    return windows, {
        "n_windows": n_windows,
        "window_size": window_size,
        "drift_points": [t0, t1],
        "covariate_intensity": float(covariate_intensity),
        "disjoint_windows": True,
    }


def build_unseen_attack_stream(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    attack_cats: np.ndarray,
    known_attacks: list[str],
    unseen_attacks: list[str],
    n_windows: int = 20,
    window_size: int = 1500,
    shift_benign_after_t0: bool = True,
    seed: int = 42,
) -> tuple[list[StreamWindow], dict[str, Any]]:
    """Build realistic concept-drift stream introducing previously unseen attack families.

    Windows 0..t0-1: Normal + known_attacks only (in-distribution).
    Windows t0..2*t0-1: Normal + unseen_attacks (real concept drift — unseen threat patterns).
    Windows 2*t0..end: Mixed Normal + known_attacks + unseen_attacks (tests retention + adaptation).
    """
    rng = np.random.default_rng(seed)
    t0 = n_windows // 3
    t1 = (2 * n_windows) // 3

    cats_str = np.asarray(attack_cats, dtype=str)
    idx_normal = np.where(cats_str == "Normal")[0]
    idx_known = np.where(np.isin(cats_str, known_attacks))[0]
    idx_unseen = np.where(np.isin(cats_str, unseen_attacks))[0]

    # Subtle realistic benign-traffic covariate shift when operational phase changes
    shifted_cols = np.arange(0, X_pool.shape[1], 3)
    direction = rng.choice([-1.0, 1.0], size=len(shifted_cols))

    windows: list[StreamWindow] = []
    for w in range(n_windows):
        n_norm = window_size // 2
        n_atk = window_size - n_norm
        p_norm = rng.choice(idx_normal, size=n_norm, replace=len(idx_normal) < n_norm)

        if w < t0:
            p_atk = rng.choice(idx_known, size=n_atk, replace=len(idx_known) < n_atk)
            regime = "known_attacks_only"
            dtype = "stationary"
            is_dp = False
        elif w < t1:
            p_atk = rng.choice(idx_unseen, size=n_atk, replace=len(idx_unseen) < n_atk)
            regime = "unseen_attacks_wave"
            dtype = "real_concept_drift_unseen_attacks"
            is_dp = w == t0
        else:
            p_k = rng.choice(idx_known, size=n_atk // 2, replace=len(idx_known) < n_atk // 2)
            p_u = rng.choice(idx_unseen, size=n_atk - n_atk // 2, replace=len(idx_unseen) < (n_atk - n_atk // 2))
            p_atk = np.concatenate([p_k, p_u])
            regime = "mixed_known_and_unseen"
            dtype = "recurring_plus_new_concept"
            is_dp = w == t1

        pick = np.concatenate([p_norm, p_atk])
        rng.shuffle(pick)
        Xw = X_pool[pick].copy()
        yw = y_pool[pick].copy()
        cw = cats_str[pick].copy()

        if shift_benign_after_t0 and w >= t0:
            Xw = _apply_realistic_traffic_shift(
                Xw, intensity=0.55, feature_indices=shifted_cols,
                direction=direction, noise_scale=0.12, rng=rng,
            )

        windows.append(
            StreamWindow(
                window_id=w,
                X=Xw,
                y=yw,
                attack_cats=cw,
                regime_label=regime,
                is_drift_point=is_dp,
                drift_type=dtype,
            )
        )

    meta = {
        "scenario": "unseen_attack_emergence",
        "known_attacks": known_attacks,
        "unseen_attacks": unseen_attacks,
        "drift_points": [t0, t1],
        "n_windows": n_windows,
        "window_size": window_size,
    }
    return windows, meta
