"""Class-balanced reservoir experience replay buffer for continual IoT IDS."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClassBalancedReplayBuffer:
    """Fixed-capacity replay memory maintaining balanced representation across classes.

    Guarantees rare/minority classes are preserved proportionally during adaptation
    to mitigate catastrophic forgetting under tight IoT edge memory limits.
    """

    max_size: int = 4000
    seed: int = 42
    _buckets: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, init=False, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def add(self, X: np.ndarray, y: np.ndarray) -> None:
        """Insert samples into per-class buckets and rebalance capacities."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        for cls in np.unique(y):
            c = int(cls)
            mask = y == c
            Xc, yc = X[mask], y[mask]
            if c in self._buckets:
                prev_X, prev_y = self._buckets[c]
                Xc = np.concatenate([prev_X, Xc], axis=0)
                yc = np.concatenate([prev_y, yc], axis=0)
            self._buckets[c] = (Xc, yc)

        self._enforce_capacity()

    def _enforce_capacity(self) -> None:
        if not self._buckets:
            return
        n_classes = len(self._buckets)
        per_class_cap = max(self.max_size // n_classes, 1)
        for c, (Xc, yc) in list(self._buckets.items()):
            if len(yc) > per_class_cap:
                # Retain a recency-biased + uniform historical mix (50% most recent, 50% random historical)
                n_recent = per_class_cap // 2
                n_hist = per_class_cap - n_recent
                hist_pool = np.arange(0, len(yc) - n_recent)
                hist_idx = self._rng.choice(hist_pool, size=min(n_hist, len(hist_pool)), replace=False)
                rec_idx = np.arange(len(yc) - n_recent, len(yc))
                keep = np.concatenate([hist_idx, rec_idx])
                self._buckets[c] = (Xc[keep], yc[keep])

    def sample(self, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw a class-balanced replay batch from stored experience."""
        if not self._buckets:
            raise RuntimeError("Replay buffer is empty.")
        n_classes = len(self._buckets)
        per_cls = max(n_samples // n_classes, 1)
        xs, ys = [], []
        for _c, (Xc, yc) in self._buckets.items():
            k = min(per_cls, len(yc))
            idx = self._rng.choice(len(yc), size=k, replace=False)
            xs.append(Xc[idx])
            ys.append(yc[idx])
        X_out = np.concatenate(xs, axis=0)
        y_out = np.concatenate(ys, axis=0)
        perm = self._rng.permutation(len(y_out))
        return X_out[perm], y_out[perm]

    def total_samples(self) -> int:
        return sum(len(yc) for _, yc in self._buckets.values())

    def memory_kb(self) -> float:
        total_bytes = sum(Xc.nbytes + yc.nbytes for Xc, yc in self._buckets.values())
        return float(total_bytes / 1024.0)
