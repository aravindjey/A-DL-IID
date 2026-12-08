"""Genetic Algorithm (GA) feature selection for DL-IID and adaptive experiments.

Provides a fast, leakage-free GA feature selector using tournament selection,
single-point crossover, bit-flip mutation, elitism, and a parsimony-regularized
fitness objective matching Algorithm 1 of Khan et al. (2025):
    score = macro_f1 + parsimony_weight * (1 - selected_features / total_features)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score


@dataclass
class GAResult:
    best_mask: np.ndarray
    selected_indices: list[int]
    selected_names: list[str]
    best_fitness: float
    best_val_macro_f1: float
    convergence_history: list[float]


def run_ga_feature_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    pop_size: int = 20,
    n_generations: int = 15,
    crossover_prob: float = 0.8,
    mutation_prob: float = 0.05,
    parsimony_weight: float = 0.15,
    min_features: int = 2,
    seed: int = 42,
    evaluator_fn: Callable[[np.ndarray], float] | None = None,
) -> GAResult:
    """Execute leakage-free binary GA feature selection using train/val split only.

    Note: `X_train` and `X_val` must already be scaled strictly on training data.
    Never passes test data into GA fitness evaluation.
    """
    rng = np.random.default_rng(seed)
    n_features = X_train.shape[1]

    # Subsample train/val inside wrapper fitness for tractability on large datasets
    max_eval_tr = min(len(X_train), 20000)
    max_eval_va = min(len(X_val), 10000)
    tr_idx = rng.choice(len(X_train), size=max_eval_tr, replace=False) if len(X_train) > max_eval_tr else np.arange(len(X_train))
    va_idx = rng.choice(len(X_val), size=max_eval_va, replace=False) if len(X_val) > max_eval_va else np.arange(len(X_val))
    X_tr_sub, y_tr_sub = X_train[tr_idx], y_train[tr_idx]
    X_va_sub, y_va_sub = X_val[va_idx], y_val[va_idx]

    cache: dict[bytes, tuple[float, float]] = {}

    def evaluate_mask(mask: np.ndarray) -> tuple[float, float]:
        if mask.sum() < min_features:
            return 0.0, 0.0
        key = mask.tobytes()
        if key in cache:
            return cache[key]
        cols = np.where(mask == 1)[0]
        if evaluator_fn is not None:
            val_score = float(evaluator_fn(cols))
        else:
            clf = ExtraTreesClassifier(
                n_estimators=25,
                max_depth=14,
                random_state=seed,
                n_jobs=-1,
            )
            clf.fit(X_tr_sub[:, cols], y_tr_sub)
            preds = clf.predict(X_va_sub[:, cols])
            val_score = float(f1_score(y_va_sub, preds, average="macro", zero_division=0))
        fitness = val_score + parsimony_weight * (1.0 - len(cols) / float(n_features))
        cache[key] = (fitness, val_score)
        return fitness, val_score

    # Initialize diverse binary population ensuring >= min_features active
    pop = rng.integers(0, 2, size=(pop_size, n_features), dtype=np.int8)
    for i in range(pop_size):
        if pop[i].sum() < min_features:
            pick = rng.choice(n_features, size=min_features, replace=False)
            pop[i, pick] = 1
    pop[0] = np.ones(n_features, dtype=np.int8)  # Always include full-feature candidate

    best_mask = pop[0].copy()
    best_fitness = -1.0
    best_val_f1 = 0.0
    history: list[float] = []

    for _gen in range(n_generations):
        evals = [evaluate_mask(ind) for ind in pop]
        fitnesses = np.array([e[0] for e in evals], dtype=np.float64)
        val_f1s = np.array([e[1] for e in evals], dtype=np.float64)

        order = np.argsort(-fitnesses)
        pop = pop[order]
        fitnesses = fitnesses[order]
        val_f1s = val_f1s[order]

        if fitnesses[0] > best_fitness:
            best_fitness = float(fitnesses[0])
            best_val_f1 = float(val_f1s[0])
            best_mask = pop[0].copy()
        history.append(best_fitness)

        # Elitism: preserve top 2
        next_pop = [pop[0].copy(), pop[1].copy()]

        def tournament() -> np.ndarray:
            a, b = rng.integers(0, pop_size, size=2)
            return pop[a].copy() if fitnesses[a] >= fitnesses[b] else pop[b].copy()

        while len(next_pop) < pop_size:
            p1, p2 = tournament(), tournament()
            if rng.random() < crossover_prob and n_features > 1:
                pt = int(rng.integers(1, n_features))
                c1 = np.concatenate([p1[:pt], p2[pt:]])
                c2 = np.concatenate([p2[:pt], p1[pt:]])
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                mut_mask = rng.random(n_features) < mutation_prob
                child[mut_mask] = 1 - child[mut_mask]
                if child.sum() < min_features:
                    pick = rng.choice(n_features, size=min_features, replace=False)
                    child[pick] = 1
                if len(next_pop) < pop_size:
                    next_pop.append(child)

        pop = np.asarray(next_pop, dtype=np.int8)

    sel_idx = np.where(best_mask == 1)[0].tolist()
    sel_names = [feature_names[i] for i in sel_idx]
    return GAResult(
        best_mask=best_mask,
        selected_indices=sel_idx,
        selected_names=sel_names,
        best_fitness=best_fitness,
        best_val_macro_f1=best_val_f1,
        convergence_history=history,
    )
