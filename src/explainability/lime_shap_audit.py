"""LIME and SHAP attribution analysis across pre-drift, drifted, and post-adaptation states."""

from __future__ import annotations

import time
from typing import Any, Callable

import lime.lime_tabular
import numpy as np
import shap
from scipy.stats import spearmanr


def compute_lime_global_importance(
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: list[str],
    num_samples: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Aggregate mean absolute LIME weights across a panel of samples and return runtime."""
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_background,
        feature_names=feature_names,
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )
    n_features = len(feature_names)
    weights = np.zeros((len(X_explain), n_features), dtype=np.float64)
    t0 = time.perf_counter()
    for i in range(len(X_explain)):
        exp = explainer.explain_instance(
            data_row=X_explain[i],
            predict_fn=predict_proba_fn,
            num_features=n_features,
            num_samples=num_samples,
        )
        local_map = exp.as_map().get(1, [])
        for feat_idx, w in local_map:
            if 0 <= feat_idx < n_features:
                weights[i, feat_idx] = w
    elapsed = time.perf_counter() - t0
    return np.mean(np.abs(weights), axis=0), float(elapsed)


def compute_shap_global_importance(
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    X_background: np.ndarray,
    X_explain: np.ndarray,
    nsamples: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Compute KernelSHAP mean absolute attributions for positive class across X_explain."""
    rng = np.random.default_rng(seed)
    bg_n = min(len(X_background), 40)
    bg = X_background[rng.choice(len(X_background), size=bg_n, replace=False)]

    def prob_pos(x: np.ndarray) -> np.ndarray:
        return predict_proba_fn(x)[:, 1]

    t0 = time.perf_counter()
    explainer = shap.KernelExplainer(prob_pos, bg)
    shap_vals = explainer.shap_values(X_explain, nsamples=nsamples, silent=True)
    elapsed = time.perf_counter() - t0
    arr = np.asarray(shap_vals, dtype=np.float64)
    return np.mean(np.abs(arr), axis=0), float(elapsed)


def compare_attribution_vectors(
    imp_before: np.ndarray,
    imp_after: np.ndarray,
    feature_names: list[str],
    top_k: int = 10,
) -> dict[str, Any]:
    """Quantify attribution shift via Spearman rank correlation, cosine similarity, and Top-k Jaccard."""
    rho, pval = spearmanr(imp_before, imp_after)
    norm_a = np.linalg.norm(imp_before) + 1e-12
    norm_b = np.linalg.norm(imp_after) + 1e-12
    cosine = float(np.dot(imp_before, imp_after) / (norm_a * norm_b))

    k = min(top_k, len(feature_names))
    top_a = set(np.argsort(-imp_before)[:k].tolist())
    top_b = set(np.argsort(-imp_after)[:k].tolist())
    jaccard = float(len(top_a & top_b) / max(len(top_a | top_b), 1))

    return {
        "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
        "spearman_p": float(pval) if np.isfinite(pval) else 1.0,
        "cosine_similarity": cosine,
        "topk_jaccard": jaccard,
        "top_features_before": [feature_names[i] for i in np.argsort(-imp_before)[:k]],
        "top_features_after": [feature_names[i] for i in np.argsort(-imp_after)[:k]],
    }
