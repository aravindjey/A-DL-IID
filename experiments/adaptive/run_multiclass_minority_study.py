"""Multi-seed 10-class UNSW-NB15 minority-attack adaptation study.

Isolates how default binary-calibrated drift thresholds vs. multiclass-calibrated
thresholds vs. supervised ADWIN affect rare attack classes (Analysis, Backdoor,
Shellcode, Worms) under the natural UNSW-NB15 official train -> test shift.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.adaptation.updater import AdaptationConfig
from src.data.loaders import load_unsw_nb15
from src.data.preprocessing import TabularIDSPreprocessor, strip_leaky_columns
from src.drift.drift_simulator import StreamWindow
from src.evaluation.metrics import compute_classification_metrics
from src.models.adaptive_model import AdaptiveDLIIDFramework
from src.models.original_dliid import DNNBiLSTM
from src.models.trainer import train_torch_classifier
from src.utils.logging import save_json
from src.utils.reproducibility import configure_quantization_engine, set_global_seed


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    configure_quantization_engine()

    tr_df, te_df = load_unsw_nb15(
        root / "data/raw/unsw_nb15/UNSW_NB15_training-set.csv",
        root / "data/raw/unsw_nb15/UNSW_NB15_testing-set.csv",
    )
    X_tr_df = strip_leaky_columns(tr_df, extra_drop=["label", "attack_cat"])
    X_te_df = strip_leaky_columns(te_df, extra_drop=["label", "attack_cat"])

    le = LabelEncoder()
    y_tr_all = le.fit_transform(tr_df["attack_cat"].astype(str))
    y_te_all = le.transform(te_df["attack_cat"].astype(str))
    cnames = le.classes_.tolist()
    n_cls = len(cnames)
    minority4 = ["Analysis", "Backdoor", "Shellcode", "Worms"]

    rows: list[dict] = []
    for seed in [42, 100, 202]:
        set_global_seed(seed)
        idx = np.arange(len(tr_df))
        i_tr, i_va = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_tr_all)

        prep = TabularIDSPreprocessor()
        X_tr = prep.fit_transform(X_tr_df.iloc[i_tr])
        X_va = prep.transform(X_tr_df.iloc[i_va])
        X_te = prep.transform(X_te_df)
        y_tr, y_va = y_tr_all[i_tr], y_tr_all[i_va]

        counts = np.bincount(y_tr, minlength=n_cls).astype(np.float64)
        cw = np.clip(len(i_tr) / (n_cls * np.maximum(counts, 1.0)), 0.5, 8.0)

        base_model = DNNBiLSTM(X_tr.shape[1], 64, 1, n_cls, original_double_softmax=False)
        base_model, _ = train_torch_classifier(
            base_model,
            X_tr,
            y_tr,
            X_va,
            y_va,
            epochs=15,
            batch_size=256,
            lr=0.001,
            class_weights=cw,
            early_stopping_patience=4,
            seed=seed,
        )

        # Reference slice capped at 4,000 stratified samples (consistent with binary experiments)
        rng = np.random.default_rng(seed)
        ref_idx = rng.choice(len(X_va), size=4000, replace=False)
        X_ref, y_ref = X_va[ref_idx], y_va[ref_idx]

        wins: list[StreamWindow] = []
        for w in range(12):
            if w < 4:
                p = rng.choice(len(X_va), size=2000, replace=False)
                wins.append(StreamWindow(w, X_va[p], y_va[p], None, "train_dist", False, "stationary"))
            else:
                p = rng.choice(len(X_te), size=2000, replace=False)
                wins.append(StreamWindow(w, X_te[p], y_te_all[p], None, "official_test_shift", w == 4, "natural_capture_shift"))

        acfg = AdaptationConfig(
            label_budget_per_trigger=500,
            replay_ratio=1.5,
            adapt_epochs=8,
            adapt_lr=5e-4,
            proximal_lambda=1e-3,
        )

        configs = [
            ("Static_10Class", "static", None),
            ("ADLIID_DefaultThresh_10Class", "hybrid_label_free", None),
            ("ADLIID_MulticlassCalib_10Class", "hybrid_label_free", (0.08, 0.012, 1.2)),
            ("Oracle_ADWIN_10Class", "supervised_adwin", None),
        ]

        for label, dmode, thresh_override in configs:
            fw = AdaptiveDLIIDFramework(
                fp32_model=base_model,
                drift_mode=dmode,
                adapt_cfg=acfg,
                replay_max_size=5000,
                use_replay=(dmode != "static"),
                seed=seed,
            )
            fw.initialize_reference(X_ref, y_ref)
            if thresh_override is not None and fw.lf_detector_ is not None:
                fw.lf_detector_.ks_threshold = thresh_override[0]
                fw.lf_detector_.mmd_threshold = thresh_override[1]
                fw.lf_detector_.entropy_z_threshold = thresh_override[2]

            yt_list, yp_list = [], []
            for win in wins:
                # Strict prequential evaluation BEFORE processing/adapting on win
                preds, _, _, _ = fw._infer_and_embed(win.X)
                if win.window_id >= 5:
                    yt_list.append(win.y)
                    yp_list.append(preds)
                fw.process_window(win.window_id, win.X, win.y, win.regime_label, win.is_drift_point)

            yt, yp = np.concatenate(yt_list), np.concatenate(yp_list)
            mc = compute_classification_metrics(yt, yp)
            pf1 = {cnames[k]: float(v) for k, v in mc["per_class_f1"].items()}
            prec = {cnames[k]: float(v) for k, v in mc["per_class_recall"].items()}
            rows.append({
                "seed": seed,
                "model": label,
                "post_acc": float(mc["accuracy"]),
                "post_macro_f1": float(mc["macro_f1"]),
                "post_weighted_f1": float(mc["weighted_f1"]),
                "minority4_f1": float(np.mean([pf1[c] for c in minority4])),
                "minority4_recall": float(np.mean([prec[c] for c in minority4])),
                "adapts": int(fw.total_adaptations_),
                "labels": int(fw.total_labels_queried_),
                "adapt_time_sec": float(fw.total_adapt_time_sec_),
                "per_class_f1": pf1,
                "per_class_recall": prec,
            })
        print(f"Completed seed {seed}", flush=True)

    df_mc = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows])
    summary = df_mc.groupby("model")[
        ["post_acc", "post_macro_f1", "post_weighted_f1", "minority4_f1", "minority4_recall", "adapts", "labels", "adapt_time_sec"]
    ].agg(["mean", "std"])
    print(summary.round(4).to_string())

    # Print per-class mean F1 for minority classes
    print("\nMean Per-Class F1 across 3 seeds:")
    for mname in ["Static_10Class", "ADLIID_DefaultThresh_10Class", "ADLIID_MulticlassCalib_10Class", "Oracle_ADWIN_10Class"]:
        sub = [r for r in rows if r["model"] == mname]
        f1_avg = {c: np.mean([r["per_class_f1"][c] for r in sub]) for c in cnames}
        print(f"  {mname}: " + ", ".join(f"{c}={f1_avg[c]*100:.2f}%" for c in minority4) + f" | Normal={f1_avg['Normal']*100:.2f}%, DoS={f1_avg['DoS']*100:.2f}%")

    df_mc.to_csv(root / "results/tables/multiclass_minority_results.csv", index=False)
    save_json(rows, root / "results/logs/multiclass_minority_results.json")


if __name__ == "__main__":
    main()
