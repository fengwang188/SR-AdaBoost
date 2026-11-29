# -*- coding: utf-8 -*-
"""Multi-class extension verification for SR-AdaBoost (OvR framework).

Evaluates 4 genuine multi-class datasets from SR_Code/raw_data/ using their
original multi-class labels:
  - Vehicle (4 classes, n=846, d=18)
  - Image Segmentation (7 classes, n=2310, d=19)
  - Optical Digits (10 classes, n=5620, d=64)
  - Dry Bean (7 classes, n=13611, d=16)

Compares OvR-AdaBoost, OvR-FG-fixed, and OvR-SR-AdaBoost across 5 seeds
(44, 45, 46, 48, 49) with 70/30 stratified splits and train-only preprocessing.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter

for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
SR_CODE = ROOT.parent / "SR_Code"
sys.path.insert(0, str(SR_CODE))

import preprocess as sr_prep
from fuzzy_granulation_features import preprocess_train_test
from sample_routed_adaboost import (
    make_raw_adaboost,
    make_fg_adaboost,
    normalized_absolute_margin,
)

SEEDS = [44, 45, 46, 48, 49]
MULTICLASS_DATASETS = [
    ("fgtable_vehicle", "Vehicle", -1),
    ("fgtable_image_segmentation", "Image Segmentation", 0),
    ("optical_digits", "Optical Digits", -1),
    ("fgtable_dry_bean", "Dry Bean", -1),
]


def load_multiclass_raw(key: str, zip_name: str, target_col_idx: int):
    raw_dir = SR_CODE / "raw_data"
    with sr_prep.RawArchiveSource(raw_dir) as src:
        payload, _ = src.read_dataset_archive(zip_name)
    names, rows, *_ = sr_prep.parse_raw_table(key, payload)
    df = pd.DataFrame(rows, columns=names)
    target_col = names[target_col_idx]
    y_raw = df[target_col].astype(str).str.strip().to_numpy()
    X_df = df.drop(columns=[target_col]).copy()
    for col in X_df.columns:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
    classes, y = np.unique(y_raw, return_inverse=True)
    return X_df, y.astype(int), classes.tolist()


def normalized_signed_margin(model, X) -> np.ndarray:
    scores = np.asarray(model.decision_function(X), dtype=float).reshape(-1)
    inner = model.classifier_ if hasattr(model, "classifier_") else model
    weights = np.asarray(inner.estimator_weights_, dtype=float).reshape(-1)
    if np.isinf(weights).any():
        return np.where(scores >= 0, 1.0, -1.0)
    denom = float(np.sum(np.abs(weights)))
    return np.clip(scores / denom, -1.0, 1.0)


def fit_ovr_models(X_train_raw, y_train, n_classes: int, seed: int, oof_folds: int = 5):
    """Fit OvR-AdaBoost, OvR-FG-fixed, and OvR-SR-AdaBoost (shared outer preprocessor)."""
    t0 = perf_counter()
    # Fit outer preprocessor on full training set
    from fuzzy_granulation_features import TrainColumnDropper, build_preprocessor
    dropper = TrainColumnDropper()
    X_tr_kept = dropper.fit_transform(X_train_raw)
    prep = build_preprocessor()
    X_tr = prep.fit_transform(X_tr_kept)
    if hasattr(X_tr, "toarray"):
        X_tr = X_tr.toarray()
    X_tr = np.asarray(X_tr, dtype=np.float32)
    prep_sec = perf_counter() - t0

    raw_models = []
    fg_models = []
    thresholds = []

    raw_fit_sec = prep_sec
    fg_fit_sec = prep_sec
    oof_fit_sec = 0.0

    skf = StratifiedKFold(n_splits=oof_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(X_train_raw, y_train))

    # Pre-preprocess each inner fold once (shared across classes to avoid redundant work)
    t_oof_prep = perf_counter()
    inner_data = []
    for tr_idx, va_idx in folds:
        X_ftr, X_fva, _, _ = preprocess_train_test(
            X_train_raw.iloc[tr_idx], X_train_raw.iloc[va_idx]
        )
        inner_data.append((tr_idx, va_idx, X_ftr, X_fva))
    oof_fit_sec += perf_counter() - t_oof_prep

    for c in range(n_classes):
        y_bin = (y_train == c).astype(int)

        # 1. OOF confidence for class c (5-fold x 1 repeat)
        t_c_oof = perf_counter()
        oof_conf = np.zeros(len(y_bin), dtype=float)
        for fold_id, (tr_idx, va_idx, X_ftr, X_fva) in enumerate(inner_data, start=1):
            m_fold = make_raw_adaboost(seed * 100 + c * 10 + fold_id)
            m_fold.fit(X_ftr, y_bin[tr_idx])
            oof_conf[va_idx] = normalized_absolute_margin(m_fold, X_fva)
        tau_c = float(np.quantile(oof_conf, 0.25))
        oof_fit_sec += perf_counter() - t_c_oof

        # 2. Full raw AdaBoost for class c
        t_c_raw = perf_counter()
        m_raw = make_raw_adaboost(seed * 100 + c)
        m_raw.fit(X_tr, y_bin)
        raw_fit_sec += perf_counter() - t_c_raw

        # 3. Full FG-AdaBoost for class c
        t_c_fg = perf_counter()
        m_fg = make_fg_adaboost(seed * 100 + c)
        m_fg.fit(X_tr, y_bin)
        fg_fit_sec += perf_counter() - t_c_fg

        raw_models.append(m_raw)
        fg_models.append(m_fg)
        thresholds.append(tau_c)

    sr_fit_sec = raw_fit_sec + (fg_fit_sec - prep_sec) + oof_fit_sec
    return {
        "dropper": dropper,
        "prep": prep,
        "raw_models": raw_models,
        "fg_models": fg_models,
        "thresholds": thresholds,
        "fit_seconds": {
            "OvR-AdaBoost": raw_fit_sec,
            "OvR-FG-fixed": fg_fit_sec,
            "OvR-SR-AdaBoost": sr_fit_sec,
        },
    }


def predict_ovr_models(bundle, X_test_raw):
    n_classes = len(bundle["raw_models"])
    n_test = len(X_test_raw)

    t_prep = perf_counter()
    X_te_kept = bundle["dropper"].transform(X_test_raw)
    X_te = bundle["prep"].transform(X_te_kept)
    if hasattr(X_te, "toarray"):
        X_te = X_te.toarray()
    X_te = np.asarray(X_te, dtype=np.float32)
    prep_sec = perf_counter() - t_prep

    # 1. OvR-AdaBoost
    t_raw = perf_counter()
    raw_scores = np.empty((n_test, n_classes), dtype=float)
    for c, m in enumerate(bundle["raw_models"]):
        raw_scores[:, c] = normalized_signed_margin(m, X_te)
    pred_raw = np.argmax(raw_scores, axis=1)
    raw_pred_sec = prep_sec + (perf_counter() - t_raw)

    # 2. OvR-FG-fixed
    t_fg = perf_counter()
    fg_scores = np.empty((n_test, n_classes), dtype=float)
    for c, m in enumerate(bundle["fg_models"]):
        fg_scores[:, c] = normalized_signed_margin(m, X_te)
    pred_fg = np.argmax(fg_scores, axis=1)
    fg_pred_sec = prep_sec + (perf_counter() - t_fg)

    # 3. OvR-SR-AdaBoost (cached raw_scores: only compute FG on hard samples per class!)
    t_sr = perf_counter()
    sr_scores = np.empty((n_test, n_classes), dtype=float)
    routed_total = 0
    for c in range(n_classes):
        s_raw = normalized_signed_margin(bundle["raw_models"][c], X_te)
        conf = np.abs(s_raw)
        hard_mask = conf <= bundle["thresholds"][c]
        routed_total += int(hard_mask.sum())
        s_out = s_raw.copy()
        if np.any(hard_mask):
            s_out[hard_mask] = normalized_signed_margin(
                bundle["fg_models"][c], X_te[hard_mask]
            )
        sr_scores[:, c] = s_out
    pred_sr = np.argmax(sr_scores, axis=1)
    sr_pred_sec = prep_sec + (perf_counter() - t_sr)

    routed_fraction = routed_total / float(n_test * n_classes)
    return {
        "preds": {
            "OvR-AdaBoost": pred_raw,
            "OvR-FG-fixed": pred_fg,
            "OvR-SR-AdaBoost": pred_sr,
        },
        "predict_seconds": {
            "OvR-AdaBoost": raw_pred_sec,
            "OvR-FG-fixed": fg_pred_sec,
            "OvR-SR-AdaBoost": sr_pred_sec,
        },
        "routed_fraction": routed_fraction,
    }


def main():
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for key, name, t_idx in MULTICLASS_DATASETS:
        X_df, y, classes = load_multiclass_raw(key, name, t_idx)
        n_classes = len(classes)
        print(f"[Multi-class] {name}: n={len(y)}, d={X_df.shape[1]}, C={n_classes}")
        for seed in SEEDS:
            tr_idx, te_idx = train_test_split(
                np.arange(len(y)),
                test_size=0.3,
                stratify=y,
                random_state=seed,
            )
            X_tr_raw = X_df.iloc[tr_idx].reset_index(drop=True)
            X_te_raw = X_df.iloc[te_idx].reset_index(drop=True)
            y_tr, y_te = y[tr_idx], y[te_idx]

            bundle = fit_ovr_models(X_tr_raw, y_tr, n_classes, seed, oof_folds=5)
            out = predict_ovr_models(bundle, X_te_raw)

            for model_name in ["OvR-AdaBoost", "OvR-FG-fixed", "OvR-SR-AdaBoost"]:
                yp = out["preds"][model_name]
                records.append({
                    "dataset": name,
                    "n_samples": len(y),
                    "n_features": X_df.shape[1],
                    "n_classes": n_classes,
                    "seed": seed,
                    "model": model_name,
                    "ACC": float(accuracy_score(y_te, yp)),
                    "Macro_F1": float(f1_score(y_te, yp, average="macro")),
                    "fit_seconds": float(bundle["fit_seconds"][model_name]),
                    "predict_seconds": float(out["predict_seconds"][model_name]),
                    "routed_fraction": float(out["routed_fraction"]) if model_name == "OvR-SR-AdaBoost" else (1.0 if model_name == "OvR-FG-fixed" else 0.0),
                })

    raw_df = pd.DataFrame(records)
    raw_df.to_csv(out_dir / "multiclass_raw.csv", index=False, encoding="utf-8-sig")

    summary = (
        raw_df.groupby(["dataset", "n_classes", "model"], as_index=False)
        .agg(
            ACC_mean=("ACC", "mean"),
            ACC_std=("ACC", "std"),
            Macro_F1_mean=("Macro_F1", "mean"),
            Macro_F1_std=("Macro_F1", "std"),
            fit_sec=("fit_seconds", "mean"),
            pred_sec=("predict_seconds", "mean"),
            routed_pct=("routed_fraction", lambda s: 100.0 * s.mean()),
        )
    )
    summary.to_csv(out_dir / "multiclass_summary.csv", index=False, encoding="utf-8-sig")

    macro_avg = (
        summary.groupby("model", as_index=False)
        .agg(
            ACC_macro=("ACC_mean", "mean"),
            Macro_F1_macro=("Macro_F1_mean", "mean"),
            fit_sec_mean=("fit_sec", "mean"),
            pred_sec_mean=("pred_sec", "mean"),
            routed_pct=("routed_pct", "mean"),
        )
    )
    macro_avg.to_csv(out_dir / "multiclass_overall.csv", index=False, encoding="utf-8-sig")

    print("\n=== MULTI-CLASS SUMMARY BY DATASET ===")
    print(summary.to_string(index=False))
    print("\n=== MULTI-CLASS MACRO AVERAGE (4 DATASETS) ===")
    print(macro_avg.to_string(index=False))


if __name__ == "__main__":
    main()
