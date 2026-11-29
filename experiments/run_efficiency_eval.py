# -*- coding: utf-8 -*-
"""Computational efficiency & acceleration verification for SR-AdaBoost.

Loads 4 representative binary datasets directly from SR_Code/raw_data/ using
preprocess.py's exact loaders and label mappings:
  - Vehicle (n=846, d=18)
  - Dry Bean (n=13,611, d=16)
  - Cardiovascular Disease (n=70,000, d=11)
  - Gisette (n=7,000, d=5,000)

Compares 5 variants across 3 fixed seeds (44, 45, 46) under single-threaded
execution (OMP_NUM_THREADS=1) with 70/30 stratified splits and train-only
preprocessing:
  1. AdaBoost (original baseline)
  2. FG-fixed (all samples augmented)
  3. SR-Orig (original 5x3 OOF, full-set kNN, uncached predict)
  4. SR-Cached (original 5x3 OOF, full-set kNN, cached raw decision_function)
  5. SR-Fast (5x1 OOF, stratified candidate subsampling n_sub<=4000 for ref
     selection when n_train>4000, cached raw decision_function)
"""
from __future__ import annotations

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
    FIXED_ADABOOST_PARAMS,
    FIXED_FG_PARAMS,
)
from self_relation_only import SelfRelationExcludedTransformer
from fg_adaboost_core import create_adaboost_classifier

SEEDS = [44, 45, 46]
EFF_DATASET_KEYS = [
    "fgtable_vehicle",
    "optical_digits",
    "fgtable_dry_bean",
    "cardiovascular_disease",
]
MAX_REF_CANDIDATES = 4000


def prep_partition(X_tr_raw, X_te_raw, key: str):
    if key == "gisette":
        X_tr = np.asarray(X_tr_raw, dtype=np.float32)
        X_te = np.asarray(X_te_raw, dtype=np.float32)
        col_min = X_tr.min(axis=0)
        col_max = X_tr.max(axis=0)
        span = col_max - col_min
        keep = span > 0.0
        X_tr_s = (X_tr[:, keep] - col_min[keep]) / span[keep]
        X_te_s = (X_te[:, keep] - col_min[keep]) / span[keep]
        disc_mask = np.zeros(X_tr_s.shape[1], dtype=bool)
        return X_tr_s.astype(np.float32), X_te_s.astype(np.float32), disc_mask

    X_tr, X_te, _, prep = preprocess_train_test(X_tr_raw, X_te_raw)
    try:
        names = prep.get_feature_names_out()
        disc_mask = np.asarray([str(c).startswith("cat__") for c in names], dtype=bool)
    except Exception:
        disc_mask = np.zeros(X_tr.shape[1], dtype=bool)
    return X_tr, X_te, disc_mask


class SubsampledSelfRelationFG:
    """FG-AdaBoost with stratified candidate subsampling for O(n_sub^2 k_s) ref selection."""

    def __init__(self, seed: int, discrete_feature_mask=None, max_candidates: int = MAX_REF_CANDIDATES):
        self.seed = int(seed)
        self.discrete_feature_mask = discrete_feature_mask
        self.max_candidates = int(max_candidates)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int).ravel()
        n = len(y)
        g = FIXED_FG_PARAMS
        p = FIXED_ADABOOST_PARAMS

        self.transformer_ = SelfRelationExcludedTransformer(
            n_pos_refs=g["n_pos_refs"],
            n_neg_refs=g["n_neg_refs"],
            theta=g["theta"],
            ref_strategy="boundary",
            feature_select_k=g["feature_select_k"],
            discrete_feature_mask=self.discrete_feature_mask,
            concat_original=g["concat_original"],
            random_state=self.seed,
        )

        if n <= self.max_candidates:
            X_fg = self.transformer_.fit_transform(X, y)
        else:
            rng = np.random.RandomState(self.seed)
            pos_idx = np.flatnonzero(y == 1)
            neg_idx = np.flatnonzero(y == 0)
            n_pos = max(2, int(round(self.max_candidates * len(pos_idx) / n)))
            n_neg = max(2, self.max_candidates - n_pos)
            n_pos = min(n_pos, len(pos_idx))
            n_neg = min(n_neg, len(neg_idx))
            sub_idx = np.sort(np.concatenate([
                rng.choice(pos_idx, size=n_pos, replace=False),
                rng.choice(neg_idx, size=n_neg, replace=False),
            ]))
            self.transformer_.fit(X[sub_idx], y[sub_idx])
            pos_full = sub_idx[self.transformer_.pos_reference_indices_]
            neg_full = sub_idx[self.transformer_.neg_reference_indices_]
            X_fg = np.asarray(self.transformer_.transform(X), dtype=np.float64).copy()
            X_sel = X[:, self.transformer_.selected_feature_indices_]
            for row_id in sorted(set(pos_full.tolist() + neg_full.tolist())):
                phi_pos = self.transformer_._membership(X_sel[row_id:row_id + 1], self.transformer_.pos_reference_samples_)
                phi_neg = self.transformer_._membership(X_sel[row_id:row_id + 1], self.transformer_.neg_reference_samples_)
                pm = np.flatnonzero(pos_full == row_id)
                nm = np.flatnonzero(neg_full == row_id)
                if len(pm):
                    phi_pos = np.delete(phi_pos, int(pm[0]), axis=1)
                else:
                    phi_neg = np.delete(phi_neg, int(nm[0]), axis=1)
                rel = self.transformer_._contrast_features(phi_pos, phi_neg)[0]
                X_fg[row_id, -12:] = rel

        self.classifier_ = create_adaboost_classifier(
            max_depth=p["max_depth"],
            min_samples_leaf=p["min_samples_leaf"],
            min_samples_split=p["min_samples_split"],
            criterion=p["criterion"],
            n_estimators=p["n_estimators"],
            learning_rate=p["learning_rate"],
            random_state=self.seed,
        )
        self.classifier_.fit(X_fg, y)
        return self

    def predict(self, X):
        X_fg = self.transformer_.transform(np.asarray(X, dtype=np.float64))
        return self.classifier_.predict(X_fg).astype(int)


def predict_sr_uncached(raw_model, fg_model, threshold: float, X_test):
    t0 = perf_counter()
    conf = normalized_absolute_margin(raw_model, X_test)
    easy_mask = conf > threshold
    hard_mask = ~easy_mask
    pred = np.empty(len(X_test), dtype=int)
    if np.any(easy_mask):
        pred[easy_mask] = raw_model.predict(X_test[easy_mask]).astype(int)
    if np.any(hard_mask):
        pred[hard_mask] = fg_model.predict(X_test[hard_mask]).astype(int)
    return pred, perf_counter() - t0


def predict_sr_cached(raw_model, fg_model, threshold: float, X_test):
    """Reuse raw_model.decision_function(X_test) for both margin and easy-sample prediction."""
    t0 = perf_counter()
    scores = np.asarray(raw_model.decision_function(X_test), dtype=float).reshape(-1)
    weights = np.asarray(raw_model.estimator_weights_, dtype=float).reshape(-1)
    if np.isinf(weights).any():
        conf = np.ones(len(scores), dtype=float)
    else:
        conf = np.clip(np.abs(scores) / float(np.sum(np.abs(weights))), 0.0, 1.0)
    hard_mask = conf <= threshold
    pred = np.where(scores > 0.0, 1, 0).astype(int)
    if np.any(hard_mask):
        pred[hard_mask] = fg_model.predict(X_test[hard_mask]).astype(int)
    return pred, perf_counter() - t0


def main():
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_map = {s[0]: s for s in sr_prep.DATASETS}
    records = []

    with sr_prep.RawArchiveSource(SR_CODE / "raw_data") as src:
        for key in EFF_DATASET_KEYS:
            spec = spec_map[key]
            label = spec[1]
            ds_obj = sr_prep.load_dataset(src, spec)
            X_raw = ds_obj["X_raw"]
            y_all = np.asarray(ds_obj["y"], dtype=int).ravel()
            print(f"[Efficiency] {label}: n={len(y_all)}, d={X_raw.shape[1]}", flush=True)

            for seed in SEEDS:
                tr_idx, te_idx = train_test_split(
                    np.arange(len(y_all)),
                    test_size=0.3,
                    stratify=y_all,
                    random_state=seed,
                )
                if isinstance(X_raw, pd.DataFrame):
                    X_tr_raw = X_raw.iloc[tr_idx].reset_index(drop=True)
                    X_te_raw = X_raw.iloc[te_idx].reset_index(drop=True)
                else:
                    X_tr_raw = X_raw[tr_idx]
                    X_te_raw = X_raw[te_idx]
                y_tr, y_te = y_all[tr_idx], y_all[te_idx]

                X_tr, X_te, disc_mask = prep_partition(X_tr_raw, X_te_raw, key)

                # 1. Inner OOF (5-fold x 3 repeats; track repeat 1 vs all 3)
                oof_sum_3 = np.zeros(len(y_tr), dtype=float)
                oof_sum_1 = np.zeros(len(y_tr), dtype=float)
                oof_sec_r1 = 0.0
                oof_sec_all = 0.0

                for rep in range(1, 4):
                    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed * 10 + rep)
                    for fid, (f_tr, f_va) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr), start=1):
                        t0 = perf_counter()
                        if isinstance(X_tr_raw, pd.DataFrame):
                            X_ftr, X_fva, _ = prep_partition(X_tr_raw.iloc[f_tr], X_tr_raw.iloc[f_va], key)
                        else:
                            X_ftr, X_fva, _ = prep_partition(X_tr_raw[f_tr], X_tr_raw[f_va], key)
                        fm = make_raw_adaboost(seed * 100 + rep * 10 + fid)
                        fm.fit(X_ftr, y_tr[f_tr])
                        c_val = normalized_absolute_margin(fm, X_fva)
                        dt = perf_counter() - t0
                        oof_sec_all += dt
                        oof_sum_3[f_va] += c_val
                        if rep == 1:
                            oof_sec_r1 += dt
                            oof_sum_1[f_va] += c_val

                tau_3 = float(np.quantile(oof_sum_3 / 3.0, 0.25))
                tau_1 = float(np.quantile(oof_sum_1, 0.25))

                # 2. Raw AdaBoost
                t0 = perf_counter()
                raw_m = make_raw_adaboost(seed)
                raw_m.fit(X_tr, y_tr)
                raw_fit_sec = perf_counter() - t0
                t0 = perf_counter()
                pred_raw = raw_m.predict(X_te).astype(int)
                raw_pred_sec = perf_counter() - t0

                # 3. Full FG-AdaBoost
                t0 = perf_counter()
                fg_m = make_fg_adaboost(seed, discrete_feature_mask=disc_mask)
                fg_m.fit(X_tr, y_tr)
                fg_fit_sec = perf_counter() - t0
                t0 = perf_counter()
                pred_fg = fg_m.predict(X_te).astype(int)
                fg_pred_sec = perf_counter() - t0

                # 4. Fast FG-AdaBoost (stratified candidate subsampling n_sub<=4000)
                t0 = perf_counter()
                fg_fast = SubsampledSelfRelationFG(seed, discrete_feature_mask=disc_mask, max_candidates=MAX_REF_CANDIDATES)
                fg_fast.fit(X_tr, y_tr)
                fg_fast_fit_sec = perf_counter() - t0

                # 5. SR variants
                pred_sr_orig, sr_orig_pred_sec = predict_sr_uncached(raw_m, fg_m, tau_3, X_te)
                pred_sr_cached, sr_cached_pred_sec = predict_sr_cached(raw_m, fg_m, tau_3, X_te)
                assert np.array_equal(pred_sr_orig, pred_sr_cached), "Cached predict mismatch!"
                pred_sr_fast, sr_fast_pred_sec = predict_sr_cached(raw_m, fg_fast, tau_1, X_te)

                variants = [
                    ("AdaBoost", pred_raw, raw_fit_sec, raw_pred_sec),
                    ("FG-fixed", pred_fg, fg_fit_sec, fg_pred_sec),
                    ("SR-Orig (5x3, uncached)", pred_sr_orig, oof_sec_all + raw_fit_sec + fg_fit_sec, sr_orig_pred_sec),
                    ("SR-Cached (5x3, cached)", pred_sr_cached, oof_sec_all + raw_fit_sec + fg_fit_sec, sr_cached_pred_sec),
                    ("SR-Fast (5x1+sub+cached)", pred_sr_fast, oof_sec_r1 + raw_fit_sec + fg_fast_fit_sec, sr_fast_pred_sec),
                ]
                for vname, yp, fsec, psec in variants:
                    records.append({
                        "dataset": label,
                        "seed": seed,
                        "model": vname,
                        "ACC": float(accuracy_score(y_te, yp)),
                        "F1": float(f1_score(y_te, yp)),
                        "fit_seconds": float(fsec),
                        "predict_seconds": float(psec),
                    })
                print(f"  seed={seed} done (SR-Orig fit={oof_sec_all+raw_fit_sec+fg_fit_sec:.2f}s vs SR-Fast fit={oof_sec_r1+raw_fit_sec+fg_fast_fit_sec:.2f}s; pred {sr_orig_pred_sec:.4f}s -> {sr_cached_pred_sec:.4f}s)", flush=True)

    raw_df = pd.DataFrame(records)
    raw_df.to_csv(out_dir / "efficiency_raw.csv", index=False, encoding="utf-8-sig")

    summary = (
        raw_df.groupby(["dataset", "model"], as_index=False)
        .agg(
            ACC_mean=("ACC", "mean"),
            F1_mean=("F1", "mean"),
            fit_sec=("fit_seconds", "mean"),
            pred_sec=("predict_seconds", "mean"),
        )
    )
    summary.to_csv(out_dir / "efficiency_summary.csv", index=False, encoding="utf-8-sig")

    macro_avg = (
        summary.groupby("model", as_index=False)
        .agg(
            ACC_macro=("ACC_mean", "mean"),
            F1_macro=("F1_mean", "mean"),
            fit_sec_mean=("fit_sec", "mean"),
            pred_sec_mean=("pred_sec", "mean"),
        )
    )
    macro_avg.to_csv(out_dir / "efficiency_overall.csv", index=False, encoding="utf-8-sig")

    print("\n=== EFFICIENCY SUMMARY BY DATASET ===")
    print(summary.to_string(index=False))
    print("\n=== EFFICIENCY MACRO AVERAGE (4 DATASETS) ===")
    print(macro_avg.to_string(index=False))


if __name__ == "__main__":
    main()
