"""Independent prospective validation on 5 UCI/OpenML datasets with seeds 0..9."""
from __future__ import annotations

import os
import sys
from pathlib import Path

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
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sr_adaboost import OOF_FOLDS, OOF_REPEATS, SampleRoutedAdaBoost, preprocess_train_test

SEEDS = list(range(10))


def load_datasets():
    items = []
    bc = load_breast_cancer(as_frame=True)
    items.append(("Breast Cancer", bc.data.reset_index(drop=True), (bc.target.to_numpy(int) == 0).astype(int)))

    for name, did, pos_label in [
        ("Pima Diabetes", 37, "tested_positive"),
        ("German Credit", 31, "bad"),
        ("Spambase", 44, "1"),
        ("Wilt", 40983, "2"),
    ]:
        ds = fetch_openml(data_id=did, as_frame=True, parser="auto")
        y = (ds.target.astype(str).str.strip() == pos_label).astype(int).to_numpy()
        items.append((name, ds.data.reset_index(drop=True), y))
    return items


def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n = len(y_true)
    return {
        "ACC": (tp + tn) / n,
        "PRE": tp / (tp + fp) if (tp + fp) else 0.0,
        "RE": tp / (tp + fn) if (tp + fn) else 0.0,
        "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
        "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        "ERR": (fp + fn) / n,
    }


def make_oof_folds(X_raw: pd.DataFrame, y: np.ndarray, seed: int):
    folds = []
    for rep in range(1, OOF_REPEATS + 1):
        split_seed = seed * 100 + rep
        skf = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=split_seed)
        for fid, (tr, va) in enumerate(skf.split(X_raw, y), start=1):
            X_ftr, X_fva, _, _ = preprocess_train_test(X_raw.iloc[tr], X_raw.iloc[va])
            folds.append({
                "repeat": rep,
                "fold": fid,
                "split_seed": split_seed,
                "valid_local_index": va,
                "X_train": X_ftr,
                "y_train": y[tr],
                "X_valid": X_fva,
                "y_valid": y[va],
            })
    return folds


def main():
    out_dir = REPO_ROOT / "results_prospective"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, reg_rows = [], []

    for name, X_df, y_all in load_datasets():
        for seed in SEEDS:
            tr, te = train_test_split(np.arange(len(y_all)), test_size=0.3, stratify=y_all, random_state=seed)
            X_tr_raw = X_df.iloc[tr].reset_index(drop=True)
            X_te_raw = X_df.iloc[te].reset_index(drop=True)
            y_tr, y_te = y_all[tr], y_all[te]

            X_tr, X_te, _, prep = preprocess_train_test(X_tr_raw, X_te_raw)
            try:
                disc_mask = np.asarray([str(c).startswith("cat__") for c in prep.get_feature_names_out()], dtype=bool)
            except Exception:
                disc_mask = np.zeros(X_tr.shape[1], dtype=bool)

            model = SampleRoutedAdaBoost(random_state=seed)
            model.fit(X_tr, y_tr, cv_folds=make_oof_folds(X_tr_raw, y_tr, seed), discrete_feature_mask=disc_mask)

            y_raw = model.predict_raw(X_te)
            y_fg = model.predict_fg(X_te)
            y_sr, details = model.predict_with_details(X_te)
            hard, easy = details["hard_mask"], details["easy_mask"]
            p = float(hard.mean())

            m_raw, m_fg, m_sr = compute_metrics(y_te, y_raw), compute_metrics(y_te, y_fg), compute_metrics(y_te, y_sr)
            rand_err = (1.0 - p) * m_raw["ERR"] + p * m_fg["ERR"]

            for mname, md in [("AdaBoost", m_raw), ("FG-fixed", m_fg), ("SR-AdaBoost", m_sr)]:
                rows.append({"dataset": name, "seed": seed, "model": mname, **md, "routed_pct": 100.0 * (p if mname == "SR-AdaBoost" else (1.0 if mname == "FG-fixed" else 0.0))})

            reg_rows.append({
                "dataset": name,
                "seed": seed,
                "routed_pct": 100.0 * p,
                "low_ada_err": 100.0 * float(np.mean(y_raw[hard] != y_te[hard])) if np.any(hard) else np.nan,
                "low_fg_err": 100.0 * float(np.mean(y_fg[hard] != y_te[hard])) if np.any(hard) else np.nan,
                "high_ada_err": 100.0 * float(np.mean(y_raw[easy] != y_te[easy])) if np.any(easy) else np.nan,
                "high_fg_err": 100.0 * float(np.mean(y_fg[easy] != y_te[easy])) if np.any(easy) else np.nan,
                "rand_err": 100.0 * rand_err,
                "sr_err": 100.0 * m_sr["ERR"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "prospective_raw.csv", index=False)
    ds_avg = df.groupby(["dataset", "model"], as_index=False).mean(numeric_only=True)
    for col in ["ACC", "PRE", "RE", "FPR", "F1", "ERR"]:
        ds_avg[col] *= 100.0
    ds_avg.to_csv(out_dir / "prospective_by_dataset.csv", index=False)
    print(ds_avg.round(3).to_string(index=False))
    print("\nMacro average:")
    print(ds_avg.groupby("model", as_index=False).mean(numeric_only=True).round(3).to_string(index=False))
    reg_df = pd.DataFrame(reg_rows).groupby("dataset", as_index=False).mean(numeric_only=True)
    print("\nRegion & random routing macro average (%):")
    print(reg_df.mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
