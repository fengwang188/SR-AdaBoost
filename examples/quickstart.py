"""Minimal runnable example of SR-AdaBoost on the Breast Cancer dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sr_adaboost import OOF_FOLDS, OOF_REPEATS, SampleRoutedAdaBoost, preprocess_train_test


def make_oof_folds(X_raw, y, seed=44):
    folds = []
    for rep in range(1, OOF_REPEATS + 1):
        split_seed = seed * 10 + rep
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
    X_raw, y_s = load_breast_cancer(return_X_y=True, as_frame=True)
    y = y_s.to_numpy(dtype=int)

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_raw, y, test_size=0.3, stratify=y, random_state=44
    )
    X_tr_raw = X_tr_raw.reset_index(drop=True)
    X_te_raw = X_te_raw.reset_index(drop=True)

    X_tr, X_te, _, _ = preprocess_train_test(X_tr_raw, X_te_raw)
    model = SampleRoutedAdaBoost(random_state=44)
    model.fit(X_tr, y_tr, cv_folds=make_oof_folds(X_tr_raw, y_tr, seed=44))

    y_raw = model.predict_raw(X_te)
    y_fg = model.predict_fg(X_te)
    y_sr, info = model.predict_with_details(X_te)

    print(f"tau={info['threshold']:.4f}, routed={info['hard_count']}/{len(y_te)} ({100 * info['hard_count'] / len(y_te):.2f}%)")
    for name, yp in [("AdaBoost", y_raw), ("FG-fixed", y_fg), ("SR-AdaBoost", y_sr)]:
        print(f"{name:12s} ACC={accuracy_score(y_te, yp):.4f} F1={f1_score(y_te, yp):.4f}")


if __name__ == "__main__":
    main()
