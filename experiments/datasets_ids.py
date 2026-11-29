# -*- coding: utf-8 -*-
"""Clean loaders for the 3 Network Intrusion Detection benchmarks.

Datasets (loaded locally from raw_data/ for zero-network portability on AutoDL):
  1. nsl_kdd     : Official KDDTrain+ (125,973) / KDDTest+ (22,544), 41 raw mixed features
  2. unsw_nb15   : Official training-set (175,341) / testing-set (82,332), 42 raw mixed features
  3. cic_ids2017 : CICIDS2017_sample.csv (56,661 multi-attack flows, 77 features), 70/30 split
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = Path(__file__).resolve().parent.parent / "raw_data" / "ids"


@dataclass
class IDSSplit:
    key: str
    display_name: str
    class_names: List[str]
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    seed: int


IDS_META = {
    "nsl_kdd": {"display_name": "NSL-KDD", "class_names": ["Normal", "Attack"]},
    "unsw_nb15": {"display_name": "UNSW-NB15", "class_names": ["Normal", "Attack"]},
    "cic_ids2017": {"display_name": "CIC-IDS-2017", "class_names": ["Normal", "Attack"]},
}


def _signed_log1p_df(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless monotonic signed log1p for heavy-tailed network byte/duration counters."""
    out = df.copy()
    for c in out.select_dtypes(include=[np.number]).columns:
        arr = out[c].to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        out[c] = np.sign(arr) * np.log1p(np.abs(arr))
    return out


def _stratified_subsample(
    X: pd.DataFrame, y: np.ndarray, max_n: int, seed: int
) -> Tuple[pd.DataFrame, np.ndarray]:
    if len(y) <= max_n:
        return X.reset_index(drop=True), y.copy()
    idx, _ = train_test_split(
        np.arange(len(y)), train_size=max_n, stratify=y, random_state=seed
    )
    return X.iloc[idx].reset_index(drop=True), y[idx].copy()


def load_ids_split(
    key: str, seed: int, raw_dir: Optional[Path] = None, smoke: bool = False
) -> IDSSplit:
    rdir = Path(raw_dir) if raw_dir is not None else RAW_DIR

    if key == "nsl_kdd":
        tr = pd.read_csv(rdir / "KDDTrain+.txt", header=None)
        te = pd.read_csv(rdir / "KDDTest+.txt", header=None)
        X_tr = _signed_log1p_df(tr.iloc[:, :41].copy())
        X_te = _signed_log1p_df(te.iloc[:, :41].copy())
        cols = [f"f_{i}" for i in range(41)]
        X_tr.columns = cols
        X_te.columns = cols
        y_tr = (tr[41] != "normal").astype(int).to_numpy()
        y_te = (te[41] != "normal").astype(int).to_numpy()
        if smoke:
            X_tr, y_tr = _stratified_subsample(X_tr, y_tr, 1000, seed)
            X_te, y_te = _stratified_subsample(X_te, y_te, 400, seed)
        return IDSSplit(key, "NSL-KDD", ["Normal", "Attack"], X_tr, X_te, y_tr, y_te, seed)

    if key == "unsw_nb15":
        tr = pd.read_csv(rdir / "UNSW_NB15_training-set.csv")
        te = pd.read_csv(rdir / "UNSW_NB15_testing-set.csv")
        drop_cols = [c for c in ("id", "attack_cat", "label") if c in tr.columns]
        X_tr = _signed_log1p_df(tr.drop(columns=drop_cols))
        X_te = _signed_log1p_df(te.drop(columns=drop_cols))
        y_tr = tr["label"].astype(int).to_numpy()
        y_te = te["label"].astype(int).to_numpy()
        if smoke:
            X_tr, y_tr = _stratified_subsample(X_tr, y_tr, 1000, seed)
            X_te, y_te = _stratified_subsample(X_te, y_te, 400, seed)
        return IDSSplit(key, "UNSW-NB15", ["Normal", "Attack"], X_tr, X_te, y_tr, y_te, seed)

    if key == "cic_ids2017":
        df = pd.read_csv(rdir / "CICIDS2017_sample.csv")
        lbl_col = df.columns[-1]
        X_all = df.drop(columns=[lbl_col]).apply(pd.to_numeric, errors="coerce")
        X_all = _signed_log1p_df(X_all)
        y_all = (df[lbl_col].astype(str).str.strip().str.upper() != "BENIGN").astype(int).to_numpy()
        if smoke:
            X_all, y_all = _stratified_subsample(X_all, y_all, 1200, seed)
        tr_idx, te_idx = train_test_split(
            np.arange(len(y_all)), test_size=0.3, stratify=y_all, random_state=seed
        )
        X_tr = X_all.iloc[tr_idx].reset_index(drop=True)
        X_te = X_all.iloc[te_idx].reset_index(drop=True)
        return IDSSplit(
            key, "CIC-IDS-2017", ["Normal", "Attack"], X_tr, X_te, y_all[tr_idx].copy(), y_all[te_idx].copy(), seed
        )

    raise ValueError(f"Unknown IDS dataset key: {key}")
