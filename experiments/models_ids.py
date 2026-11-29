# -*- coding: utf-8 -*-
"""11-model registry for Network Intrusion Detection (Section 4.3 of IJMLC paper).

100% consistent with Section 4.1.2 fixed hyperparameters + Lai et al. (IEEE T-ITS 2025):
  - AdaBoost, FG-sub, SR-Fast (all frozen max_depth=1, n_estimators=50, k=20, t+=t-=5, theta=0.8, eta=0.25)
  - LR, RF, XGBoost, LightGBM (exact Section 4.1.2 shallow weak-learner protocol)
  - FGSVM (Lai et al., IEEE T-ITS 2025: t=5, sigma=0.5, beta=0.8, LIBSVM RBF SVC max_iter=5000)
  - MLP, 1D-CNN, LSTM (PyTorch GPU baselines)
"""
from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "sr_adaboost"))

from fg_adaboost_core import create_adaboost_classifier
from fuzzy_granulation_features import preprocess_train_test
from sample_routed_adaboost import (
    FIXED_ADABOOST_PARAMS,
    FIXED_FG_PARAMS,
    HARD_SAMPLE_QUANTILE,
    make_raw_adaboost,
    normalized_absolute_margin,
)
from self_relation_only import SelfRelationExcludedTransformer


ALL_MODELS: List[str] = [
    "AdaBoost",
    "FG-sub",
    "SR-Fast",
    "LR",
    "RF",
    "XGBoost",
    "LightGBM",
    "FGSVM",
    "MLP",
    "1D-CNN",
    "LSTM",
]
DL_MODELS = {"MLP", "1D-CNN", "LSTM"}
MAX_REF_CANDIDATES = 4000


def prepare_features(X_tr_raw, X_te_raw) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_tr, X_te, _, prep = preprocess_train_test(X_tr_raw, X_te_raw)
    try:
        names = prep.get_feature_names_out()
        disc = np.asarray([str(c).startswith("cat__") for c in names], dtype=bool)
    except Exception:
        disc = np.zeros(X_tr.shape[1], dtype=bool)
    return X_tr, X_te, disc


def signed_norm_score(model, X: np.ndarray) -> np.ndarray:
    inner = model.classifier_ if hasattr(model, "classifier_") else model
    scores = np.asarray(model.decision_function(X), dtype=float).reshape(-1)
    weights = np.asarray(inner.estimator_weights_, dtype=float).reshape(-1)
    if np.isinf(weights).any():
        return np.where(scores >= 0.0, 1.0, -1.0)
    denom = float(np.sum(np.abs(weights)))
    if not np.isfinite(denom) or denom <= 0.0:
        return np.where(scores >= 0.0, 1.0, -1.0)
    return np.clip(scores / denom, -1.0, 1.0)


class SubsampledSelfRelationFG:
    """Scalable FG-AdaBoost with stratified candidate subsampling (n_sub<=4000)."""

    def __init__(self, seed: int, discrete_feature_mask=None, max_candidates: int = MAX_REF_CANDIDATES):
        self.seed = int(seed)
        self.discrete_feature_mask = discrete_feature_mask
        self.max_candidates = int(max_candidates)

    def fit(self, X: np.ndarray, y: np.ndarray):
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
            n_pos = max(min(10, len(pos_idx)), int(round(self.max_candidates * len(pos_idx) / n)))
            n_pos = min(n_pos, len(pos_idx))
            n_neg = min(len(neg_idx), max(2, self.max_candidates - n_pos))
            sub_idx = np.sort(
                np.concatenate([
                    rng.choice(pos_idx, size=n_pos, replace=False),
                    rng.choice(neg_idx, size=n_neg, replace=False),
                ])
            )
            self.transformer_.fit(X[sub_idx], y[sub_idx])
            pos_full = sub_idx[self.transformer_.pos_reference_indices_]
            neg_full = sub_idx[self.transformer_.neg_reference_indices_]
            X_fg = np.asarray(self.transformer_.transform(X), dtype=np.float64).copy()
            X_sel = X[:, self.transformer_.selected_feature_indices_]
            for row_id in sorted(set(pos_full.tolist() + neg_full.tolist())):
                phi_pos = self.transformer_._membership(
                    X_sel[row_id : row_id + 1], self.transformer_.pos_reference_samples_
                )
                phi_neg = self.transformer_._membership(
                    X_sel[row_id : row_id + 1], self.transformer_.neg_reference_samples_
                )
                pm = np.flatnonzero(pos_full == row_id)
                nm = np.flatnonzero(neg_full == row_id)
                if len(pm):
                    phi_pos = np.delete(phi_pos, int(pm[0]), axis=1)
                else:
                    phi_neg = np.delete(phi_neg, int(nm[0]), axis=1)
                X_fg[row_id, -12:] = self.transformer_._contrast_features(phi_pos, phi_neg)[0]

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

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_fg = self.transformer_.transform(np.asarray(X, dtype=np.float64))
        return self.classifier_.predict(X_fg).astype(int)


def run_sr_family(
    model_name: str,
    X_tr_raw,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    disc_mask: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    if model_name == "AdaBoost":
        t0 = perf_counter()
        m = make_raw_adaboost(seed).fit(X_tr, y_tr)
        fit_sec = perf_counter() - t0
        t0 = perf_counter()
        y_pred = m.predict(X_te).astype(int)
        pred_sec = perf_counter() - t0
        return {"y_pred": y_pred, "fit_seconds": fit_sec, "predict_seconds": pred_sec, "device": "cpu", "extra": {}}

    if model_name == "FG-sub":
        t0 = perf_counter()
        m = SubsampledSelfRelationFG(seed, discrete_feature_mask=disc_mask).fit(X_tr, y_tr)
        fit_sec = perf_counter() - t0
        t0 = perf_counter()
        y_pred = m.predict(X_te).astype(int)
        pred_sec = perf_counter() - t0
        return {"y_pred": y_pred, "fit_seconds": fit_sec, "predict_seconds": pred_sec, "device": "cpu", "extra": {}}

    # SR-Fast: 5x1 leak-free OOF + n_sub=4000 FG + cached decision-score routing (Section 4.2.7)
    oof = np.zeros(len(y_tr), dtype=float)
    oof_sec = 0.0
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed * 10 + 1)
    for fid, (f_tr, f_va) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr), start=1):
        t0 = perf_counter()
        X_ftr, X_fva, _ = prepare_features(X_tr_raw.iloc[f_tr], X_tr_raw.iloc[f_va])
        fm = make_raw_adaboost(seed * 100 + 10 + fid).fit(X_ftr, y_tr[f_tr])
        oof[f_va] = normalized_absolute_margin(fm, X_fva)
        oof_sec += perf_counter() - t0
    tau = float(np.quantile(oof, HARD_SAMPLE_QUANTILE))

    t0 = perf_counter()
    raw_m = make_raw_adaboost(seed).fit(X_tr, y_tr)
    raw_fit_sec = perf_counter() - t0

    t0 = perf_counter()
    fg_m = SubsampledSelfRelationFG(seed, discrete_feature_mask=disc_mask).fit(X_tr, y_tr)
    fg_fit_sec = perf_counter() - t0

    # Cached decision-score prediction
    t0 = perf_counter()
    raw_scores = signed_norm_score(raw_m, X_te)
    hard_mask = np.abs(raw_scores) <= tau
    y_pred = np.where(raw_scores > 0.0, 1, 0).astype(int)
    if np.any(hard_mask):
        y_pred[hard_mask] = fg_m.predict(X_te[hard_mask]).astype(int)
    pred_sec = perf_counter() - t0

    # Proposition-1 routing diagnostics (outside timed prediction)
    raw_full = np.where(raw_scores > 0.0, 1, 0).astype(int)
    fg_full = fg_m.predict(X_te).astype(int)
    easy_mask = ~hard_mask
    p = float(np.mean(hard_mask))
    e_raw_all = float(np.mean(raw_full != y_te))
    e_fg_all = float(np.mean(fg_full != y_te))
    extra = {
        "threshold": tau,
        "routed_rate": p,
        "hard_count": int(np.sum(hard_mask)),
        "easy_count": int(np.sum(easy_mask)),
        "err_low_raw": float(np.mean(raw_full[hard_mask] != y_te[hard_mask])) if np.any(hard_mask) else float("nan"),
        "err_low_fg": float(np.mean(fg_full[hard_mask] != y_te[hard_mask])) if np.any(hard_mask) else float("nan"),
        "err_high_raw": float(np.mean(raw_full[easy_mask] != y_te[easy_mask])) if np.any(easy_mask) else float("nan"),
        "err_high_fg": float(np.mean(fg_full[easy_mask] != y_te[easy_mask])) if np.any(easy_mask) else float("nan"),
        "err_raw_all": e_raw_all,
        "err_fg_all": e_fg_all,
        "err_sr_all": float(np.mean(y_pred != y_te)),
        "err_matched_random": (1.0 - p) * e_raw_all + p * e_fg_all,
        "oof_fit_seconds": oof_sec,
        "raw_fit_seconds": raw_fit_sec,
        "fg_fit_seconds": fg_fit_sec,
        "hard_mask": hard_mask,
        "raw_pred": raw_full,
        "fg_pred": fg_full,
    }
    return {
        "y_pred": y_pred,
        "fit_seconds": float(oof_sec + raw_fit_sec + fg_fit_sec),
        "predict_seconds": float(pred_sec),
        "device": "cpu",
        "extra": extra,
    }


class FGSVMIDS:
    """Lai et al. (IEEE T-ITS Dec. 2025) FGSVM with C++ LIBSVM RBF backend."""

    def __init__(self, n_refs=5, C=1.0, gamma="scale", sigma=0.5, beta=0.8, max_iter=5000, random_state=0):
        self.n_refs = int(n_refs)
        self.C = float(C)
        self.gamma = gamma
        self.sigma = float(sigma)
        self.beta = float(beta)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

    def _gran(self, ref: np.ndarray, X: np.ndarray) -> np.ndarray:
        sim = 1.0 - np.abs(X - ref)
        a = max(0.0, self.sigma - self.beta / 2.0)
        b = min(1.0, self.sigma + self.beta / 2.0)
        return np.clip((sim - a) / (b - a), 0.0, 1.0).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        y_pm = np.where(np.asarray(y).ravel() == 1, 1, -1)
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), size=min(self.n_refs, len(X)), replace=False)
        self.refs_ = X[idx].copy()
        self.svms_ = []
        for r in self.refs_:
            svm = SVC(
                C=self.C,
                kernel="rbf",
                gamma=self.gamma,
                tol=1e-3,
                max_iter=self.max_iter,
                cache_size=2000,
            )
            svm.fit(self._gran(r, X), y_pm)
            self.svms_.append(svm)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        votes = np.zeros(len(X), dtype=float)
        for r, svm in zip(self.refs_, self.svms_):
            votes += svm.predict(self._gran(r, X))
        return (votes > 0.0).astype(int)


def run_classical_baseline(
    model_name: str, X_tr: np.ndarray, X_te: np.ndarray, y_tr: np.ndarray, seed: int
) -> Dict[str, Any]:
    if model_name == "LR":
        model = LogisticRegression(solver="lbfgs", C=0.5, max_iter=2000, random_state=seed)
    elif model_name == "RF":
        model = RandomForestClassifier(
            n_estimators=60,
            max_depth=1,
            min_samples_split=8,
            min_samples_leaf=4,
            max_features="sqrt",
            bootstrap=True,
            max_samples=0.8,
            random_state=seed,
            n_jobs=1,
        )
    elif model_name == "XGBoost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=40,
            max_depth=1,
            learning_rate=0.1,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=1.5,
            min_child_weight=6,
            gamma=0.05,
            reg_alpha=0.05,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
    elif model_name == "LightGBM":
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            n_estimators=40,
            max_depth=1,
            num_leaves=2,
            learning_rate=0.1,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=1.5,
            min_child_samples=12,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
    elif model_name == "FGSVM":
        model = FGSVMIDS(
            n_refs=5, C=1.0, gamma="scale", sigma=0.5, beta=0.8, max_iter=5000, random_state=seed
        )
    else:
        raise ValueError(f"Unknown classical baseline: {model_name}")

    t0 = perf_counter()
    model.fit(X_tr, y_tr)
    fit_sec = perf_counter() - t0

    t0 = perf_counter()
    y_pred = np.asarray(model.predict(X_te), dtype=int).ravel()
    pred_sec = perf_counter() - t0
    return {
        "y_pred": y_pred,
        "fit_seconds": float(fit_sec),
        "predict_seconds": float(pred_sec),
        "device": "cpu",
        "extra": {},
    }


def run_dl_baseline(
    model_name: str,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    epochs: int = 20,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = StandardScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -10.0, 10.0).astype(np.float32)
    X_te_s = np.clip(scaler.transform(X_te), -10.0, 10.0).astype(np.float32)
    d_in = X_tr_s.shape[1]
    batch_size = 512 if len(y_tr) >= 5000 else 128

    class TabularMLP(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            return self.net(x)

    class Tabular1DCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(4),
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 4, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            return self.head(self.conv(x.unsqueeze(1)))

    class TabularLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=64, num_layers=1, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            out, (h_n, _) = self.lstm(x.unsqueeze(-1))
            return self.head(torch.cat([out.mean(dim=1), h_n[-1]], dim=1))

    if model_name == "MLP":
        net = TabularMLP(d_in).to(device)
    elif model_name == "1D-CNN":
        net = Tabular1DCNN().to(device)
    elif model_name == "LSTM":
        net = TabularLSTM().to(device)
    else:
        raise ValueError(f"Unknown DL baseline: {model_name}")

    gen = torch.Generator()
    gen.manual_seed(seed)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.int64))),
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(y_tr) > batch_size and len(y_tr) % batch_size == 1),
        generator=gen,
    )
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te_s)), batch_size=2048, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    net.train()
    for _ in range(epochs):
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            opt.step()
        sched.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    fit_sec = perf_counter() - t0

    net.eval()
    preds = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    with torch.no_grad():
        for (xb,) in te_loader:
            logits = net(xb.to(device, non_blocking=True))
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    pred_sec = perf_counter() - t0

    dev_str = f"cuda:{torch.cuda.get_device_name(0)}" if device.type == "cuda" else "cpu"
    return {
        "y_pred": np.concatenate(preds, axis=0).astype(int),
        "fit_seconds": float(fit_sec),
        "predict_seconds": float(pred_sec),
        "device": dev_str,
        "extra": {"epochs": int(epochs), "batch_size": int(batch_size)},
    }
