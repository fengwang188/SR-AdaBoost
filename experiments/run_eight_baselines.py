# -*- coding: utf-8 -*-
"""
八个传统基线模型主实验（14个数据集，10个随机种子）

模型：
    LR, SVM, RF, ExtraTrees,
    AdaBoost, XGBoost, LightGBM, CatBoost

实验约束：
1. 读取 preprocess.py 生成的 preprocessed_14.joblib；
2. 复用预处理包保存的外层训练/测试划分；
3. 不重新划分数据，不重新拟合预处理器；
4. 不使用测试集调参；
5. 八个基线模型采用固定参数；
6. 每个 dataset-seed 单独保存，支持 --resume；
7. 指标：ACC、PRE、RE、FPR、F1。

随机种子：
    44, 45, 46, 48, 49,
    50, 54, 58, 60, 61

依赖：
    numpy, pandas, scikit-learn, joblib,
    xgboost, lightgbm, catboost

项目目录需要包含：
    preprocess.py
    fg_adaboost_core.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

# 限制底层并行线程，降低多模型连续运行时的资源竞争。
for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ[_name] = "1"

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC

from preprocess import validate_partition
from fg_adaboost_core import create_adaboost_classifier


ROOT = Path(__file__).resolve().parent

MODEL_ORDER = [
    "LR",
    "SVM",
    "RF",
    "ExtraTrees",
    "AdaBoost",
    "XGBoost",
    "LightGBM",
    "CatBoost",
]
METRICS = ["ACC", "PRE", "RE", "FPR", "F1"]
DEFAULT_SEEDS = [44, 45, 46, 48, 49, 50, 54, 58, 60, 61]

FIXED_PARAMS = {
    "LR": {
        "C": 0.5,
        "solver": "lbfgs",
        "max_iter": 2000,
        "tol": 1e-4,
        "class_weight": None,
        "n_jobs": 1,
    },
    "SVM": {
        "C": 0.08,
        "kernel": "rbf",
        "gamma": "scale",
        "degree": 3,
        "coef0": 0.0,
        "shrinking": True,
        "probability": False,
        "tol": 1e-3,
        "class_weight": None,
        "max_iter": -1,
        "decision_function_shape": "ovr",
    },
    "RF": {
        "n_estimators": 60,
        "max_depth": 1,
        "min_samples_split": 8,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "criterion": "gini",
        "bootstrap": True,
        "max_samples": 0.8,
        "n_jobs": 1,
    },
    "ExtraTrees": {
        "n_estimators": 60,
        "max_depth": 1,
        "min_samples_split": 8,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "criterion": "gini",
        "bootstrap": False,
        "n_jobs": 1,
    },
    "AdaBoost": {
        "n_estimators": 50,
        "learning_rate": 1.0,
        "base_max_depth": 1,
        "base_min_samples_leaf": 2,
        "base_min_samples_split": 5,
        "base_criterion": "gini",
        "backend": "LiHang discrete AdaBoost (textbook Algorithm 8.1)",
    },
    "XGBoost": {
        "n_estimators": 40,
        "max_depth": 1,
        "learning_rate": 0.1,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "min_child_weight": 6,
        "gamma": 0.05,
        "reg_alpha": 0.05,
        "reg_lambda": 1.5,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "n_jobs": 1,
        "verbosity": 0,
    },
    "LightGBM": {
        "n_estimators": 40,
        "max_depth": 1,
        "learning_rate": 0.1,
        "subsample": 0.7,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "min_child_samples": 12,
        "reg_lambda": 1.5,
        "objective": "binary",
        "verbosity": -1,
        "n_jobs": 1,
    },
    "CatBoost": {
        "iterations": 40,
        "depth": 1,
        "learning_rate": 0.1,
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "l2_leaf_reg": 4.0,
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": 1,
    },
}

PROTOCOL_ID = "baselines-14d-v1"


def canonical_json(obj) -> str:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def metric_values(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true 与 y_pred 长度不一致。")
    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("真实标签必须同时包含0和1。")
    if not set(np.unique(y_pred)).issubset({0, 1}):
        raise ValueError("预测标签必须属于{0,1}。")

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    n = len(y_true)

    return {
        "ACC": float((tp + tn) / n),
        "PRE": float(tp / (tp + fp)) if tp + fp else 0.0,
        "RE": float(tp / (tp + fn)) if tp + fn else 0.0,
        "FPR": float(fp / (fp + tn)) if fp + tn else 0.0,
        "F1": float(2 * tp / (2 * tp + fp + fn))
              if (2 * tp + fp + fn) else 0.0,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "predicted_positive_count": int(tp + fp),
        "constant_prediction": bool(len(np.unique(y_pred)) == 1),
    }


def build_model(model_name: str, seed: int):
    if model_name == "LR":
        return LogisticRegression(**FIXED_PARAMS["LR"])

    if model_name == "SVM":
        return SVC(**FIXED_PARAMS["SVM"])

    if model_name == "RF":
        return RandomForestClassifier(
            random_state=int(seed), **FIXED_PARAMS["RF"]
        )

    if model_name == "ExtraTrees":
        return ExtraTreesClassifier(
            random_state=int(seed), **FIXED_PARAMS["ExtraTrees"]
        )

    if model_name == "AdaBoost":
        p = FIXED_PARAMS["AdaBoost"]
        return create_adaboost_classifier(
            max_depth=p["base_max_depth"],
            min_samples_leaf=p["base_min_samples_leaf"],
            min_samples_split=p["base_min_samples_split"],
            criterion=p["base_criterion"],
            n_estimators=p["n_estimators"],
            learning_rate=p["learning_rate"],
            random_state=int(seed),
        )

    if model_name == "XGBoost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("未安装 xgboost，请在当前实验环境安装。") from exc
        return XGBClassifier(
            random_state=int(seed), **FIXED_PARAMS["XGBoost"]
        )

    if model_name == "LightGBM":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("未安装 lightgbm，请在当前实验环境安装。") from exc
        return LGBMClassifier(
            random_state=int(seed), **FIXED_PARAMS["LightGBM"]
        )

    if model_name == "CatBoost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("未安装 catboost，请在当前实验环境安装。") from exc
        return CatBoostClassifier(
            random_seed=int(seed), **FIXED_PARAMS["CatBoost"]
        )

    raise ValueError(f"未知模型：{model_name}")


def validate_package(package: dict, datasets: list[str], seeds: list[int]) -> None:
    if not isinstance(package, dict) or "datasets" not in package:
        raise ValueError("输入文件不是预期的 preprocessed_14.joblib。")

    for dataset_name in datasets:
        if dataset_name not in package["datasets"]:
            raise KeyError(f"预处理包中不存在数据集：{dataset_name}")

        entry = package["datasets"][dataset_name]
        y_all = np.asarray(entry["y"], dtype=int).ravel()
        groups = np.asarray(entry["groups"]).ravel()

        if len(y_all) != len(groups):
            raise ValueError(f"{dataset_name}: y 与 groups 长度不一致。")
        if set(np.unique(y_all)) != {0, 1}:
            raise ValueError(f"{dataset_name}: 标签必须为0/1二分类。")

        for seed in seeds:
            if int(seed) not in entry["outer"]:
                raise KeyError(
                    f"{dataset_name} 缺少 seed={seed} 的已保存外层划分。"
                )

            outer = entry["outer"][int(seed)]
            train_idx = np.asarray(outer["train_index"], dtype=np.int64)
            test_idx = np.asarray(outer["test_index"], dtype=np.int64)

            validate_partition(y_all, groups, train_idx, test_idx)

            if len(np.unique(np.concatenate([train_idx, test_idx]))) != len(y_all):
                raise ValueError(f"{dataset_name} seed={seed}: 外层索引存在重复。")

            X_train = np.asarray(outer["X_train"], dtype=np.float32)
            X_test = np.asarray(outer["X_test"], dtype=np.float32)
            y_train = np.asarray(outer["y_train"], dtype=int).ravel()
            y_test = np.asarray(outer["y_test"], dtype=int).ravel()

            if X_train.ndim != 2 or X_test.ndim != 2:
                raise ValueError(f"{dataset_name} seed={seed}: 特征矩阵必须为二维。")
            if X_train.shape[0] != len(y_train) or X_test.shape[0] != len(y_test):
                raise ValueError(f"{dataset_name} seed={seed}: X/y 数量不一致。")
            if X_train.shape[1] != X_test.shape[1]:
                raise ValueError(f"{dataset_name} seed={seed}: 训练/测试特征维度不一致。")
            if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
                raise ValueError(f"{dataset_name} seed={seed}: 特征含NaN或Inf。")
            if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
                raise ValueError(f"{dataset_name} seed={seed}: 训练集或测试集缺少类别。")
            if not np.array_equal(y_train, y_all[train_idx]):
                raise ValueError(f"{dataset_name} seed={seed}: y_train 与索引不一致。")
            if not np.array_equal(y_test, y_all[test_idx]):
                raise ValueError(f"{dataset_name} seed={seed}: y_test 与索引不一致。")


def evaluate_model(model_name, X_train, y_train, X_test, seed):
    # 各模型使用同一份外层训练矩阵；仅在训练集上拟合模型。
    random.seed(int(seed))
    np.random.seed(int(seed))

    model = build_model(model_name, seed)

    t0 = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)
    fit_seconds = perf_counter() - t0

    t1 = perf_counter()
    prediction = np.asarray(model.predict(X_test), dtype=int).ravel()
    predict_seconds = perf_counter() - t1

    return prediction, float(fit_seconds), float(predict_seconds)


def run_one_pair(dataset_name, entry, seed):
    outer = entry["outer"][int(seed)]
    train_idx = np.asarray(outer["train_index"], dtype=np.int64)
    test_idx = np.asarray(outer["test_index"], dtype=np.int64)
    y_all = np.asarray(entry["y"], dtype=int).ravel()
    groups = np.asarray(entry["groups"]).ravel()

    validate_partition(y_all, groups, train_idx, test_idx)

    group_overlap = int(np.intersect1d(
        np.unique(groups[train_idx]), np.unique(groups[test_idx])
    ).size)
    if group_overlap != 0:
        raise RuntimeError(
            f"{dataset_name} seed={seed}: 训练集与测试集存在重复组交叉。"
        )

    X_train = np.asarray(outer["X_train"], dtype=np.float32)
    X_test = np.asarray(outer["X_test"], dtype=np.float32)
    y_train = np.asarray(outer["y_train"], dtype=int).ravel()
    y_test = np.asarray(outer["y_test"], dtype=int).ravel()

    rows = []
    for model_name in MODEL_ORDER:
        try:
            pred, fit_s, pred_s = evaluate_model(
                model_name, X_train, y_train, X_test, seed
            )
            metrics = metric_values(y_test, pred)
            row = {
                "protocol_id": PROTOCOL_ID,
                "dataset": dataset_name,
                "seed": int(seed),
                "model": model_name,
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "n_features": int(X_train.shape[1]),
                "splitter": str(outer.get("splitter", "")),
                "train_test_group_overlap": group_overlap,
                **metrics,
                "fit_seconds": fit_s,
                "predict_seconds": pred_s,
                "fixed_hyperparameters_json": canonical_json(FIXED_PARAMS[model_name]),
                "input_representation": "preprocessed_original",
                "status": "success",
                "error_message": "",
            }
            print(
                f"    [OK] {model_name}: ACC={metrics['ACC']:.4f}, "
                f"F1={metrics['F1']:.4f}, fit={fit_s:.2f}s",
                flush=True,
            )
        except Exception as exc:
            row = {
                "protocol_id": PROTOCOL_ID,
                "dataset": dataset_name,
                "seed": int(seed),
                "model": model_name,
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "n_features": int(X_train.shape[1]),
                "splitter": str(outer.get("splitter", "")),
                "train_test_group_overlap": group_overlap,
                **{m: np.nan for m in METRICS},
                "TN": np.nan, "FP": np.nan, "FN": np.nan, "TP": np.nan,
                "predicted_positive_count": np.nan,
                "constant_prediction": np.nan,
                "fit_seconds": np.nan, "predict_seconds": np.nan,
                "fixed_hyperparameters_json": canonical_json(FIXED_PARAMS[model_name]),
                "input_representation": "preprocessed_original",
                "status": "failed",
                "error_message": f"{type(exc).__name__}: {exc}",
            }
            print(
                f"    [FAILED] {model_name}: {type(exc).__name__}: {exc}",
                flush=True,
            )
        rows.append(row)

    audit = {
        "dataset": dataset_name,
        "seed": int(seed),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_features": int(X_train.shape[1]),
        "splitter": str(outer.get("splitter", "")),
        "actual_test_fraction": float(len(test_idx) / len(y_all)),
        "train_positive_fraction": float(np.mean(y_train == 1)),
        "test_positive_fraction": float(np.mean(y_test == 1)),
        "train_test_group_overlap": group_overlap,
    }
    return rows, audit


def pair_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        df = pd.read_csv(path)
        if len(df) != len(MODEL_ORDER):
            return False
        if set(df["model"].astype(str)) != set(MODEL_ORDER):
            return False
        if not df["status"].astype(str).eq("success").all():
            return False
        return bool(np.isfinite(
            df[METRICS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        ).all())
    except Exception:
        return False


def collect_pairs(pair_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(pair_dir.glob("*.csv")):
        try:
            frame = pd.read_csv(path)
            if not frame.empty:
                frames.append(frame)
        except Exception as exc:
            print(f"[WARN] 读取 {path.name} 失败：{exc}", flush=True)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(
        ["dataset", "seed", "model"]
    ).reset_index(drop=True)


def write_summary(results_dir: Path, datasets: list[str], seeds: list[int]):
    raw_path = results_dir / "raw" / "main_experiment_results.csv"
    if not raw_path.exists():
        return

    raw = pd.read_csv(raw_path)
    success = raw[raw["status"].astype(str).eq("success")].copy()

    if not success.empty:
        agg = {m: ["mean", "std"] for m in METRICS}
        agg["constant_prediction"] = "sum"
        summary = success.groupby(["dataset", "model"]).agg(agg)
        summary.columns = [
            f"{a}_{b}" for a, b in summary.columns.to_flat_index()
        ]
        summary = summary.reset_index()
        atomic_csv(summary, results_dir / "summary" / "dataset_summary.csv")

        overall = []
        for model_name in MODEL_ORDER:
            part = summary[summary["model"] == model_name]
            row = {
                "model": model_name,
                "n_datasets": int(part["dataset"].nunique()),
                "n_successful_pairs": int(
                    success.loc[success["model"] == model_name, ["dataset", "seed"]]
                    .drop_duplicates().shape[0]
                ),
                "constant_prediction_pairs": int(
                    part["constant_prediction_sum"].sum()
                ) if not part.empty else 0,
            }
            for metric in METRICS:
                vals = part[f"{metric}_mean"].to_numpy(float)
                row[f"{metric}_macro_mean"] = (
                    float(np.mean(vals)) if len(vals) else np.nan
                )
                row[f"{metric}_across_dataset_std"] = (
                    float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
                )
            overall.append(row)

        atomic_csv(
            pd.DataFrame(overall),
            results_dir / "summary" / "overall_summary.csv",
        )

    expected_pairs = {(d, int(s)) for d in datasets for s in seeds}
    actual_pairs = set(zip(raw["dataset"].astype(str), raw["seed"].astype(int)))
    expected_rows = len(expected_pairs) * len(MODEL_ORDER)
    success_rows = raw[raw["status"].astype(str).eq("success")]
    failed = raw[raw["status"].astype(str).ne("success")]
    complete = (
        actual_pairs == expected_pairs
        and len(raw) == expected_rows
        and len(success_rows) == expected_rows
    )

    status = [
        f"protocol_id={PROTOCOL_ID}",
        f"datasets={len(datasets)}",
        f"seeds={seeds}",
        f"expected_dataset_seed_pairs={len(expected_pairs)}",
        f"actual_dataset_seed_pairs={len(actual_pairs)}",
        f"expected_model_rows={expected_rows}",
        f"actual_model_rows={len(raw)}",
        f"successful_model_rows={len(success_rows)}",
        f"failed_model_rows={len(failed)}",
        f"complete={complete}",
    ]
    if not failed.empty:
        status.append("failed_records:")
        for _, r in failed.iterrows():
            status.append(
                f"{r['dataset']} seed={r['seed']} model={r['model']}: "
                f"{r.get('error_message', '')}"
            )
    (results_dir / "statistics").mkdir(parents=True, exist_ok=True)
    (results_dir / "statistics" / "STATUS.txt").write_text(
        "\n".join(status) + "\n", encoding="utf-8"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="八个传统基线模型实验"
    )
    parser.add_argument(
        "--input-joblib", type=Path,
        default=ROOT / "preprocessed_14.joblib"
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        default=DEFAULT_SEEDS
    )
    parser.add_argument(
        "--datasets", nargs="+", type=str, default=None,
        help="默认运行预处理包中的全部数据集。"
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=ROOT / "results_baselines"
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = args.input_joblib.expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"找不到预处理包：{input_path}")

    package = joblib.load(input_path)
    if not isinstance(package, dict) or "datasets" not in package:
        raise ValueError("输入文件不是预期的 preprocessed_14.joblib。")

    datasets = (
        list(args.datasets) if args.datasets
        else list(package["datasets"].keys())
    )
    seeds = [int(s) for s in args.seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("随机种子不能重复。")
    if len(set(datasets)) != len(datasets):
        raise ValueError("数据集名称不能重复。")

    validate_package(package, datasets, seeds)

    pair_dir = results_dir / "pairs"
    raw_dir = results_dir / "raw"
    logs_dir = results_dir / "logs"
    summary_dir = results_dir / "summary"
    stats_dir = results_dir / "statistics"

    config = {
        "protocol_id": PROTOCOL_ID,
        "input_joblib": str(input_path),
        "input_joblib_sha256": sha256_file(input_path),
        "datasets": datasets,
        "seeds": seeds,
        "models": MODEL_ORDER,
        "metrics": METRICS,
        "outer_split": "reuse saved outer split",
        "preprocessing": "reuse saved train-fitted preprocessing",
        "parameters": FIXED_PARAMS,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    hash_config = {k: v for k, v in config.items() if k != "created_utc"}
    config_id = hashlib.sha256(
        canonical_json(hash_config).encode("utf-8")
    ).hexdigest()
    config["config_id"] = config_id

    manifest = results_dir / "config.json"
    if manifest.exists():
        if not args.resume:
            raise FileExistsError(
                f"结果目录已存在：{results_dir}。续跑请添加 --resume，"
                "或指定新的 --results-dir。"
            )
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old.get("config_id") != config_id:
            raise RuntimeError(
                "已有结果目录的输入文件、数据集、种子或参数与本次运行不一致。"
            )
    else:
        if results_dir.exists() and any(results_dir.iterdir()):
            raise RuntimeError(
                f"结果目录非空但没有 config.json，请更换目录：{results_dir}"
            )
        for folder in (pair_dir, raw_dir, logs_dir, summary_dir, stats_dir):
            folder.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (logs_dir / "baseline_parameters.json").write_text(
            json.dumps(FIXED_PARAMS, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    for folder in (pair_dir, raw_dir, logs_dir, summary_dir, stats_dir):
        folder.mkdir(parents=True, exist_ok=True)

    total = len(datasets) * len(seeds)
    done = sum(
        pair_complete(pair_dir / f"{d}__seed{s}.csv")
        for d in datasets for s in seeds
    )

    print(f"[INPUT] {input_path}", flush=True)
    print(f"[OUTPUT] {results_dir}", flush=True)
    print(f"[DATASETS] {len(datasets)}", flush=True)
    print(f"[SEEDS] {seeds}", flush=True)
    print(f"[MODELS] {MODEL_ORDER}", flush=True)
    print(f"[PROGRESS] {done}/{total} dataset-seed pairs already complete", flush=True)

    audit_path = logs_dir / "split_audit.csv"
    audit_rows = (
        pd.read_csv(audit_path).to_dict("records")
        if audit_path.exists() else []
    )

    for dataset_name in datasets:
        entry = package["datasets"][dataset_name]
        for seed in seeds:
            pair_path = pair_dir / f"{dataset_name}__seed{seed}.csv"
            if args.resume and pair_complete(pair_path):
                print(f"[SKIP] {dataset_name} seed={seed}", flush=True)
                continue

            print(f"[PAIR] {dataset_name} seed={seed}", flush=True)
            rows, audit = run_one_pair(dataset_name, entry, seed)
            atomic_csv(pd.DataFrame(rows), pair_path)

            audit_rows = [
                r for r in audit_rows
                if not (
                    str(r.get("dataset")) == dataset_name
                    and int(r.get("seed")) == int(seed)
                )
            ]
            audit_rows.append(audit)
            atomic_csv(pd.DataFrame(audit_rows), audit_path)

            raw = collect_pairs(pair_dir)
            if not raw.empty:
                atomic_csv(raw, raw_dir / "main_experiment_results.csv")
            done += 1
            print(f"[PAIR-DONE] {dataset_name} seed={seed}; {done}/{total}", flush=True)

    raw = collect_pairs(pair_dir)
    if not raw.empty:
        atomic_csv(raw, raw_dir / "main_experiment_results.csv")
    write_summary(results_dir, datasets, seeds)

    status_path = stats_dir / "STATUS.txt"
    if status_path.exists():
        print(status_path.read_text(encoding="utf-8"), flush=True)
    print(f"EIGHT_BASELINES_COMPLETE: {results_dir}", flush=True)


if __name__ == "__main__":
    main()

