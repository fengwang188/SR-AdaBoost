from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from typing import Any
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from time import perf_counter

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_name] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.model_selection import StratifiedKFold

from preprocess import DATASETS, iter_inner_preprocessed, validate_partition
from sample_routed_adaboost import (
    FIXED_ADABOOST_PARAMS,
    FIXED_FG_PARAMS,
    HARD_SAMPLE_QUANTILE,
    OOF_FOLDS,
    OOF_REPEATS,
    SampleRoutedAdaBoost,
)

ROOT = Path(__file__).resolve().parent
MAIN_DATASETS = [item[0] for item in DATASETS]
DEFAULT_SEEDS = [44, 45, 46, 48, 49, 50, 54, 58, 60, 61]
MODEL_ORDER = ["AdaBoost", "FG-AdaBoost-fixed", "SampleRouted-AdaBoost"]
METRICS = ["ACC", "PRE", "RE", "FPR", "F1"]
HIGHER_IS_BETTER = {"ACC": True, "PRE": True, "RE": True, "FPR": False, "F1": True}
ALPHA = 0.10
PROTOCOL_ID = "sample-routed-14-v1-mi-discrete"
EXPECTED_PREPROCESS_VERSION = "SR14_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    """计算文件SHA256，用于实验配置一致性检查。"""
    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def metric_values(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()
    if y_true.shape != y_pred.shape or set(np.unique(y_true)) != {0, 1}:
        raise ValueError("评价要求长度一致且真实标签同时包含0、1")
    if not set(np.unique(y_pred)).issubset({0, 1}):
        raise ValueError("预测标签必须属于{0,1}")
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    n = len(y_true)
    return {
        "ACC": float((tp + tn) / n),
        "PRE": float(tp / (tp + fp)) if tp + fp else 0.0,
        "RE": float(tp / (tp + fn)) if tp + fn else 0.0,
        "FPR": float(fp / (fp + tn)) if fp + tn else 0.0,
        "F1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "predicted_positive_count": int(tp + fp),
        "constant_prediction": bool(len(np.unique(y_pred)) == 1),
    }


def validate_package(package, datasets, seeds):

    if not isinstance(package, dict):
        raise ValueError("预处理包必须为字典")

    if "datasets" not in package or "protocol" not in package:
        raise ValueError("预处理包缺少 datasets 或 protocol")

    protocol = package["protocol"]

    # 检查预处理版本
    if protocol.get("version") != EXPECTED_PREPROCESS_VERSION:
        raise ValueError("预处理包版本与数据集实验不一致")

    # 检查全部数据集
    if set(package["datasets"]) != set(MAIN_DATASETS):
        raise ValueError("预处理包的数据集清单不完整或不一致")

    # 检查种子覆盖范围
    package_seeds = set(map(int, protocol.get("seeds", [])))

    if not set(map(int, seeds)).issubset(package_seeds):
        raise ValueError("预处理包缺少指定随机种子")

    # 检查严格5折×3次
    if (
        int(protocol.get("inner_folds", -1)) != 5
        or int(protocol.get("inner_repeats", -1)) != 3
    ):
        raise ValueError("预处理包不是严格5折×3次版本")

    # 保留原来的数据集和种子逐项检查
    for name in datasets:

        if name not in package["datasets"]:
            raise ValueError(f"预处理包缺少数据集：{name}")

        entry = package["datasets"][name]

        for seed in seeds:

            if int(seed) not in entry["outer"]:
                raise ValueError(f"{name} 缺少 seed={seed} 的外层划分")

            plan = entry["outer"][int(seed)]["inner_plan"]

            if (
                int(plan.get("requested_folds", -1)) != 5
                or int(plan.get("effective_folds", -1)) != 5
                or int(plan.get("repeats", -1)) != 3
                or len(plan.get("folds", [])) != 15
            ):
                raise ValueError(
                    f"{name} seed={seed} 的OOF计划不是完整5折×3次"
                )

def build_discrete_feature_mask(preprocessor_state, n_features):
    """根据外层训练预处理器的输出列名生成 MI 离散特征掩码。

    preprocess.py 的 ColumnTransformer 输出列名采用：
      - num__*：数值连续特征，掩码为 False；
      - cat__*：One-Hot 编码特征，掩码为 True。

    返回掩码与外层 X_train 的列顺序严格一致。该掩码只传入最终 FG
    分支的互信息筛选，不参与原始 AdaBoost 的 OOF 置信度估计。
    """
    if not isinstance(preprocessor_state, dict):
        raise TypeError("预处理状态必须为字典")

    feature_names = preprocessor_state.get("output_feature_names")
    if feature_names is None:
        raise KeyError("预处理状态缺少 output_feature_names")
    if not isinstance(feature_names, (list, tuple, np.ndarray)):
        raise TypeError("output_feature_names 必须为列表、元组或一维数组")

    feature_names = [str(name) for name in feature_names]
    if len(feature_names) != int(n_features):
        raise ValueError(
            "特征名称数量与预处理矩阵维度不一致："
            f"{len(feature_names)} != {int(n_features)}"
        )

    unknown = [
        name for name in feature_names
        if not name.startswith(("num__", "cat__"))
    ]
    if unknown:
        raise ValueError(f"发现无法识别的特征类型：{unknown[:10]}")

    discrete_mask = np.asarray(
        [name.startswith("cat__") for name in feature_names],
        dtype=bool,
    )
    if discrete_mask.ndim != 1 or discrete_mask.size != int(n_features):
        raise RuntimeError("生成的离散特征掩码维度异常")
    return discrete_mask


def build_cv_folds(entry, seed, outer_train_index):
    """从原始 X_raw 逐折重新拟合预处理器，生成15个 OOF 数据折。"""
    raw_to_local = {int(raw_index): local for local, raw_index in enumerate(outer_train_index)}
    cv_folds = []
    for fold in iter_inner_preprocessed(entry, int(seed)):
        valid_raw = np.asarray(fold["valid_index"], dtype=int)
        try:
            valid_local = np.asarray([raw_to_local[int(i)] for i in valid_raw], dtype=int)
        except KeyError as exc:
            raise RuntimeError("OOF验证索引不属于当前外层训练集") from exc
        cv_folds.append({
            "repeat": int(fold["repeat"]),
            "fold": int(fold["fold"]),
            "split_seed": int(fold["split_seed"]),
            "X_train": fold["X_train"],
            "y_train": fold["y_train"],
            "X_valid": fold["X_valid"],
            "y_valid": fold["y_valid"],
            "valid_local_index": valid_local,
            "valid_raw_index": valid_raw,
        })
    if len(cv_folds) != 15:
        raise RuntimeError(f"OOF计划应有15折，实际{len(cv_folds)}折")
    return cv_folds


def append_records(path: Path, records):
    if not records:
        return
    frame = pd.DataFrame(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")


def load_csv(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def pair_key(row):
    return str(row["dataset"]), int(row["seed"])


def is_complete_result_group(group):
    """检查一个 dataset-seed 是否具有完整且唯一的三个模型结果。"""

    required = {
        "protocol_id", "dataset", "seed", "model",
        *METRICS, "n_train", "n_test"
    }

    if not required.issubset(group.columns):
        return False

    # 必须恰好有三个模型记录
    if len(group) != len(MODEL_ORDER):
        return False

    # 模型名称必须各出现一次，不能重复或缺失
    models = group["model"].astype(str)

    if models.duplicated().any():
        return False

    if set(models) != set(MODEL_ORDER):
        return False

    # 协议版本必须一致
    if not group["protocol_id"].astype(str).eq(PROTOCOL_ID).all():
        return False

    # 五项指标必须全部为有限数值，且位于[0,1]
    values = group[METRICS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(values).all():
        return False

    if np.any(values < 0) or np.any(values > 1):
        return False

    # 训练集和测试集样本数必须有效
    for col in ("n_train", "n_test"):
        counts = pd.to_numeric(
            group[col], errors="coerce"
        ).to_numpy(dtype=float)

        if not np.isfinite(counts).all() or np.any(counts <= 0):
            return False

    return True


def remove_uncommitted_pair_logs(results_dir, completed_pairs):
    """resume 时只保留主结果中已完整提交的 dataset-seed 日志。"""
    for relative in [
        "logs/oof_fold_audit.csv", "logs/oof_sample_confidence.csv",
        "logs/test_routing.csv", "logs/split_audit.csv",
    ]:
        path = results_dir / relative
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if {"dataset", "seed"}.issubset(frame.columns):
            keys = list(zip(frame["dataset"].astype(str), frame["seed"].astype(int)))
            keep_mask = [key in completed_pairs for key in keys]
            if not all(keep_mask):
                frame.loc[keep_mask].to_csv(path, index=False, encoding="utf-8-sig")


def run_pair(dataset_name, entry, seed):
    outer = entry["outer"][int(seed)]
    train_index = np.asarray(outer["train_index"], dtype=int)
    test_index = np.asarray(outer["test_index"], dtype=int)
    validate_partition(entry["y"], entry["groups"], train_index, test_index)

    X_train = np.asarray(outer["X_train"], dtype=np.float32)
    X_test = np.asarray(outer["X_test"], dtype=np.float32)
    # 从完整外层训练集对应的预处理状态获取特征类型
    discrete_feature_mask = build_discrete_feature_mask(
        outer["preprocessor"],
        X_train.shape[1]
    )
    y_train = np.asarray(outer["y_train"], dtype=int)
    y_test = np.asarray(outer["y_test"], dtype=int)
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
        raise ValueError(f"{dataset_name} seed={seed}: 外层训练/测试集必须同时含两个类别")

    cv_folds = build_cv_folds(entry, seed, train_index)
    routed_model = SampleRoutedAdaBoost(
        random_state=int(seed),
        quantile=HARD_SAMPLE_QUANTILE,
        n_splits=OOF_FOLDS,
        n_repeats=OOF_REPEATS,
    )
    start = perf_counter()
    routed_model.fit(
        X_train,
        y_train,
        cv_folds,
        discrete_feature_mask=discrete_feature_mask
    )
    total_fit_seconds = perf_counter() - start

    # 两个基线直接复用 SampleRouted 内部已经独立训练好的两个模型。
    start = perf_counter()
    ada_prediction = routed_model.raw_model_.predict(X_test).astype(int)
    ada_predict_seconds = perf_counter() - start

    start = perf_counter()
    fg_prediction = routed_model.fg_model_.predict(X_test).astype(int)
    fg_predict_seconds = perf_counter() - start

    start = perf_counter()
    routed_prediction, route = routed_model.predict_with_details(X_test)
    routed_predict_seconds = perf_counter() - start
    routed_prediction = np.asarray(routed_prediction, dtype=int)

    model_predictions = {
        "AdaBoost": (ada_prediction, routed_model.raw_fit_seconds_, ada_predict_seconds),
        "FG-AdaBoost-fixed": (fg_prediction, routed_model.fg_fit_seconds_, fg_predict_seconds),
        "SampleRouted-AdaBoost": (
            routed_prediction, total_fit_seconds, routed_predict_seconds
        ),
    }
    result_rows = []
    for model_name in MODEL_ORDER:
        prediction, fit_seconds, predict_seconds = model_predictions[model_name]
        metrics = metric_values(y_test, prediction)
        result_rows.append({
            "protocol_id": PROTOCOL_ID,
            "dataset": dataset_name,
            "seed": int(seed),
            "model": model_name,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "n_discrete_features": int(discrete_feature_mask.sum()),
            "n_continuous_features": int((~discrete_feature_mask).sum()),
            "mi_feature_type_mask_enabled": True,
            **metrics,
            "fit_seconds": float(fit_seconds),
            "predict_seconds": float(predict_seconds),
            "oof_fit_seconds": float(routed_model.oof_fit_seconds_),
            "oof_threshold": float(routed_model.threshold_),
            "oof_quantile": float(routed_model.quantile),
            "test_easy_count": int(route["easy_count"]),
            "test_hard_count": int(route["hard_count"]),
            "test_easy_fraction": float(route["easy_count"] / len(y_test)),
            "test_hard_fraction": float(route["hard_count"] / len(y_test)),
            "n_oof_folds": int(len(cv_folds)),
            "oof_folds": OOF_FOLDS,
            "oof_repeats": OOF_REPEATS,
            "adaboost_parameters": json.dumps(FIXED_ADABOOST_PARAMS, ensure_ascii=False, sort_keys=True),
            "fg_parameters": json.dumps(FIXED_FG_PARAMS, ensure_ascii=False, sort_keys=True),
        })

    oof_fold_rows = []
    for record in routed_model.oof_fold_records_:
        oof_fold_rows.append({
            "dataset": dataset_name, "seed": int(seed), **record,
        })

    oof_sample_rows = []
    for record in routed_model.oof_records_:
        local_idx = int(record["train_local_index"])
        raw_idx = int(train_index[local_idx])
        oof_sample_rows.append({
            "dataset": dataset_name,
            "seed": int(seed),
            "train_local_index": local_idx,
            "raw_row_index": raw_idx,
            "y_true": int(y_train[local_idx]),
            "repeat": int(record["repeat"]),
            "fold": int(record["fold"]),
            "oof_confidence": float(record["confidence"]),
            "mean_oof_confidence": float(routed_model.oof_confidence_[local_idx]),
            "oof_threshold": float(routed_model.threshold_),
        })

    test_routing_rows = []
    raw_confidence = np.asarray(route["confidence"], dtype=float)
    easy_mask = np.asarray(route["easy_mask"], dtype=bool)
    for local_idx in range(len(y_test)):
        test_routing_rows.append({
            "dataset": dataset_name,
            "seed": int(seed),
            "test_local_index": int(local_idx),
            "raw_row_index": int(test_index[local_idx]),
            "y_true": int(y_test[local_idx]),
            "raw_adaboost_confidence": float(raw_confidence[local_idx]),
            "oof_threshold": float(routed_model.threshold_),
            "assigned_branch": "raw_adaboost" if easy_mask[local_idx] else "fg_adaboost",
            "is_easy": bool(easy_mask[local_idx]),
            "raw_adaboost_prediction": int(ada_prediction[local_idx]),
            "fg_adaboost_prediction": int(fg_prediction[local_idx]),
            "sample_routed_prediction": int(routed_prediction[local_idx]),
        })

    train_groups = np.unique(entry["groups"][train_index])
    test_groups = np.unique(entry["groups"][test_index])
    split_row = {
        "dataset": dataset_name,
        "seed": int(seed),
        "n_train": int(len(train_index)),
        "n_test": int(len(test_index)),
        "train_test_group_overlap": int(np.intersect1d(train_groups, test_groups).size),
        "inner_requested_folds": int(outer["inner_plan"]["requested_folds"]),
        "inner_effective_folds": int(outer["inner_plan"]["effective_folds"]),
        "inner_repeats": int(outer["inner_plan"]["repeats"]),
        "inner_fold_count": int(len(outer["inner_plan"]["folds"])),
        "n_discrete_features": int(discrete_feature_mask.sum()),
        "n_continuous_features": int((~discrete_feature_mask).sum()),
        "mi_feature_type_mask_enabled": True,
        "splitter": str(outer["splitter"]),
        "oof_threshold": float(routed_model.threshold_),
        "oof_confidence_mean": float(np.mean(routed_model.oof_confidence_)),
        "oof_confidence_std": float(np.std(routed_model.oof_confidence_)),
        "test_easy_count": int(route["easy_count"]),
        "test_hard_count": int(route["hard_count"]),
    }
    if split_row["train_test_group_overlap"] != 0:
        raise RuntimeError("外层训练/测试重复组发生交叉")
    return result_rows, oof_fold_rows, oof_sample_rows, test_routing_rows, split_row


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def write_summaries(results_dir, datasets, seeds):
    raw_path = results_dir / "raw" / "main_experiment_results.csv"
    raw = load_csv(raw_path)
    if raw.empty:
        return
    raw = raw[raw["protocol_id"] == PROTOCOL_ID].copy()
    # 汇总前检查每个 dataset-seed 的完整性
    expected_pairs = {
        (str(d), int(s))
        for d in datasets
        for s in seeds
    }

    present_pairs = set(
        zip(
            raw["dataset"].astype(str),
            raw["seed"].astype(int)
        )
    )

    expected_rows = len(expected_pairs) * len(MODEL_ORDER)

    invalid_pairs = []

    for key, group in raw.groupby(["dataset", "seed"]):
        if not is_complete_result_group(group):
            invalid_pairs.append((str(key[0]), int(key[1])))

    if (
            present_pairs != expected_pairs
            or len(raw) != expected_rows
            or invalid_pairs
    ):
        status = (
            "统计检验及正式汇总暂不生成：结果不完整。\\n"
            f"期望记录数：{expected_rows}\\n"
            f"实际记录数：{len(raw)}\\n"
            f"缺失或异常数据集-种子：{invalid_pairs}\\n"
        )

        (results_dir / "statistics" / "STATUS.txt").write_text(
            status,
            encoding="utf-8"
        )

        return
    group_cols = ["dataset", "model"]
    agg: dict[str, Any] = {
        metric: ["mean", "std"] for metric in METRICS
    }

    agg.update({
        "constant_prediction": "sum",
        "fit_seconds": "mean",
        "predict_seconds": "mean",
        "test_hard_fraction": "mean",
        "test_easy_fraction": "mean",
        "oof_threshold": "mean",
    })
    summary = raw.groupby(group_cols).agg(agg)
    summary.columns = [f"{a}_{b}" if b else a for a, b in summary.columns.to_flat_index()]
    summary = summary.reset_index()
    summary.to_csv(results_dir / "summary" / "dataset_summary.csv", index=False, encoding="utf-8-sig")

    overall_rows = []
    for model_name in MODEL_ORDER:
        part = summary[summary["model"] == model_name]
        row = {"model": model_name, "n_datasets": int(part["dataset"].nunique()),
               "n_dataset_seed_pairs": int(len(raw[raw["model"] == model_name]))}
        for metric in METRICS:
            values = part[f"{metric}_mean"].to_numpy(dtype=float)
            row[f"{metric}_macro_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"{metric}_across_dataset_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        row["constant_prediction_pairs"] = int(part["constant_prediction_sum"].sum())
        row["mean_test_hard_fraction"] = float(part["test_hard_fraction_mean"].mean())
        row["mean_test_easy_fraction"] = float(part["test_easy_fraction_mean"].mean())
        overall_rows.append(row)
    pd.DataFrame(overall_rows).to_csv(
        results_dir / "summary" / "overall_summary.csv", index=False, encoding="utf-8-sig"
    )

    expected_pairs = {(d, int(s)) for d in datasets for s in seeds}
    present_pairs = set(zip(raw["dataset"].astype(str), raw["seed"].astype(int)))
    expected_rows = len(expected_pairs) * len(MODEL_ORDER)
    if len(datasets) < 5:
        (results_dir / "statistics" / "STATUS.txt").write_text(
            "统计检验暂未生成：正式统计至少需要5个数据集；当前运行仅用于代码/小样本自检。\n",
            encoding="utf-8",
        )
        return
    if present_pairs != expected_pairs or len(raw) != expected_rows:
        (results_dir / "statistics" / "STATUS.txt").write_text(
            f"统计检验暂未生成：结果不完整。期望 {expected_rows} 行，实际 {len(raw)} 行。\n",
            encoding="utf-8",
        )
        return

    # 先对每个数据集的20个种子求均值，再以数据集为统计单元进行配对检验。
    dataset_matrix = summary.pivot(index="dataset", columns="model")
    dataset_matrix = dataset_matrix.reindex(index=datasets)
    friedman_rows, rank_rows, pairwise_rows = [], [], []
    for metric in METRICS:
        pivot = pd.DataFrame({
            model: dataset_matrix[(f"{metric}_mean", model)].to_numpy(dtype=float)
            for model in MODEL_ORDER
        }, index=datasets)
        if pivot.isna().any().any():
            raise RuntimeError(f"{metric}: 数据集/模型结果不完整，不能进行统计检验")
        arrays = [pivot[model].to_numpy(dtype=float) for model in MODEL_ORDER]
        block_values = np.column_stack(arrays)

        # 检查是否所有数据集上三个模型均完全并列
        all_tied = np.all(
            np.ptp(block_values, axis=1) <= 1e-12
        )

        if all_tied:
            statistic, p_value = 0.0, 1.0
        else:
            test = friedmanchisquare(*arrays)

            statistic = float(test.statistic)
            p_value = float(test.pvalue)

            if not np.isfinite(statistic) or not np.isfinite(p_value):
                raise RuntimeError(
                    f"{metric}: Friedman 检验返回非有限结果"
                )
        friedman_rows.append({
            "metric": metric, "n_datasets": len(datasets),
            "friedman_statistic": statistic, "p_value": p_value,
            "alpha": ALPHA, "significant": bool(p_value < ALPHA),
        })

        oriented = pivot[MODEL_ORDER].to_numpy(dtype=float)
        if not HIGHER_IS_BETTER[metric]:
            oriented = -oriented
        ranks = np.vstack([rankdata(-row, method="average") for row in oriented])
        for index, model_name in enumerate(MODEL_ORDER):
            rank_rows.append({
                "metric": metric, "model": model_name,
                "average_rank": float(ranks[:, index].mean()),
                "n_datasets": len(datasets),
            })

        pair_rows_metric, raw_p = [], []
        for model_a, model_b in combinations(MODEL_ORDER, 2):
            delta = pivot[model_a].to_numpy(dtype=float) - pivot[model_b].to_numpy(dtype=float)
            oriented_delta = delta if HIGHER_IS_BETTER[metric] else -delta
            if len(delta) < 2 or np.all(np.abs(delta) <= 1e-12):
                p_raw = 1.0
            else:
                try:
                    p_raw = float(wilcoxon(
                        oriented_delta, zero_method="pratt", alternative="two-sided", method="auto"
                    ).pvalue)
                except ValueError:
                    p_raw = 1.0
            wins = int(np.sum(oriented_delta > 1e-12))
            losses = int(np.sum(oriented_delta < -1e-12))
            ties = int(len(delta) - wins - losses)
            pair_rows_metric.append({
                "metric": metric, "model_a": model_a, "model_b": model_b,
                "n_datasets": len(delta),
                "mean_delta_a_minus_b": float(np.mean(delta)),
                "median_delta_a_minus_b": float(np.median(delta)),
                "wins_a": wins, "ties": ties, "wins_b": losses,
                "p_raw": p_raw,
            })
            raw_p.append(p_raw)
        adjusted = holm_adjust(raw_p)
        for row, p_adj in zip(pair_rows_metric, adjusted):
            row["p_holm_within_metric"] = float(p_adj)
            row["alpha"] = ALPHA
            row["significant_holm"] = bool(p_adj < ALPHA)
            pairwise_rows.append(row)

    (results_dir / "statistics").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(friedman_rows).to_csv(
        results_dir / "statistics" / "friedman_results.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(rank_rows).to_csv(
        results_dir / "statistics" / "average_ranks.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(pairwise_rows).to_csv(
        results_dir / "statistics" / "wilcoxon_holm_results.csv", index=False, encoding="utf-8-sig"
    )
    (results_dir / "statistics" / "STATUS.txt").write_text(
        f"统计检验完成：{len(datasets)}个数据集；每个数据集{len(seeds)}个种子；显著性水平 alpha={ALPHA}。\n",
        encoding="utf-8",
    )


def run_selftest():
    """使用合成数据检查 5折x3次 OOF、双模型训练及预测合并接口。"""
    rng = np.random.RandomState(20261030)
    X = rng.normal(size=(150, 8)).astype(np.float32)
    # 前两列用二值特征模拟 One-Hot 离散列，其余列按连续数值处理。
    X[:, :2] = (X[:, :2] > 0).astype(np.float32)
    latent = 1.5 * X[:, 0] - 0.7 * X[:, 1] + 0.2 * rng.normal(size=len(X))
    y = (latent > np.median(latent)).astype(int)
    folds = []
    for repeat in range(1, 4):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + repeat)
        for fold_id, (train_idx, valid_idx) in enumerate(cv.split(X, y), 1):
            folds.append({
                "repeat": repeat, "fold": fold_id,
                "split_seed": 100 + repeat,
                "X_train": X[train_idx], "y_train": y[train_idx],
                "X_valid": X[valid_idx], "y_valid": y[valid_idx],
                "valid_local_index": valid_idx,
            })
    discrete_mask = np.zeros(X.shape[1], dtype=bool)
    discrete_mask[:2] = True
    schema_mask = build_discrete_feature_mask(
        {"output_feature_names": [
            "num__continuous_1", "cat__category_a", "cat__category_b"
        ]},
        3,
    )
    if not np.array_equal(schema_mask, np.asarray([False, True, True])):
        raise AssertionError("预处理器特征名称到离散掩码的转换错误")

    model = SampleRoutedAdaBoost(random_state=42).fit(
        X,
        y,
        folds,
        discrete_feature_mask=discrete_mask,
    )
    pred, details = model.predict_with_details(X[:20])
    if len(pred) != 20 or details["easy_count"] + details["hard_count"] != 20:
        raise AssertionError("SampleRouted 预测合并自检失败")
    if not np.all(model.oof_count_ == 3):
        raise AssertionError("OOF 样本覆盖次数不是3")
    if not np.array_equal(model.discrete_feature_mask_, discrete_mask):
        raise AssertionError("SampleRouted 未正确保存离散特征掩码")
    fg_mask = model.fg_model_.granular_transformer_.discrete_feature_mask_
    if not np.array_equal(fg_mask, discrete_mask):
        raise AssertionError("离散特征掩码未传递到 FG 互信息筛选模块")
    fg_stats = model.fg_model_.granular_transformer_.stats_
    if int(fg_stats["n_discrete_features"]) != int(discrete_mask.sum()):
        raise AssertionError("FG 特征类型统计与掩码不一致")
    print("SAMPLE_ROUTED_SELFTEST_OK")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="SampleRouted-AdaBoost：类型感知互信息筛选 + 原始 AdaBoost OOF 置信度 + 双模型样本级分流。"
    )
    parser.add_argument("command", nargs="?", choices=["all", "selftest"], default="all")
    parser.add_argument("--input-joblib", type=Path, default=ROOT / "preprocessed_14.joblib")
    parser.add_argument("--datasets", nargs="+", choices=MAIN_DATASETS, default=MAIN_DATASETS.copy())
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS.copy())
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "all":
        if len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds):
            parser.error("datasets/seeds 不允许重复")
        if not args.seeds or min(args.seeds) < 0:
            parser.error("seeds 必须为非负整数")
        args.input_joblib = args.input_joblib.resolve()
        args.results_dir = args.results_dir.resolve()
    return args


def run_all(args):
    if not args.input_joblib.is_file():
        raise FileNotFoundError(f"找不到预处理包：{args.input_joblib}；请先运行 preprocess.py")
    package = joblib.load(args.input_joblib)
    validate_package(package, args.datasets, args.seeds)

    results_dir = args.results_dir
    raw_dir = results_dir / "raw"
    logs_dir = results_dir / "logs"
    summary_dir = results_dir / "summary"
    stats_dir = results_dir / "statistics"
    for folder in [raw_dir, logs_dir, summary_dir, stats_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    result_path = raw_dir / "main_experiment_results.csv"
    config = {
        "protocol_id": PROTOCOL_ID,
        "input_joblib_path": str(args.input_joblib.resolve()),

        "input_joblib_sha256": sha256_file(args.input_joblib),

        "source_sha256": {
            "run_sample_routed.py": sha256_file(__file__),
            **{
                name: sha256_file(ROOT / name)
                for name in [
                    "preprocess.py",
                    "sample_routed_adaboost.py",
                    "fuzzy_granulation_features.py",
                    "self_relation_only.py",
                    "fg_adaboost_core.py",
                ]
            },
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": args.datasets,
        "seeds": args.seeds,
        "outer_split": "70/30 stratified; exact duplicate groups isolated",
        "oof": {"folds": OOF_FOLDS, "repeats": OOF_REPEATS,
                "confidence": "abs(decision_function)/sum(abs(estimator_weights))",
                "hard_sample_threshold": "25th percentile of mean repeated OOF confidence"},
        "routing": "confidence > threshold -> raw AdaBoost; otherwise -> FG-AdaBoost",
        "mutual_information_feature_types": {
            "enabled": True,
            "discrete_prefix": "cat__",
            "continuous_prefix": "num__",
            "mask_source": "outer preprocessor output_feature_names",
            "scope": "final FG branch only; OOF/raw AdaBoost unchanged",
            "preprocessing_protocol": package["protocol"]["version"],
            "preprocessing_seeds": package["protocol"]["seeds"],
            "outer_test_fraction": package["protocol"]["outer_test_fraction"],
        },
        "models": MODEL_ORDER,
        "adaboost_parameters": FIXED_ADABOOST_PARAMS,
        "fg_parameters": FIXED_FG_PARAMS,
        "alpha": ALPHA,
        "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__},
    }

    config_path = results_dir / "config.json"

    if config_path.exists():

        if not args.resume:
            raise FileExistsError(
                f"结果目录已有 config.json：{results_dir}；"
                "如需续跑请增加 --resume 或更换目录"
            )

        # 读取已有实验配置
        try:
            old_config = json.loads(
                config_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise RuntimeError(
                "已有 config.json 无法读取，禁止续跑。"
            ) from exc

        # 忽略创建时间，只比较真正影响实验的配置
        old_check = {
            k: v for k, v in old_config.items()
            if k != "created_utc"
        }

        new_check = {
            k: v for k, v in config.items()
            if k != "created_utc"
        }

        # 配置不一致时禁止续跑
        if old_check != new_check:
            raise RuntimeError(
                "实验配置与已有结果不一致，禁止续跑！\n"
                "请使用新的 --results-dir，"
                "不要将不同版本实验结果混合。"
            )

        print("[RESUME] 实验配置核验通过，可以继续运行。", flush=True)

    else:

        if args.resume:
            raise FileNotFoundError(
                "指定了 --resume，但结果目录中不存在 config.json。"
                "首次运行请不要使用 --resume。"
            )

        # 保存本次实验配置
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        print("[CONFIG] 已创建新的实验配置。", flush=True)

    existing = load_csv(result_path)
    completed = set()
    if not existing.empty:
        existing = existing[existing.get("protocol_id", pd.Series(dtype=str)) == PROTOCOL_ID]
        for key, group in existing.groupby(["dataset", "seed"]):
            if is_complete_result_group(group):
                completed.add((str(key[0]), int(key[1])))
    expected = {(name, int(seed)) for name in args.datasets for seed in args.seeds}
    incomplete_existing = set()
    if not existing.empty:
        seen = set(zip(existing["dataset"].astype(str), existing["seed"].astype(int)))
        incomplete_existing = seen - completed
    if args.resume:
        remove_uncommitted_pair_logs(results_dir, completed)
        if incomplete_existing:
            existing = existing[
                ~existing.apply(lambda r: (str(r["dataset"]), int(r["seed"])) in incomplete_existing, axis=1)
            ]
            existing.to_csv(result_path, index=False, encoding="utf-8-sig")
    elif result_path.exists():
        raise FileExistsError(f"结果文件已存在：{result_path}；如需续跑请增加 --resume")

    print(f"[CONFIG] {PROTOCOL_ID}", flush=True)
    print(f"[JOBLIB] {args.input_joblib}", flush=True)
    print("[MODELS] AdaBoost / FG-AdaBoost-fixed / SampleRouted-AdaBoost", flush=True)
    print("[OOF] 5 folds x 3 repeats; raw AdaBoost confidence only", flush=True)
    print("[ROUTING] simple -> raw AdaBoost; difficult -> FG-AdaBoost", flush=True)
    print("[MI] cat__ columns=discrete; num__ columns=continuous; FG branch only", flush=True)

    for dataset_name in args.datasets:
        entry = package["datasets"][dataset_name]
        for seed in args.seeds:
            pair = (dataset_name, int(seed))
            if pair in completed:
                print(f"[SKIP] {dataset_name} seed={seed}", flush=True)
                continue
            print(f"[RUN] {dataset_name} seed={seed}", flush=True)
            try:
                result_rows, fold_rows, oof_rows, route_rows, split_row = run_pair(
                    dataset_name, entry, int(seed)
                )
                # 先保存审计日志，最后写主结果作为该 dataset-seed 的完成标记。
                append_records(logs_dir / "oof_fold_audit.csv", fold_rows)
                append_records(logs_dir / "oof_sample_confidence.csv", oof_rows)
                append_records(logs_dir / "test_routing.csv", route_rows)
                append_records(logs_dir / "split_audit.csv", [split_row])
                append_records(result_path, result_rows)
                completed.add(pair)
                print(
                    f"  threshold={result_rows[0]['oof_threshold']:.6f}; "
                    f"easy={result_rows[0]['test_easy_count']}; "
                    f"hard={result_rows[0]['test_hard_count']}; "
                    f"ACC routed={result_rows[2]['ACC']:.4f}",
                    flush=True,
                )
            except Exception:
                with (logs_dir / "failures.log").open("a", encoding="utf-8") as stream:
                    stream.write(f"{dataset_name} seed={seed}\n{traceback.format_exc()}\n")
                raise

    write_summaries(results_dir, args.datasets, args.seeds)
    if completed >= expected:
        print(f"SAMPLE_ROUTED_14_COMPLETE: {results_dir}", flush=True)
    else:
        print(f"SAMPLE_ROUTED_PARTIAL: {len(completed)}/{len(expected)} pairs", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "selftest":
        run_selftest()
    else:
        run_all(args)


if __name__ == "__main__":
    main()
