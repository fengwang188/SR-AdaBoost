# -*- coding: utf-8 -*-
"""
14个数据集 SampleRouted-AdaBoost 参数敏感性分析（单因素 OFAT）。

默认方案 A：
    5 个代表性数据集 × 10 个随机种子
    数据集：Sonar、Ionosphere、Banknote、Vehicle、Gisette
    种子：44、45、46、48、49、50、54、58、60、61

方案 B：
    全部 14 个数据集 × 3 个随机种子（44、50、61）

本程序只新增敏感性分析，不修改预处理文件和正式主实验文件。
需要与以下文件放在同一目录：
    preprocess.py
    sample_routed_adaboost.py
    self_relation_only.py
    fg_adaboost_core.py
    fuzzy_granulation_features.py
    preprocessed_14.joblib

运行：
    python run_sensitivity.py --profile A
    python run_sensitivity.py --profile B
    python run_sensitivity.py --profile A --resume

可通过 --datasets 和 --seeds 覆盖 profile 默认选择。
"""

from __future__ import annotations

# 限制底层线程数，避免多线程库争抢资源。
import os

for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ[_name] = "1"

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# 直接复用当前14数据集预处理函数和正式模型中的原始AdaBoost参数、
# OOF置信度计算函数，避免重新定义或改变已有算法。
from preprocess import DATASETS, iter_inner_preprocessed
from sample_routed_adaboost import (
    FIXED_ADABOOST_PARAMS,
    FIXED_FG_PARAMS,
    HARD_SAMPLE_QUANTILE,
    OOF_FOLDS,
    OOF_REPEATS,
    make_raw_adaboost,
    normalized_absolute_margin,
)
from self_relation_only import SelfRelationExcludedFGAdaBoostClassifier


# ============================================================
# 1. 实验配置
# ============================================================

ROOT = Path(__file__).resolve().parent

DEFAULT_INPUT_JOBLIB = ROOT / "preprocessed_14.joblib"

# 方案A：小样本、中等样本、高维样本代表数据集。
PROFILE_A_DATASETS = [
    "sonar",
    "ionosphere",
    "banknote",
    "fgtable_vehicle",
    "gisette",
]

# 方案A使用当前14数据集预处理包中的全部10个种子。
PROFILE_A_SEEDS = [
    44, 45, 46, 48, 49, 50, 54, 58, 60, 61
]

# 方案B：全部14个数据集，选取3个代表性种子。
PROFILE_B_SEEDS = [44, 50, 61]

# 参考样本数量：正、负类使用相同数量。
T_VALUES = [4, 5, 7, 10, 15]

# 当前正式模型 theta=0.8，因此扫描范围必须包含0.8。
THETA_VALUES = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9]

# OOF困难样本分位数。
Q_HARD_VALUES = [0.10, 0.25, 0.50, 0.75, 0.90]

# 从正式模型代码中读取中心/默认参数，不在此处另行改写。
DEFAULT_T = int(FIXED_FG_PARAMS["n_pos_refs"])
DEFAULT_T_NEG = int(FIXED_FG_PARAMS["n_neg_refs"])
DEFAULT_THETA = float(FIXED_FG_PARAMS["theta"])
DEFAULT_Q_HARD = float(HARD_SAMPLE_QUANTILE)

if DEFAULT_T != DEFAULT_T_NEG:
    raise RuntimeError(
        "当前正式模型的正、负类参考样本数不相等；"
        "本敏感性分析按 t+=t- 的方案设计，需先核实模型协议。"
    )

if not np.isclose(DEFAULT_Q_HARD, 0.25):
    raise RuntimeError(
        "当前敏感性分析预设的中心 q_hard=0.25，"
        "但当前模型代码中的默认分位数不是0.25，请先核实。"
    )

if DEFAULT_T not in T_VALUES:
    raise RuntimeError("T_VALUES 必须包含当前正式模型的默认 t。")

if not any(np.isclose(DEFAULT_THETA, x) for x in THETA_VALUES):
    raise RuntimeError("THETA_VALUES 必须包含当前正式模型的默认 theta。")

if not any(np.isclose(DEFAULT_Q_HARD, x) for x in Q_HARD_VALUES):
    raise RuntimeError("Q_HARD_VALUES 必须包含当前正式模型的默认 q_hard。")

METRICS = ["ACC", "PRE", "RE", "FPR", "F1"]
SUMMARY_METRICS = METRICS + [
    "hard_fraction",
    "easy_fraction",
    "branch_disagreement_fraction",
    "routed_vs_raw_changed_fraction",
    "routed_vs_fg_changed_fraction",
]

# 从预处理模块读取全部14个数据集的正式键名和顺序。
ALL_DATASETS = [item[0] for item in DATASETS]

# 这些固定参数在敏感性分析中不变。
FIXED_FEATURE_SELECT_K = int(FIXED_FG_PARAMS["feature_select_k"])
FIXED_CONCAT_ORIGINAL = bool(FIXED_FG_PARAMS["concat_original"])


# ============================================================
# 2. 通用文件与缓存工具
# ============================================================

def sha256_file(path: Path) -> str:
    """计算文件SHA256，记录输入数据和代码版本。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_fingerprint(data: dict) -> str:
    """生成稳定配置指纹；不包含运行时间等易变字段。"""
    stable = {
        key: value
        for key, value in data.items()
        if key not in {"created_utc", "fingerprint"}
    }
    payload = json.dumps(
        stable,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json_save(data: dict, path: Path) -> None:
    """先写临时文件，再替换目标文件，降低中断造成的损坏风险。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(temp_path, path)


def atomic_joblib_save(data: Any, path: Path) -> None:
    """原子保存缓存文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(data, temp_path, compress=3)
    os.replace(temp_path, path)


def atomic_csv_save(frame: pd.DataFrame, path: Path) -> None:
    """原子保存CSV，避免中途停止留下半张表。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp_path, index=False, encoding="utf-8-sig")
    os.replace(temp_path, path)


def load_csv(path: Path) -> pd.DataFrame:
    """文件不存在时返回空表。"""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_valid_cache(path: Path, fingerprint: str):
    """读取缓存；损坏或配置指纹不一致时返回None并重新计算。"""
    if not path.exists():
        return None
    try:
        cache = joblib.load(path)
    except Exception:
        return None
    if not isinstance(cache, dict):
        return None
    if cache.get("fingerprint") != fingerprint:
        return None
    return cache


def upsert_csv(
    path: Path,
    new_frame: pd.DataFrame,
    key_columns: list[str],
) -> None:
    """按指定键更新审计表，避免断点续跑时重复写入。"""
    old = load_csv(path)
    if not old.empty:
        for col in key_columns:
            if col not in old.columns:
                old = pd.DataFrame()
                break

    if not old.empty:
        # 统一字符串键，避免CSV读回后数值类型变化造成匹配失败。
        old_key = old[key_columns].astype(str).agg("|".join, axis=1)
        new_key = new_frame[key_columns].astype(str).agg("|".join, axis=1)
        old = old.loc[~old_key.isin(set(new_key))]

    combined = pd.concat([old, new_frame], ignore_index=True)
    atomic_csv_save(combined, path)


# ============================================================
# 3. 数据与模型检查
# ============================================================

def validate_package(
    package: dict,
    datasets: list[str],
    seeds: list[int],
) -> None:
    """检查14数据集预处理包、外层划分和内层OOF计划。"""
    if not isinstance(package, dict) or "datasets" not in package:
        raise ValueError("预处理文件结构错误：缺少 package['datasets']。")

    available = set(package["datasets"].keys())
    missing = set(datasets) - available
    if missing:
        raise ValueError(f"预处理包缺少数据集：{sorted(missing)}")

    for dataset_name in datasets:
        entry = package["datasets"][dataset_name]
        if "X_raw" not in entry or "y" not in entry or "groups" not in entry:
            raise ValueError(f"{dataset_name} 缺少 X_raw/y/groups。")

        for seed in seeds:
            if int(seed) not in entry.get("outer", {}):
                raise ValueError(
                    f"{dataset_name} 缺少 seed={seed} 的外层划分。"
                )

            outer = entry["outer"][int(seed)]
            required = {
                "train_index", "test_index",
                "X_train", "X_test",
                "y_train", "y_test",
                "preprocessor", "inner_plan",
            }
            missing_fields = required - set(outer)
            if missing_fields:
                raise ValueError(
                    f"{dataset_name} seed={seed} 外层结果缺少："
                    f"{sorted(missing_fields)}"
                )

            plan = outer["inner_plan"]
            if (
                int(plan.get("requested_folds", -1)) != OOF_FOLDS
                or int(plan.get("effective_folds", -1)) != OOF_FOLDS
                or int(plan.get("repeats", -1)) != OOF_REPEATS
                or len(plan.get("folds", [])) != OOF_FOLDS * OOF_REPEATS
            ):
                raise ValueError(
                    f"{dataset_name} seed={seed} 的内层计划不是"
                    f"{OOF_FOLDS}折×{OOF_REPEATS}次。"
                )


def build_discrete_feature_mask(preprocessor_state, n_features: int):
    """
    按预处理器输出特征名构造离散特征掩码。
    num__开头为连续数值特征，cat__开头为One-Hot离散特征。
    该掩码只用于最终FG分支，原始AdaBoost和OOF计算不使用它。
    """
    if not isinstance(preprocessor_state, dict):
        raise TypeError("外层预处理状态必须为字典。")

    feature_names = preprocessor_state.get("output_feature_names")
    if feature_names is None:
        raise KeyError("外层预处理状态缺少 output_feature_names。")

    feature_names = [str(name) for name in feature_names]
    if len(feature_names) != int(n_features):
        raise ValueError(
            "预处理输出特征名数量与矩阵列数不一致："
            f"{len(feature_names)} != {n_features}"
        )

    unknown = [
        name for name in feature_names
        if not name.startswith(("num__", "cat__"))
    ]
    if unknown:
        raise ValueError(
            f"存在无法识别的特征类型前缀：{unknown[:10]}"
        )

    mask = np.asarray(
        [name.startswith("cat__") for name in feature_names],
        dtype=bool,
    )
    if mask.ndim != 1 or len(mask) != n_features:
        raise RuntimeError("离散特征掩码维度异常。")
    return mask


def validate_pair_arrays(dataset_name, seed, outer):
    """检查外层训练/测试矩阵和标签。"""
    X_train = np.asarray(outer["X_train"], dtype=np.float32)
    X_test = np.asarray(outer["X_test"], dtype=np.float32)
    y_train = np.asarray(outer["y_train"], dtype=int).ravel()
    y_test = np.asarray(outer["y_test"], dtype=int).ravel()

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError(f"{dataset_name} seed={seed}: X必须是二维矩阵。")
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(f"{dataset_name} seed={seed}: 训练/测试特征维数不一致。")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError(f"{dataset_name} seed={seed}: X/y样本数不一致。")
    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError(f"{dataset_name} seed={seed}: X_train/X_test存在NaN或Inf。")
    if set(np.unique(y_train)) != {0, 1}:
        raise ValueError(f"{dataset_name} seed={seed}: 训练集不包含完整二分类标签。")
    if set(np.unique(y_test)) != {0, 1}:
        raise ValueError(f"{dataset_name} seed={seed}: 测试集不包含完整二分类标签。")

    return X_train, X_test, y_train, y_test


# ============================================================
# 4. 计算一次OOF置信度与原始AdaBoost结果
# ============================================================

def compute_base_cache(
    dataset_name: str,
    entry: dict,
    seed: int,
    fingerprint: str,
) -> dict:
    """
    每个dataset-seed只执行一次：
      1. 复用预处理文件中的15折索引；
      2. 每折重新拟合预处理器（由iter_inner_preprocessed完成）；
      3. 训练15个原始AdaBoost折模型并聚合OOF置信度；
      4. 在完整外层训练集训练一次原始AdaBoost；
      5. 保存测试集原始预测和置信度。

    该部分与t、theta、q_hard无关，因此可被三组扫描共同复用。
    """
    outer = entry["outer"][int(seed)]
    X_train, X_test, y_train, y_test = validate_pair_arrays(
        dataset_name, seed, outer
    )

    train_index = np.asarray(outer["train_index"], dtype=int)
    raw_to_local = {
        int(raw_index): local_index
        for local_index, raw_index in enumerate(train_index)
    }

    # 使用原预处理模块的函数逐折重新拟合预处理器。
    # 不直接对outer['X_train']再次切分，避免内层预处理信息泄露。
    fold_data_list = list(iter_inner_preprocessed(entry, int(seed)))
    if len(fold_data_list) != OOF_FOLDS * OOF_REPEATS:
        raise RuntimeError(
            f"{dataset_name} seed={seed}: 实际生成{len(fold_data_list)}折，"
            f"预期{OOF_FOLDS * OOF_REPEATS}折。"
        )

    fold_data_list.sort(
        key=lambda item: (int(item["repeat"]), int(item["fold"]))
    )

    oof_sum = np.zeros(len(y_train), dtype=float)
    oof_count = np.zeros(len(y_train), dtype=np.int16)
    oof_fit_seconds = 0.0
    fold_audit = []

    for fold_data in fold_data_list:
        repeat_id = int(fold_data["repeat"])
        fold_id = int(fold_data["fold"])
        split_seed = int(fold_data["split_seed"])

        valid_raw_index = np.asarray(
            fold_data["valid_index"], dtype=int
        )
        try:
            valid_local_index = np.asarray(
                [raw_to_local[int(index)] for index in valid_raw_index],
                dtype=int,
            )
        except KeyError as exc:
            raise RuntimeError(
                f"{dataset_name} seed={seed}: OOF验证索引不属于外层训练集。"
            ) from exc

        if (
            len(valid_local_index) != len(fold_data["X_valid"])
            or len(np.unique(valid_local_index)) != len(valid_local_index)
        ):
            raise RuntimeError("OOF验证索引长度不一致或存在重复。")

        y_fold_train = np.asarray(fold_data["y_train"], dtype=int)
        y_fold_valid = np.asarray(fold_data["y_valid"], dtype=int)
        if set(np.unique(y_fold_train)) != {0, 1}:
            raise ValueError("OOF子训练折未同时包含两个类别。")
        if set(np.unique(y_fold_valid)) != {0, 1}:
            raise ValueError("OOF验证折未同时包含两个类别。")

        # 与正式SampleRouted模型完全一致：fold_seed=split_seed+fold_id。
        fold_seed = split_seed + fold_id
        fold_model = make_raw_adaboost(fold_seed)

        start = perf_counter()
        fold_model.fit(
            np.asarray(fold_data["X_train"], dtype=np.float32),
            y_fold_train,
        )
        confidence = normalized_absolute_margin(
            fold_model,
            np.asarray(fold_data["X_valid"], dtype=np.float32),
        )
        elapsed = perf_counter() - start
        oof_fit_seconds += elapsed

        if len(confidence) != len(valid_local_index):
            raise RuntimeError("OOF置信度数量与验证样本数量不一致。")
        if not np.isfinite(confidence).all():
            raise RuntimeError("OOF置信度出现NaN/Inf。")

        oof_sum[valid_local_index] += confidence
        oof_count[valid_local_index] += 1

        fold_audit.append({
            "repeat": repeat_id,
            "fold": fold_id,
            "split_seed": split_seed,
            "model_seed": fold_seed,
            "n_train": int(len(y_fold_train)),
            "n_valid": int(len(y_fold_valid)),
            "confidence_mean": float(np.mean(confidence)),
            "confidence_std": float(np.std(confidence)),
            "confidence_min": float(np.min(confidence)),
            "confidence_max": float(np.max(confidence)),
            "fit_seconds": float(elapsed),
        })

    if not np.all(oof_count == OOF_REPEATS):
        bad = np.flatnonzero(oof_count != OOF_REPEATS)[:20].tolist()
        raise RuntimeError(
            "OOF覆盖次数错误；每个训练样本必须恰好获得3个折外置信度。"
            f"异常位置：{bad}"
        )

    oof_confidence = oof_sum / oof_count
    if not np.isfinite(oof_confidence).all():
        raise RuntimeError("聚合后的OOF置信度出现NaN/Inf。")

    # 完整外层训练集上的原始AdaBoost，仅训练一次。
    raw_model = make_raw_adaboost(int(seed))
    start = perf_counter()
    raw_model.fit(X_train, y_train)
    raw_fit_seconds = perf_counter() - start

    start = perf_counter()
    raw_test_prediction = raw_model.predict(X_test).astype(int)
    raw_test_confidence = normalized_absolute_margin(raw_model, X_test)
    raw_predict_seconds = perf_counter() - start

    discrete_mask = build_discrete_feature_mask(
        outer["preprocessor"], X_train.shape[1]
    )

    return {
        "fingerprint": fingerprint,
        "dataset": dataset_name,
        "seed": int(seed),
        "oof_confidence": oof_confidence,
        "oof_count": oof_count,
        "oof_fit_seconds": float(oof_fit_seconds),
        "oof_fold_audit": fold_audit,
        "raw_test_prediction": raw_test_prediction,
        "raw_test_confidence": raw_test_confidence,
        "raw_fit_seconds": float(raw_fit_seconds),
        "raw_predict_seconds": float(raw_predict_seconds),
        "y_test": y_test,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_features": int(X_train.shape[1]),
        "n_discrete_features": int(discrete_mask.sum()),
        "n_continuous_features": int((~discrete_mask).sum()),
        "oof_confidence_mean": float(np.mean(oof_confidence)),
        "oof_confidence_std": float(np.std(oof_confidence)),
        "oof_confidence_min": float(np.min(oof_confidence)),
        "oof_confidence_max": float(np.max(oof_confidence)),
    }


# ============================================================
# 5. 构造不同t、theta下的FG-AdaBoost
# ============================================================

def make_fg_model(
    seed: int,
    discrete_feature_mask: np.ndarray,
    t: int,
    theta: float,
):
    """
    按当前sample_routed_adaboost.make_fg_adaboost的参数构造方式，
    仅允许覆盖n_pos_refs、n_neg_refs和theta。

    其余参数完全沿用正式模型：
      feature_select_k=20；
      concat_original=True；
      boundary参考样本选择；
      原AdaBoost后端及弱分类器参数不变；
      训练样本自身参考关系排除逻辑不变。
    """
    p = FIXED_ADABOOST_PARAMS
    g = FIXED_FG_PARAMS

    return SelfRelationExcludedFGAdaBoostClassifier(
        n_pos_refs=int(t),
        n_neg_refs=int(t),
        theta=float(theta),
        feature_select_k=int(g["feature_select_k"]),
        discrete_feature_mask=np.asarray(
            discrete_feature_mask, dtype=bool
        ),
        concat_original=bool(g["concat_original"]),
        n_estimators=int(p["n_estimators"]),
        learning_rate=float(p["learning_rate"]),
        max_depth=None,
        base_max_depth=p["max_depth"],
        base_min_samples_leaf=p["min_samples_leaf"],
        base_min_samples_split=p["min_samples_split"],
        base_criterion=p["criterion"],
        random_state=int(seed),
    )


def unique_fg_parameter_pairs():
    """
    单因素扫描只需训练10种唯一FG配置：
      t扫描：5种(t, theta_default)；
      theta扫描：6种(t_default, theta)，其中默认配置重复一次；
      合计5+6-1=10种。
    """
    pairs = []
    seen = set()

    for t in T_VALUES:
        key = (int(t), round(DEFAULT_THETA, 8))
        if key not in seen:
            pairs.append((int(t), float(DEFAULT_THETA)))
            seen.add(key)

    for theta in THETA_VALUES:
        key = (DEFAULT_T, round(float(theta), 8))
        if key not in seen:
            pairs.append((DEFAULT_T, float(theta)))
            seen.add(key)

    return pairs


def theta_token(theta: float) -> str:
    """生成适合文件名的theta字符串。"""
    return f"{float(theta):.3f}".replace(".", "p")


def fg_cache_path(pair_cache_dir: Path, t: int, theta: float) -> Path:
    return pair_cache_dir / (
        f"fg_t{int(t)}_theta{theta_token(theta)}.joblib"
    )


def fit_or_load_fg_prediction(
    dataset_name: str,
    entry: dict,
    seed: int,
    t: int,
    theta: float,
    pair_cache_dir: Path,
    fingerprint: str,
):
    """训练或读取一组(t,theta)对应的FG模型测试集预测。"""
    cache_path = fg_cache_path(pair_cache_dir, t, theta)
    cache = load_valid_cache(cache_path, fingerprint)

    outer = entry["outer"][int(seed)]
    X_train, X_test, y_train, _ = validate_pair_arrays(
        dataset_name, seed, outer
    )
    discrete_mask = build_discrete_feature_mask(
        outer["preprocessor"], X_train.shape[1]
    )

    if cache is not None:
        prediction = np.asarray(
            cache.get("fg_test_prediction"), dtype=int
        )
        if prediction.shape == (len(X_test),):
            return cache

    fg_model = make_fg_model(
        seed=seed,
        discrete_feature_mask=discrete_mask,
        t=t,
        theta=theta,
    )

    start = perf_counter()
    fg_model.fit(X_train, y_train)
    fg_fit_seconds = perf_counter() - start

    start = perf_counter()
    fg_prediction = fg_model.predict(X_test).astype(int)
    fg_predict_seconds = perf_counter() - start

    if fg_prediction.shape != (len(X_test),):
        raise RuntimeError("FG模型预测结果长度与测试集不一致。")
    if not set(np.unique(fg_prediction)).issubset({0, 1}):
        raise RuntimeError("FG模型预测标签不属于{0,1}。")

    stats = getattr(fg_model, "stats_", {})
    transformer_stats = stats.get("transformer_stats", {})

    cache = {
        "fingerprint": fingerprint,
        "dataset": dataset_name,
        "seed": int(seed),
        "t": int(t),
        "theta": float(theta),
        "fg_test_prediction": fg_prediction,
        "fg_fit_seconds": float(fg_fit_seconds),
        "fg_predict_seconds": float(fg_predict_seconds),
        "fg_constant_prediction": bool(
            len(np.unique(fg_prediction)) == 1
        ),
        "n_pos_refs_fitted": int(
            transformer_stats["n_pos_refs"]
        ),
        "n_neg_refs_fitted": int(
            transformer_stats["n_neg_refs"]
        ),
        "n_features_selected": int(
            transformer_stats["n_features_selected"]
        ),
        "n_features_after_granulation": int(
            stats["n_features_after_granulation"]
        ),
        "self_relation_excluded_count": int(
            stats["self_relation_excluded_count"]
        ),
    }

    atomic_joblib_save(cache, cache_path)
    return cache


# ============================================================
# 6. 指标计算与样本分流
# ============================================================

def metric_values(y_true, y_pred) -> dict:
    """按当前主实验定义计算ACC、PRE、RE、FPR、F1。"""
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError("真实标签与预测标签长度不一致。")
    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("评价要求真实标签同时包含0和1。")
    if not set(np.unique(y_pred)).issubset({0, 1}):
        raise ValueError("预测标签必须属于{0,1}。")

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    n = len(y_true)

    return {
        "ACC": float((tp + tn) / n),
        "PRE": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "RE": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "FPR": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "F1": float(2 * tp / (2 * tp + fp + fn))
        if (2 * tp + fp + fn) else 0.0,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "predicted_positive_count": int(tp + fp),
        "constant_prediction": bool(len(np.unique(y_pred)) == 1),
    }


def route_predictions(
    base_cache: dict,
    fg_cache: dict,
    q_hard: float,
):
    """
    按当前正式SR规则进行样本级预测：
      1. 以训练集mean OOF confidence的q分位数作为阈值；
      2. 测试置信度 > 阈值：使用原始AdaBoost；
      3. 测试置信度 <= 阈值：使用FG-AdaBoost。
    q_hard是OOF阈值分位数，不等于测试集实际hard_fraction。
    """
    oof_confidence = np.asarray(
        base_cache["oof_confidence"], dtype=float
    )
    raw_confidence = np.asarray(
        base_cache["raw_test_confidence"], dtype=float
    )
    raw_prediction = np.asarray(
        base_cache["raw_test_prediction"], dtype=int
    )
    fg_prediction = np.asarray(
        fg_cache["fg_test_prediction"], dtype=int
    )
    y_test = np.asarray(base_cache["y_test"], dtype=int)

    if not 0.0 <= float(q_hard) <= 1.0:
        raise ValueError("q_hard必须位于[0,1]。")

    # 与正式模型一致，使用np.quantile默认线性分位数定义。
    threshold = float(np.quantile(oof_confidence, float(q_hard)))

    # 与正式模型一致：置信度严格大于阈值才进入原始分支。
    easy_mask = raw_confidence > threshold
    hard_mask = ~easy_mask

    prediction = raw_prediction.copy()
    prediction[hard_mask] = fg_prediction[hard_mask]

    if len(prediction) != len(y_test):
        raise RuntimeError("SR合并预测长度与测试集不一致。")

    metrics = metric_values(y_test, prediction)

    return {
        "prediction": prediction,
        "threshold": threshold,
        "easy_count": int(easy_mask.sum()),
        "hard_count": int(hard_mask.sum()),
        "easy_fraction": float(easy_mask.mean()),
        "hard_fraction": float(hard_mask.mean()),
        "metrics": metrics,
    }


# ============================================================
# 7. 生成单因素敏感性结果
# ============================================================

def make_result_row(
    dataset_name: str,
    seed: int,
    sweep: str,
    parameter_value: float,
    t: int,
    theta: float,
    q_hard: float,
    base_cache: dict,
    fg_cache: dict,
) -> dict:
    """生成一个dataset-seed-参数值的结果记录。"""
    start = perf_counter()
    routed = route_predictions(
        base_cache=base_cache,
        fg_cache=fg_cache,
        q_hard=q_hard,
    )
    routing_seconds = perf_counter() - start

    metrics = routed["metrics"]
    is_default = (
        int(t) == DEFAULT_T
        and np.isclose(float(theta), DEFAULT_THETA)
        and np.isclose(float(q_hard), DEFAULT_Q_HARD)
    )

    # ========================================================
    # 三个预测差异诊断指标
    # ========================================================

    # 获取两个基础模型及SR最终预测
    raw_prediction = np.asarray(
        base_cache["raw_test_prediction"], dtype=int
    )

    fg_prediction = np.asarray(
        fg_cache["fg_test_prediction"], dtype=int
    )

    routed_prediction = np.asarray(
        routed["prediction"], dtype=int
    )

    # 检查三个预测数组长度一致
    if not (
            raw_prediction.shape
            == fg_prediction.shape
            == routed_prediction.shape
    ):
        raise RuntimeError("三个模型的测试集预测长度不一致")

    # 1. 原始AdaBoost与FG-AdaBoost预测不一致的样本数
    branch_disagreement_count = int(
        np.count_nonzero(raw_prediction != fg_prediction)
    )

    # 2. SR最终预测相对于原始AdaBoost发生变化的样本数
    routed_vs_raw_changed = int(
        np.count_nonzero(routed_prediction != raw_prediction)
    )

    # 3. SR最终预测相对于FG-AdaBoost发生变化的样本数
    routed_vs_fg_changed = int(
        np.count_nonzero(routed_prediction != fg_prediction)
    )

    # 理论一致性检查：SR每个样本只能采用两个分支之一的预测
    if (
            routed_vs_raw_changed + routed_vs_fg_changed
            != branch_disagreement_count
    ):
        raise RuntimeError("SR预测差异诊断未通过一致性检查")

    return {
        "dataset": dataset_name,
        "seed": int(seed),
        "sweep": sweep,
        "parameter_name": sweep,
        "parameter_value": float(parameter_value),
        "t": int(t),
        "n_pos_refs": int(t),
        "n_neg_refs": int(t),
        "theta": float(theta),
        "q_hard": float(q_hard),
        "is_default_configuration": bool(is_default),
        "oof_threshold": float(routed["threshold"]),
        "test_easy_count": int(routed["easy_count"]),
        "test_hard_count": int(routed["hard_count"]),
        "easy_fraction": float(routed["easy_fraction"]),
        "hard_fraction": float(routed["hard_fraction"]),
        # 三个预测差异诊断指标
        "branch_disagreement_count": branch_disagreement_count,
        "routed_vs_raw_changed": routed_vs_raw_changed,
        "routed_vs_fg_changed": routed_vs_fg_changed,
        "branch_disagreement_fraction": float(
            branch_disagreement_count / base_cache["n_test"]
        ),
        "routed_vs_raw_changed_fraction": float(
            routed_vs_raw_changed / base_cache["n_test"]
        ),
        "routed_vs_fg_changed_fraction": float(
            routed_vs_fg_changed / base_cache["n_test"]
        ),
        "n_train": int(base_cache["n_train"]),
        "n_test": int(base_cache["n_test"]),
        "n_features": int(base_cache["n_features"]),
        "n_discrete_features": int(base_cache["n_discrete_features"]),
        "n_continuous_features": int(base_cache["n_continuous_features"]),
        "oof_fit_seconds": float(base_cache["oof_fit_seconds"]),
        "raw_fit_seconds": float(base_cache["raw_fit_seconds"]),
        "fg_fit_seconds": float(fg_cache["fg_fit_seconds"]),
        "raw_predict_seconds": float(base_cache["raw_predict_seconds"]),
        "fg_predict_seconds": float(fg_cache["fg_predict_seconds"]),
        "routing_seconds": float(routing_seconds),
        "total_fit_seconds": float(
            base_cache["oof_fit_seconds"]
            + base_cache["raw_fit_seconds"]
            + fg_cache["fg_fit_seconds"]
        ),
        "fg_model_cache_key": (
            f"t{int(t)}_theta{theta_token(theta)}"
        ),
        "raw_constant_prediction": bool(
            len(np.unique(base_cache["raw_test_prediction"])) == 1
        ),
        "fg_constant_prediction": bool(
            fg_cache["fg_constant_prediction"]
        ),
        **metrics,
    }


def build_pair_result_rows(
    dataset_name: str,
    seed: int,
    base_cache: dict,
    fg_caches: dict,
) -> pd.DataFrame:
    """组合三组单因素扫描结果；默认配置在三组中均保留作为参照。"""
    rows = []

    # A. 参考样本数t：固定theta和q_hard为当前正式默认值。
    for t in T_VALUES:
        theta = DEFAULT_THETA
        q_hard = DEFAULT_Q_HARD
        fg = fg_caches[(int(t), round(theta, 8))]
        rows.append(
            make_result_row(
                dataset_name, seed,
                sweep="t",
                parameter_value=float(t),
                t=int(t),
                theta=theta,
                q_hard=q_hard,
                base_cache=base_cache,
                fg_cache=fg,
            )
        )

    # B. 模糊隶属度参数theta：固定t和q_hard为当前正式默认值。
    for theta in THETA_VALUES:
        t = DEFAULT_T
        q_hard = DEFAULT_Q_HARD
        fg = fg_caches[(t, round(float(theta), 8))]
        rows.append(
            make_result_row(
                dataset_name, seed,
                sweep="theta",
                parameter_value=float(theta),
                t=t,
                theta=float(theta),
                q_hard=q_hard,
                base_cache=base_cache,
                fg_cache=fg,
            )
        )

    # C. 困难样本分位数q_hard：固定t和theta为当前正式默认值。
    default_fg = fg_caches[
        (DEFAULT_T, round(DEFAULT_THETA, 8))
    ]
    for q_hard in Q_HARD_VALUES:
        rows.append(
            make_result_row(
                dataset_name, seed,
                sweep="q_hard",
                parameter_value=float(q_hard),
                t=DEFAULT_T,
                theta=DEFAULT_THETA,
                q_hard=float(q_hard),
                base_cache=base_cache,
                fg_cache=default_fg,
            )
        )

    frame = pd.DataFrame(rows)
    expected_rows = (
        len(T_VALUES) + len(THETA_VALUES) + len(Q_HARD_VALUES)
    )
    if len(frame) != expected_rows:
        raise RuntimeError(
            f"敏感性结果行数错误：{len(frame)} != {expected_rows}"
        )
    return frame


# ============================================================
# 8. 结果完整性检查与汇总
# ============================================================

def expected_sweep_keys():
    expected = set()
    for value in T_VALUES:
        expected.add(("t", round(float(value), 8)))
    for value in THETA_VALUES:
        expected.add(("theta", round(float(value), 8)))
    for value in Q_HARD_VALUES:
        expected.add(("q_hard", round(float(value), 8)))
    return expected


def is_pair_complete(frame: pd.DataFrame, dataset_name: str, seed: int) -> bool:
    """检查一个 dataset-seed 的三组扫描结果及分流诊断字段是否完整。"""
    if frame.empty:
        return False

    # 先检查结果表的基本字段，兼容旧版本或不完整的CSV。
    identity_columns = {"dataset", "seed", "sweep", "parameter_value"}
    if not identity_columns.issubset(frame.columns):
        return False

    group = frame[
        (frame["dataset"].astype(str) == str(dataset_name))
        & (pd.to_numeric(frame["seed"], errors="coerce") == int(seed))
    ]

    if len(group) != len(expected_sweep_keys()):
        return False

    if group.duplicated(subset=["sweep", "parameter_value"]).any():
        return False

    # 参数值必须可转换为有限数值，避免损坏CSV导致完整性检查异常退出。
    parameter_values = pd.to_numeric(
        group["parameter_value"], errors="coerce"
    )
    if parameter_values.isna().any() or not np.isfinite(
        parameter_values.to_numpy(dtype=float)
    ).all():
        return False

    seen = {
        (str(sweep), round(float(value), 8))
        for sweep, value in zip(group["sweep"], parameter_values)
    }
    if seen != expected_sweep_keys():
        return False

    # 六个分流诊断字段必须全部存在。
    diagnostic_columns = [
        "branch_disagreement_count",
        "routed_vs_raw_changed",
        "routed_vs_fg_changed",
        "branch_disagreement_fraction",
        "routed_vs_raw_changed_fraction",
        "routed_vs_fg_changed_fraction",
    ]

    # 汇总指标和测试集样本数也必须存在，否则不能视为完整结果。
    required_columns = (
        identity_columns
        | set(SUMMARY_METRICS)
        | set(diagnostic_columns)
        | {"n_test"}
    )
    if not required_columns.issubset(group.columns):
        return False

    # 检查六个诊断字段、汇总指标和测试集样本数是否均为有效数值。
    numeric_columns = list(
        dict.fromkeys(
            diagnostic_columns + list(SUMMARY_METRICS) + ["n_test"]
        )
    )
    numeric_values = group[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    if numeric_values.isna().any().any():
        return False

    numeric_array = numeric_values.to_numpy(dtype=float)
    if not np.isfinite(numeric_array).all():
        return False

    # 测试集样本数必须为正数，且同一 dataset-seed 的各行应一致。
    n_test_values = numeric_values["n_test"].to_numpy(dtype=float)
    if np.any(n_test_values <= 0) or not np.all(n_test_values == n_test_values[0]):
        return False
    n_test = float(n_test_values[0])

    # count字段必须是非负整数，fraction字段必须位于[0, 1]。
    count_columns = [
        "branch_disagreement_count",
        "routed_vs_raw_changed",
        "routed_vs_fg_changed",
    ]
    fraction_columns = [
        "branch_disagreement_fraction",
        "routed_vs_raw_changed_fraction",
        "routed_vs_fg_changed_fraction",
    ]

    count_values = numeric_values[count_columns].to_numpy(dtype=float)
    fraction_values = numeric_values[fraction_columns].to_numpy(dtype=float)

    if np.any(count_values < 0) or not np.allclose(
        count_values, np.round(count_values), rtol=0.0, atol=1e-9
    ):
        return False

    if np.any(fraction_values < -1e-12) or np.any(fraction_values > 1.0 + 1e-12):
        return False

    # SR每个样本只采用原始分支或FG分支之一，两个改变数之和应等于
    # 两个基础分类器之间的预测分歧数。
    if not np.allclose(
        numeric_values["branch_disagreement_count"].to_numpy(dtype=float),
        (
            numeric_values["routed_vs_raw_changed"]
            + numeric_values["routed_vs_fg_changed"]
        ).to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-9,
    ):
        return False

    # fraction应由对应count除以测试集样本数得到。
    for count_column, fraction_column in zip(count_columns, fraction_columns):
        expected_fraction = (
            numeric_values[count_column].to_numpy(dtype=float) / n_test
        )
        observed_fraction = numeric_values[fraction_column].to_numpy(dtype=float)
        if not np.allclose(
            observed_fraction,
            expected_fraction,
            rtol=1e-9,
            atol=1e-12,
        ):
            return False

    # 额外检查易样本与困难样本的实际分流比例之和为1。
    if not np.allclose(
        numeric_values["easy_fraction"].to_numpy(dtype=float)
        + numeric_values["hard_fraction"].to_numpy(dtype=float),
        1.0,
        rtol=0.0,
        atol=1e-9,
    ):
        return False

    return True

def write_summaries(results_path: Path, summary_dir: Path) -> None:
    """生成数据集级均值、跨数据集宏平均和参数敏感性曲线。"""
    frame = load_csv(results_path)
    if frame.empty:
        print("没有完整结果，跳过汇总。", flush=True)
        return

    # 检查指标列是否完整。
    required = {
        "dataset", "seed", "sweep", "parameter_value",
        *SUMMARY_METRICS,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"结果表缺少汇总字段：{sorted(missing)}")

    for col in SUMMARY_METRICS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    # 第一步：每个数据集、每个参数值，先对随机种子求均值和标准差。
    grouped = frame.groupby(
        ["dataset", "sweep", "parameter_value"],
        dropna=False,
    )[SUMMARY_METRICS].agg(["mean", "std"])

    grouped.columns = [
        f"{metric}_{stat}"
        for metric, stat in grouped.columns
    ]
    dataset_summary = grouped.reset_index()
    atomic_csv_save(
        dataset_summary,
        summary_dir / "dataset_summary.csv",
    )

    # 第二步：先得到每个数据集的种子均值，再对数据集等权宏平均。
    aggregation = {}
    for metric in SUMMARY_METRICS:
        aggregation[f"{metric}_macro_mean"] = (
            f"{metric}_mean", "mean"
        )
        aggregation[f"{metric}_between_dataset_sd"] = (
            f"{metric}_mean", "std"
        )

    macro_summary = (
        dataset_summary
        .groupby(["sweep", "parameter_value"], as_index=False)
        .agg(**aggregation)
        .sort_values(["sweep", "parameter_value"])
    )
    atomic_csv_save(
        macro_summary,
        summary_dir / "macro_summary.csv",
    )

    # 第三步：另保存全部dataset-seed层面的直接均值，便于核查。
    pair_summary = (
        frame.groupby(["sweep", "parameter_value"], as_index=False)
        [SUMMARY_METRICS]
        .mean()
    )
    atomic_csv_save(
        pair_summary,
        summary_dir / "pair_weighted_summary.csv",
    )

    make_sensitivity_plots(macro_summary, summary_dir)


def make_sensitivity_plots(
    macro_summary: pd.DataFrame,
    summary_dir: Path,
) -> None:
    """绘制t、theta、q_hard三张ACC/F1敏感性曲线及实际分流比例图。"""
    if plt is None:
        print(
            "未安装matplotlib，CSV已生成但跳过PNG绘图。"
            "如需绘图，请在当前环境安装matplotlib。",
            flush=True,
        )
        return

    plot_specs = [
        ("t", "Reference sample number t", DEFAULT_T, "sensitivity_t.png"),
        ("theta", "Fuzzy membership parameter theta", DEFAULT_THETA, "sensitivity_theta.png"),
        ("q_hard", "OOF hard-sample quantile q_hard", DEFAULT_Q_HARD, "sensitivity_q_hard.png"),
    ]

    for sweep, xlabel, default_value, filename in plot_specs:
        sub = macro_summary[
            macro_summary["sweep"].astype(str) == sweep
        ].sort_values("parameter_value")

        if sub.empty:
            continue

        x = pd.to_numeric(
            sub["parameter_value"], errors="coerce"
        ).to_numpy(dtype=float)

        plt.figure(figsize=(7.2, 4.8))
        plt.plot(
            x,
            sub["ACC_macro_mean"].to_numpy(dtype=float),
            marker="o",
            label="ACC",
        )
        plt.plot(
            x,
            sub["F1_macro_mean"].to_numpy(dtype=float),
            marker="s",
            label="F1",
        )
        plt.axvline(
            float(default_value),
            linestyle="--",
            label=f"Default = {default_value}",
        )
        plt.xlabel(xlabel)
        plt.ylabel("Macro mean")
        plt.title(f"SampleRouted-AdaBoost: {sweep} sensitivity")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            summary_dir / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    # q_hard与测试集实际进入FG分支比例的关系。
    sub = macro_summary[
        macro_summary["sweep"].astype(str) == "q_hard"
    ].sort_values("parameter_value")

    if not sub.empty:
        plt.figure(figsize=(7.2, 4.8))
        plt.plot(
            sub["parameter_value"].to_numpy(dtype=float),
            sub["hard_fraction_macro_mean"].to_numpy(dtype=float),
            marker="o",
            label="Actual hard fraction",
        )
        plt.plot(
            sub["parameter_value"].to_numpy(dtype=float),
            sub["parameter_value"].to_numpy(dtype=float),
            marker="s",
            label="Nominal OOF quantile",
        )
        plt.xlabel("OOF hard-sample quantile q_hard")
        plt.ylabel("Proportion")
        plt.title("OOF quantile vs. actual test routing proportion")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            summary_dir / "q_hard_vs_actual_hard_fraction.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


# ============================================================
# 9. 实验配置、参数解析与主程序
# ============================================================

def build_experiment_config(
    args,
    datasets: list[str],
    seeds: list[int],
) -> dict:
    """记录输入数据、源代码哈希、参数范围和软件环境。"""
    source_names = [
        "run_sensitivity.py",
        "preprocess.py",
        "sample_routed_adaboost.py",
        "self_relation_only.py",
        "fg_adaboost_core.py",
        "fuzzy_granulation_features.py",
    ]

    source_hashes = {}
    for name in source_names:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(
                f"缺少必要源文件：{path}。"
                "请将本程序放在当前SampleRouted项目根目录运行。"
            )
        source_hashes[name] = sha256_file(path)

    if not args.input_joblib.is_file():
        raise FileNotFoundError(
            f"找不到预处理文件：{args.input_joblib}"
        )

    config = {
        "experiment_name": "SampleRouted-AdaBoost-OFAT-Sensitivity-14",
        "design": "one-factor-at-a-time",
        "profile": args.profile,
        "datasets": list(datasets),
        "seeds": [int(x) for x in seeds],
        "input_joblib": str(args.input_joblib.resolve()),
        "input_joblib_sha256": sha256_file(args.input_joblib),
        "preprocess_protocol_version": None,
        "t_values": [int(x) for x in T_VALUES],
        "theta_values": [float(x) for x in THETA_VALUES],
        "q_hard_values": [float(x) for x in Q_HARD_VALUES],
        "default_parameters": {
            "t": int(DEFAULT_T),
            "theta": float(DEFAULT_THETA),
            "q_hard": float(DEFAULT_Q_HARD),
        },
        "fixed_fg_parameters": dict(FIXED_FG_PARAMS),
        "fixed_adaboost_parameters": dict(FIXED_ADABOOST_PARAMS),
        "oof": {
            "folds": int(OOF_FOLDS),
            "repeats": int(OOF_REPEATS),
            "confidence": "abs(decision_function)/sum(abs(estimator_weights))",
            "aggregation": "mean of 3 repeated OOF confidence values per training sample",
            "quantile": "numpy.quantile default linear method",
        },
        "routing": (
            "test confidence > OOF quantile threshold -> raw AdaBoost; "
            "otherwise -> FG-AdaBoost"
        ),
        "fg_unique_configurations_per_pair": len(unique_fg_parameter_pairs()),
        "result_rows_per_dataset_seed": (
            len(T_VALUES) + len(THETA_VALUES) + len(Q_HARD_VALUES)
        ),
        "source_sha256": source_hashes,
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    return config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="14数据集SampleRouted-AdaBoost三参数单因素敏感性分析"
    )
    parser.add_argument(
        "--profile",
        choices=["A", "B"],
        default="A",
        help="A=5个代表性数据集×10种子；B=全部14数据集×3种子。默认A。",
    )
    parser.add_argument(
        "--input-joblib",
        type=Path,
        default=DEFAULT_INPUT_JOBLIB,
        help="14数据集预处理包路径。",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=ALL_DATASETS,
        default=None,
        help="可选：覆盖profile默认数据集。",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="可选：覆盖profile默认随机种子。",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="结果目录；默认results_sensitivity_14_ofat_A/B。",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="在配置完全一致的前提下断点续跑。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查配置并显示实验规模，不开始训练。",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="遇到一个dataset-seed错误时立即停止。",
    )

    args = parser.parse_args(argv)

    if args.datasets is None:
        datasets = (
            PROFILE_A_DATASETS.copy()
            if args.profile == "A"
            else ALL_DATASETS.copy()
        )
    else:
        datasets = args.datasets.copy()

    if args.seeds is None:
        seeds = (
            PROFILE_A_SEEDS.copy()
            if args.profile == "A"
            else PROFILE_B_SEEDS.copy()
        )
    else:
        seeds = args.seeds.copy()

    if len(datasets) != len(set(datasets)):
        parser.error("数据集列表中存在重复项。")
    if len(seeds) != len(set(seeds)):
        parser.error("随机种子列表中存在重复项。")
    if not seeds or min(seeds) < 0:
        parser.error("随机种子必须是非负整数。")

    if args.results_dir is None:
        args.results_dir = ROOT / (
            f"results_sensitivity_14_ofat_{args.profile}"
        )

    args.input_joblib = args.input_joblib.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()

    return args, datasets, seeds


def main(argv=None):
    args, datasets, seeds = parse_args(argv)

    print("=" * 72, flush=True)
    print("SampleRouted-AdaBoost 参数敏感性分析", flush=True)
    print(f"实验设计：单因素敏感性分析（OFAT）", flush=True)
    print(f"Profile：{args.profile}", flush=True)
    print(f"数据集：{datasets}", flush=True)
    print(f"随机种子：{seeds}", flush=True)
    print(f"默认参数：t={DEFAULT_T}, theta={DEFAULT_THETA}, q={DEFAULT_Q_HARD}", flush=True)
    print(f"t扫描：{T_VALUES}", flush=True)
    print(f"theta扫描：{THETA_VALUES}", flush=True)
    print(f"q_hard扫描：{Q_HARD_VALUES}", flush=True)
    print(f"每个dataset-seed结果行数：{len(expected_sweep_keys())}", flush=True)
    print(f"每个dataset-seed唯一FG模型数：{len(unique_fg_parameter_pairs())}", flush=True)
    print(f"结果目录：{args.results_dir}", flush=True)
    print("=" * 72, flush=True)

    if not args.input_joblib.is_file():
        raise FileNotFoundError(
            f"找不到预处理文件：{args.input_joblib}"
        )

    package = joblib.load(args.input_joblib)
    validate_package(package, datasets, seeds)

    config = build_experiment_config(args, datasets, seeds)
    config["preprocess_protocol_version"] = (
        package.get("protocol", {}).get("version")
    )
    fingerprint = json_fingerprint(config)
    config["fingerprint"] = fingerprint

    n_pairs = len(datasets) * len(seeds)
    rows_per_pair = len(expected_sweep_keys())
    total_rows = n_pairs * rows_per_pair
    total_fg_fits = n_pairs * len(unique_fg_parameter_pairs())
    total_oof_fits = n_pairs * OOF_FOLDS * OOF_REPEATS
    total_raw_fits = n_pairs

    print(
        f"预计dataset-seed pair：{n_pairs}\n"
        f"预计结果行数：{total_rows}\n"
        f"预计FG模型拟合次数：{total_fg_fits}\n"
        f"预计OOF原始模型拟合次数：{total_oof_fits}\n"
        f"预计完整原始AdaBoost拟合次数：{total_raw_fits}\n"
        f"预计模型拟合总次数：{total_fg_fits + total_oof_fits + total_raw_fits}",
        flush=True,
    )

    if args.dry_run:
        print("Dry-run完成：数据包和参数配置检查通过，未训练模型。", flush=True)
        return

    results_dir = args.results_dir
    raw_dir = results_dir / "raw"
    summary_dir = results_dir / "summary"
    logs_dir = results_dir / "logs"
    cache_dir = results_dir / "cache"

    for folder in [raw_dir, summary_dir, logs_dir, cache_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    config_path = results_dir / "config.json"
    results_path = raw_dir / "sensitivity_results.csv"

    # 检查实验配置，禁止把不同数据、参数或代码版本的结果混在一起。
    if config_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"结果目录已有config.json：{config_path}\n"
                "如需继续原实验，请增加--resume；"
                "如需新实验，请更换--results-dir。"
            )
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
        if old_config.get("fingerprint") != fingerprint:
            raise RuntimeError(
                "当前配置与已有实验配置不一致，禁止续跑。\n"
                "请使用新的结果目录，避免混合不同实验结果。"
            )
    else:
        if args.resume:
            raise FileNotFoundError(
                "指定了--resume，但结果目录中不存在config.json。"
            )
        if results_path.exists():
            raise FileExistsError(
                "结果CSV已存在但缺少config.json，不能确认实验配置。"
            )
        atomic_json_save(config, config_path)

    results = load_csv(results_path)
    error_rows = []

    # 依次运行每个数据集和随机种子。
    for pair_index, (dataset_name, seed) in enumerate(
        [(d, s) for d in datasets for s in seeds],
        start=1,
    ):
        if is_pair_complete(results, dataset_name, seed):
            print(
                f"[{pair_index}/{n_pairs}] 跳过已完成："
                f"{dataset_name} seed={seed}",
                flush=True,
            )
            continue

        print(
            f"\n[{pair_index}/{n_pairs}] 开始："
            f"{dataset_name} seed={seed}",
            flush=True,
        )

        pair_cache_dir = cache_dir / f"{dataset_name}__seed_{seed}"
        pair_cache_dir.mkdir(parents=True, exist_ok=True)
        base_path = pair_cache_dir / "base_oof_raw_cache.joblib"

        try:
            # 1. OOF置信度和原始模型只计算一次。
            base_cache = load_valid_cache(base_path, fingerprint)
            if base_cache is None:
                print("  计算15折×3次OOF置信度及原始AdaBoost...", flush=True)
                base_cache = compute_base_cache(
                    dataset_name=dataset_name,
                    entry=package["datasets"][dataset_name],
                    seed=seed,
                    fingerprint=fingerprint,
                )
                atomic_joblib_save(base_cache, base_path)
            else:
                print("  复用OOF/原始模型缓存。", flush=True)

            # 保存OOF审计记录。
            oof_audit_row = {
                "dataset": dataset_name,
                "seed": int(seed),
                "n_train": int(base_cache["n_train"]),
                "n_test": int(base_cache["n_test"]),
                "n_features": int(base_cache["n_features"]),
                "n_discrete_features": int(base_cache["n_discrete_features"]),
                "n_continuous_features": int(base_cache["n_continuous_features"]),
                "oof_count_min": int(np.min(base_cache["oof_count"])),
                "oof_count_max": int(np.max(base_cache["oof_count"])),
                "oof_confidence_mean": float(base_cache["oof_confidence_mean"]),
                "oof_confidence_std": float(base_cache["oof_confidence_std"]),
                "oof_confidence_min": float(base_cache["oof_confidence_min"]),
                "oof_confidence_max": float(base_cache["oof_confidence_max"]),
                "oof_fit_seconds": float(base_cache["oof_fit_seconds"]),
                "raw_fit_seconds": float(base_cache["raw_fit_seconds"]),
            }
            for q in Q_HARD_VALUES:
                token = f"{q:.2f}".replace(".", "_")
                oof_audit_row[f"threshold_q_{token}"] = float(
                    np.quantile(base_cache["oof_confidence"], q)
                )

            upsert_csv(
                logs_dir / "oof_pair_audit.csv",
                pd.DataFrame([oof_audit_row]),
                ["dataset", "seed"],
            )

            # 2. 训练/读取10个唯一(t,theta)的FG模型预测。
            fg_caches = {}
            fg_audit_rows = []

            for t, theta in unique_fg_parameter_pairs():
                key = (int(t), round(float(theta), 8))
                fg_cache = fit_or_load_fg_prediction(
                    dataset_name=dataset_name,
                    entry=package["datasets"][dataset_name],
                    seed=seed,
                    t=t,
                    theta=theta,
                    pair_cache_dir=pair_cache_dir,
                    fingerprint=fingerprint,
                )
                fg_caches[key] = fg_cache

                fg_audit_rows.append({
                    "dataset": dataset_name,
                    "seed": int(seed),
                    "t": int(t),
                    "theta": float(theta),
                    "n_pos_refs_fitted": int(fg_cache["n_pos_refs_fitted"]),
                    "n_neg_refs_fitted": int(fg_cache["n_neg_refs_fitted"]),
                    "n_features_selected": int(fg_cache["n_features_selected"]),
                    "n_features_after_granulation": int(
                        fg_cache["n_features_after_granulation"]
                    ),
                    "self_relation_excluded_count": int(
                        fg_cache["self_relation_excluded_count"]
                    ),
                    "fg_constant_prediction": bool(
                        fg_cache["fg_constant_prediction"]
                    ),
                    "fg_fit_seconds": float(fg_cache["fg_fit_seconds"]),
                    "fg_predict_seconds": float(fg_cache["fg_predict_seconds"]),
                })

            upsert_csv(
                logs_dir / "fg_model_audit.csv",
                pd.DataFrame(fg_audit_rows),
                ["dataset", "seed", "t", "theta"],
            )

            # 3. 生成三组单因素扫描结果。
            pair_results = build_pair_result_rows(
                dataset_name=dataset_name,
                seed=seed,
                base_cache=base_cache,
                fg_caches=fg_caches,
            )

            # 当前dataset-seed成功后整体替换写入，避免半组结果被当作完整结果。
            if not results.empty:
                keep = ~(
                    (results["dataset"].astype(str) == str(dataset_name))
                    & (
                        pd.to_numeric(results["seed"], errors="coerce")
                        == int(seed)
                    )
                )
                results = results.loc[keep].copy()

            results = pd.concat(
                [results, pair_results],
                ignore_index=True,
            )
            atomic_csv_save(results, results_path)

            print(
                f"  完成：{len(pair_results)}条参数结果；"
                f"OOF均值={base_cache['oof_confidence_mean']:.4f}；"
                f"默认参数缓存已建立。",
                flush=True,
            )

        except Exception as exc:
            error_rows.append({
                "dataset": dataset_name,
                "seed": int(seed),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc(),
                "time_utc": datetime.now(timezone.utc).isoformat(),
            })
            print(
                f"  失败：{dataset_name} seed={seed}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            if args.fail_fast:
                raise

    # 保存本轮运行错误，不覆盖此前错误记录。
    if error_rows:
        error_path = logs_dir / "errors.csv"
        old_errors = load_csv(error_path)
        all_errors = pd.concat(
            [old_errors, pd.DataFrame(error_rows)],
            ignore_index=True,
        )
        atomic_csv_save(all_errors, error_path)

    # 4. 对已成功完成的结果统一汇总。
    if results_path.exists():
        write_summaries(results_path, summary_dir)

    # 最后检查完成情况。
    final_results = load_csv(results_path)
    completed_pairs = sum(
        is_pair_complete(final_results, d, s)
        for d in datasets
        for s in seeds
    )

    print("\n" + "=" * 72, flush=True)
    print("参数敏感性分析运行结束", flush=True)
    print(f"完整dataset-seed：{completed_pairs}/{n_pairs}", flush=True)
    print(f"结果文件：{results_path}", flush=True)
    print(f"汇总目录：{summary_dir}", flush=True)
    print(f"审计目录：{logs_dir}", flush=True)
    if completed_pairs < n_pairs:
        print(
            "仍有未完成的数据集-种子组合；"
            "修复错误后使用相同参数增加--resume续跑。",
            flush=True,
        )
    else:
        print("所有指定组合均已完成。", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
