"""SampleRouted-AdaBoost：OOF 置信度估计、双模型独立训练与样本级预测分流。

固定步骤：
1. 原始 AdaBoost 在外层训练集内进行 5 折 x 3 次 OOF 置信度估计；
2. 以 OOF 归一化绝对边际的 25% 分位数确定困难样本阈值；
3. 在完整外层训练集上独立训练原始 AdaBoost 与自身关系排除 FG-AdaBoost；
4. 测试样本由原始 AdaBoost 计算置信度，简单样本交给原始模型，困难样本交给 FG 模型；
5. 按原测试样本顺序合并预测。

本模块不包含自适应输入选择，不比较两个分支的 CV 得分，也不改变 AdaBoost 内部更新。
可选的 discrete_feature_mask 仅传入最终 FG 分支，用于区分连续数值列与 One-Hot 离散列；
OOF 原始 AdaBoost 和最终原始 AdaBoost 均不使用该掩码。
"""
from __future__ import annotations

from time import perf_counter
from typing import Iterable

import numpy as np

from fg_adaboost_core import create_adaboost_classifier
from self_relation_only import SelfRelationExcludedFGAdaBoostClassifier


FIXED_ADABOOST_PARAMS = {
    "n_estimators": 50,
    "learning_rate": 1.0,
    "max_depth": 1,
    "min_samples_leaf": 2,
    "min_samples_split": 5,
    "criterion": "gini",
}

FIXED_FG_PARAMS = {
    "n_pos_refs": 5,
    "n_neg_refs": 5,
    "theta": 0.8,
    "feature_select_k": 20,
    "concat_original": True,
}

OOF_FOLDS = 5
OOF_REPEATS = 3
HARD_SAMPLE_QUANTILE = 0.25


def make_raw_adaboost(seed: int):
    p = FIXED_ADABOOST_PARAMS
    return create_adaboost_classifier(
        max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"],
        min_samples_split=p["min_samples_split"],
        criterion=p["criterion"],
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        random_state=int(seed),
    )


def make_fg_adaboost(
    seed: int,
    discrete_feature_mask=None,
):
    """构造 FG-AdaBoost；离散特征掩码只传入 FG 特征选择模块。"""
    p, g = FIXED_ADABOOST_PARAMS, FIXED_FG_PARAMS

    # 未提供掩码时兼容旧版下游类；提供掩码时，下游类也必须支持该参数。
    extra_kwargs = {}
    if discrete_feature_mask is not None:
        mask = np.asarray(discrete_feature_mask, dtype=bool)
        if mask.ndim != 1:
            raise ValueError("discrete_feature_mask 必须是一维布尔数组")
        extra_kwargs["discrete_feature_mask"] = mask

    return SelfRelationExcludedFGAdaBoostClassifier(
        n_pos_refs=g["n_pos_refs"],
        n_neg_refs=g["n_neg_refs"],
        theta=g["theta"],
        feature_select_k=g["feature_select_k"],
        concat_original=g["concat_original"],
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        max_depth=None,
        base_max_depth=p["max_depth"],
        base_min_samples_leaf=p["min_samples_leaf"],
        base_min_samples_split=p["min_samples_split"],
        base_criterion=p["criterion"],
        random_state=int(seed),
        **extra_kwargs,
    )


def normalized_absolute_margin(model, X) -> np.ndarray:
    """将李航版 AdaBoost 的 |f(x)| 除以 sum(alpha)，得到 [0,1] 置信度。"""
    scores = np.asarray(model.decision_function(X), dtype=float).reshape(-1)
    weights = np.asarray(model.estimator_weights_, dtype=float).reshape(-1)
    if weights.size == 0:
        raise RuntimeError("AdaBoost 没有有效弱分类器，无法计算置信度")
    # 零训练误差时按 alpha->+inf 的分类极限处理，置信度记为 1。
    if np.isinf(weights).any():
        return np.ones(len(scores), dtype=float)
    denominator = float(np.sum(np.abs(weights)))
    if not np.isfinite(denominator) or denominator <= 0:
        raise RuntimeError("AdaBoost 系数和无效，无法归一化边际")
    confidence = np.abs(scores) / denominator
    if not np.isfinite(confidence).all():
        raise RuntimeError("归一化绝对边际出现 NaN/Inf")
    return np.clip(confidence, 0.0, 1.0)


class SampleRoutedAdaBoost:
    """基于原始 AdaBoost OOF 置信度的样本级双分类器分流模型。"""

    def __init__(
        self,
        *,
        random_state=42,
        quantile=HARD_SAMPLE_QUANTILE,
        n_splits=OOF_FOLDS,
        n_repeats=OOF_REPEATS,
    ):
        self.random_state = int(random_state)
        self.quantile = float(quantile)
        self.n_splits = int(n_splits)
        self.n_repeats = int(n_repeats)
        if self.quantile != HARD_SAMPLE_QUANTILE:
            raise ValueError("本实验固定使用 OOF 置信度 25% 分位数阈值")
        if self.n_splits != OOF_FOLDS or self.n_repeats != OOF_REPEATS:
            raise ValueError("本实验固定使用 5 折 x 3 次 OOF")

    def fit(
        self,
        X_train,
        y_train,
        cv_folds: Iterable[dict],
        discrete_feature_mask=None,
    ):
        """训练 SampleRouted；离散掩码仅用于最终 FG 分支，不参与 OOF 原始模型。"""
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=int).ravel()
        if X_train.ndim != 2 or len(X_train) != len(y_train):
            raise ValueError("X_train 必须为二维矩阵且与 y_train 行数一致")
        if set(np.unique(y_train)) != {0, 1}:
            raise ValueError("SampleRouted-AdaBoost 要求二分类标签为 {0,1}")

        # 掩码对应外层预处理后 X_train 的列顺序。
        # True 表示 One-Hot 离散列，False 表示连续数值列。
        if discrete_feature_mask is None:
            self.discrete_feature_mask_ = None
        else:
            mask = np.asarray(discrete_feature_mask, dtype=bool)
            if mask.ndim != 1 or len(mask) != X_train.shape[1]:
                raise ValueError(
                    "离散特征掩码必须是一维数组，且长度必须等于 X_train 的特征数"
                )
            self.discrete_feature_mask_ = mask.copy()

        folds = list(cv_folds)
        if len(folds) != self.n_splits * self.n_repeats:
            raise ValueError(f"OOF 折数应为 {self.n_splits*self.n_repeats}，实际为 {len(folds)}")
        fold_pairs = {(int(f["repeat"]), int(f["fold"])) for f in folds}
        expected_pairs = {(r, k) for r in range(1, self.n_repeats + 1)
                          for k in range(1, self.n_splits + 1)}
        if fold_pairs != expected_pairs:
            raise ValueError("OOF 计划不是完整的 5 折 x 3 次")

        n_train = len(y_train)
        oof_sum = np.zeros(n_train, dtype=float)
        oof_count = np.zeros(n_train, dtype=np.int16)
        oof_records = []
        fold_records = []
        self.oof_fit_seconds_ = 0.0

        for fold_data in sorted(folds, key=lambda f: (int(f["repeat"]), int(f["fold"]))):
            repeat_id = int(fold_data["repeat"])
            fold_id = int(fold_data["fold"])
            valid_local = np.asarray(fold_data["valid_local_index"], dtype=int)
            if valid_local.ndim != 1 or len(valid_local) != len(fold_data["X_valid"]):
                raise ValueError("OOF 验证索引与 X_valid 长度不一致")
            if len(valid_local) == 0 or valid_local.min() < 0 or valid_local.max() >= n_train:
                raise ValueError("OOF 验证索引越界或为空")
            if len(np.unique(valid_local)) != len(valid_local):
                raise ValueError("同一 OOF 折中存在重复验证索引")
            if set(np.unique(fold_data["y_train"])) != {0, 1}:
                raise ValueError("OOF 子训练折必须同时包含两个类别")
            if set(np.unique(fold_data["y_valid"])) != {0, 1}:
                raise ValueError("OOF 验证折必须同时包含两个类别")

            fold_seed = int(fold_data["split_seed"]) + fold_id
            fold_model = make_raw_adaboost(fold_seed)
            start = perf_counter()
            fold_model.fit(fold_data["X_train"], fold_data["y_train"])
            confidence = normalized_absolute_margin(fold_model, fold_data["X_valid"])
            self.oof_fit_seconds_ += perf_counter() - start
            if len(confidence) != len(valid_local):
                raise RuntimeError("OOF 置信度长度不匹配")
            oof_sum[valid_local] += confidence
            oof_count[valid_local] += 1
            fold_records.append({
                "repeat": repeat_id,
                "fold": fold_id,
                "split_seed": int(fold_data["split_seed"]),
                "n_train": int(len(fold_data["y_train"])),
                "n_valid": int(len(fold_data["y_valid"])),
                "confidence_mean": float(np.mean(confidence)),
                "confidence_std": float(np.std(confidence)),
                "confidence_min": float(np.min(confidence)),
                "confidence_max": float(np.max(confidence)),
                "n_estimators_fitted": int(fold_model.n_estimators_fitted_),
                "termination_reason": str(fold_model.termination_reason_),
            })
            for local_idx, value in zip(valid_local, confidence):
                oof_records.append({
                    "train_local_index": int(local_idx),
                    "repeat": repeat_id,
                    "fold": fold_id,
                    "confidence": float(value),
                })

        if not np.all(oof_count == self.n_repeats):
            bad = np.flatnonzero(oof_count != self.n_repeats)[:10].tolist()
            raise RuntimeError(f"每个训练样本应有3个折外置信度；异常位置：{bad}")
        self.oof_confidence_ = oof_sum / oof_count
        if not np.isfinite(self.oof_confidence_).all():
            raise RuntimeError("聚合 OOF 置信度存在 NaN/Inf")
        self.threshold_ = float(np.quantile(self.oof_confidence_, self.quantile))
        self.oof_records_ = oof_records
        self.oof_fold_records_ = fold_records
        self.oof_count_ = oof_count

        # 两个分支均在完整外层训练集上独立训练；不按训练样本难度拆分训练集。
        start = perf_counter()
        self.raw_model_ = make_raw_adaboost(self.random_state)
        self.raw_model_.fit(X_train, y_train)
        self.raw_fit_seconds_ = perf_counter() - start

        start = perf_counter()
        self.fg_model_ = make_fg_adaboost(
            self.random_state,
            discrete_feature_mask=self.discrete_feature_mask_,
        )
        self.fg_model_.fit(X_train, y_train)
        self.fg_fit_seconds_ = perf_counter() - start

        self.X_train_ = X_train.copy()
        self.classes_ = np.asarray([0, 1], dtype=int)
        self.n_features_in_ = int(X_train.shape[1])
        self.n_train_ = int(n_train)
        self.is_fitted_ = True
        return self

    def predict_with_details(self, X):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SampleRoutedAdaBoost 尚未 fit")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("测试特征维数与训练特征不一致")
        confidence = normalized_absolute_margin(self.raw_model_, X)
        # 高于阈值为简单样本；等于阈值归入困难样本。
        easy_mask = confidence > self.threshold_
        hard_mask = ~easy_mask
        prediction = np.empty(len(X), dtype=int)
        if np.any(easy_mask):
            prediction[easy_mask] = self.raw_model_.predict(X[easy_mask]).astype(int)
        if np.any(hard_mask):
            prediction[hard_mask] = self.fg_model_.predict(X[hard_mask]).astype(int)
        details = {
            "confidence": confidence,
            "threshold": self.threshold_,
            "easy_mask": easy_mask,
            "hard_mask": hard_mask,
            "easy_count": int(easy_mask.sum()),
            "hard_count": int(hard_mask.sum()),
        }
        return prediction, details


    def predict_fg_train(self):
        """使用训练阶段已经排除自身关系的 FG 特征预测训练样本。"""
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SampleRoutedAdaBoost 尚未 fit")

        X_fg_train = getattr(
            self.fg_model_.granular_transformer_,
            "training_output_without_self_",
            None,
        )

        if X_fg_train is None:
            raise RuntimeError("未找到排除自身关系后的训练特征")

        X_fg_train = np.asarray(X_fg_train)

        if X_fg_train.ndim != 2 or X_fg_train.shape[0] != self.n_train_:
            raise RuntimeError("FG 训练特征与原训练样本行数不一致")

        return self.fg_model_.classifier_.predict(
            X_fg_train
        ).astype(int)

    def predict_train_with_details(self):
        """训练集诊断预测：使用 OOF 置信度分流及训练阶段 FG 特征。"""
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SampleRoutedAdaBoost 尚未 fit")

        X_train = self.X_train_

        # 训练样本使用折外置信度，避免使用训练内置信度决定难度。
        confidence = np.asarray(self.oof_confidence_, dtype=float)

        if len(confidence) != self.n_train_:
            raise RuntimeError("OOF 置信度与训练样本数量不一致")

        easy_mask = confidence > self.threshold_
        hard_mask = ~easy_mask

        prediction = np.empty(self.n_train_, dtype=int)

        if np.any(easy_mask):
            prediction[easy_mask] = self.raw_model_.predict(
                X_train[easy_mask]
            ).astype(int)

        if np.any(hard_mask):
            fg_train_prediction = self.predict_fg_train()
            prediction[hard_mask] = fg_train_prediction[hard_mask]

        details = {
            "confidence": confidence,
            "threshold": self.threshold_,
            "easy_mask": easy_mask,
            "hard_mask": hard_mask,
            "easy_count": int(easy_mask.sum()),
            "hard_count": int(hard_mask.sum()),
            "confidence_source": "OOF",
            "prediction_scope": "training_diagnostic",
        }

        return prediction, details


    def predict(self, X):
        prediction, _ = self.predict_with_details(X)
        return prediction

    def predict_raw(self, X):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SampleRoutedAdaBoost 尚未 fit")
        return self.raw_model_.predict(np.asarray(X, dtype=np.float32)).astype(int)

    def predict_fg(self, X):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SampleRoutedAdaBoost 尚未 fit")
        return self.fg_model_.predict(np.asarray(X, dtype=np.float32)).astype(int)
