"""固定 FG-AdaBoost：只排除参考样本与自身位置之间的关系。"""
from __future__ import annotations
import numpy as np
from sklearn.utils.validation import check_array
from fuzzy_granulation_features import ClassContrastFuzzyGranularTransformer
from fg_adaboost_core import (
    ClassContrastFGAdaBoostClassifier,
    create_adaboost_classifier,
)


class SelfRelationExcludedTransformer(ClassContrastFuzzyGranularTransformer):
    """只对被选为参考样本的训练行排除其自身参考关系。"""

    def fit_transform(self, X, y):
        self.fit(X, y)
        base = np.asarray(self.transform(X)).copy()
        X_array = np.asarray(X, dtype=float)
        if X_array.ndim != 2:
            raise ValueError("Expected two-dimensional X")
        X_sel = X_array[:, self.selected_feature_indices_]
        pos_indices = np.asarray(self.pos_reference_indices_, dtype=int)
        neg_indices = np.asarray(self.neg_reference_indices_, dtype=int)
        if len(np.unique(pos_indices)) != len(pos_indices) or len(np.unique(neg_indices)) != len(neg_indices):
            raise RuntimeError("Repeated reference index; self-exclusion is ambiguous")
        if np.intersect1d(pos_indices, neg_indices).size:
            raise RuntimeError("Positive and negative reference indices overlap")
        if len(pos_indices) <= 1 or len(neg_indices) <= 1:
            raise ValueError("Self-exclusion requires >=2 references for each class")

        selected_rows = sorted(set(pos_indices.tolist() + neg_indices.tolist()))
        changes = []
        for row_id in selected_rows:
            phi_pos = self._membership(X_sel[row_id:row_id + 1], self.pos_reference_samples_)
            phi_neg = self._membership(X_sel[row_id:row_id + 1], self.neg_reference_samples_)
            pos_matches = np.flatnonzero(pos_indices == row_id)
            neg_matches = np.flatnonzero(neg_indices == row_id)
            if len(pos_matches) + len(neg_matches) != 1:
                raise RuntimeError("Every reference row must correspond to exactly one reference position")
            if len(pos_matches):
                phi_pos = np.delete(phi_pos, int(pos_matches[0]), axis=1)
            else:
                phi_neg = np.delete(phi_neg, int(neg_matches[0]), axis=1)

            # 排除自身参考位置后，重新计算全部12维关系特征。
            relation = self._contrast_features(
                phi_pos, phi_neg
            )[0].astype(base.dtype, copy=False)

            # 原始特征 V(x) 保持不变，仅替换全部12维关系特征。
            if self.concat_original:
                old = base[row_id, -12:].copy()
                base[row_id, -12:] = relation
            else:
                old = base[row_id].copy()
                base[row_id] = relation

            changes.append(
                float(np.max(np.abs(relation - old)))
            )

        self.self_relation_excluded_rows_ = np.asarray(selected_rows, dtype=int)
        self.self_relation_excluded_count_ = len(selected_rows)
        self.self_relation_changed_count_ = int(np.sum(np.asarray(changes) > 0.0))
        self.self_relation_max_abs_change_ = max(changes, default=0.0)
        self.training_output_without_self_ = base
        return base


class SelfRelationExcludedFGAdaBoostClassifier(ClassContrastFGAdaBoostClassifier):
    """固定 FG-AdaBoost；训练参考关系自身排除，预测阶段使用完整参考集合。"""

    def fit(self, X, y):
        X_array = check_array(X, accept_sparse=("csr", "csc"), dtype=np.float64)
        y_array = np.asarray(y).ravel().astype(int)
        if X_array.shape[0] != y_array.shape[0] or set(np.unique(y_array)) != {0, 1}:
            raise ValueError("FG requires matching X/y and binary labels {0,1}")
        self.classes_ = np.unique(y_array)
        self.n_features_in_ = X_array.shape[1]
        self.granular_transformer_ = SelfRelationExcludedTransformer(
            n_pos_refs=self.n_pos_refs,
            n_neg_refs=self.n_neg_refs,
            theta=self.theta,
            ref_strategy="boundary",
            feature_select_k=self.feature_select_k,
            discrete_feature_mask=self.discrete_feature_mask,
            concat_original=self.concat_original,
            random_state=self.random_state,
        )
        X_fg = self.granular_transformer_.fit_transform(X_array, y_array)
        effective_depth = self.max_depth if self.max_depth is not None else self.base_max_depth
        self.classifier_ = create_adaboost_classifier(
            max_depth=effective_depth,
            min_samples_leaf=self.base_min_samples_leaf,
            min_samples_split=self.base_min_samples_split,
            criterion=self.base_criterion,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )
        self.classifier_.fit(X_fg, y_array)
        self.stats_ = {
            "model": "FG-AdaBoost-LiHang-only-exclude-self-reference-relation",
            "n_features_original": int(self.n_features_in_),
            "n_features_after_granulation": int(X_fg.shape[1]),
            "transformer_stats": self.granular_transformer_.stats_,
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "base_max_depth": int(effective_depth),
            "base_min_samples_leaf": int(self.base_min_samples_leaf),
            "base_min_samples_split": int(self.base_min_samples_split),
            "base_criterion": self.base_criterion,
            "self_relation_excluded_count": int(self.granular_transformer_.self_relation_excluded_count_),
            "self_relation_changed_count": int(self.granular_transformer_.self_relation_changed_count_),
        }
        return self

    def decision_function(self, X):
        if not hasattr(self, "classifier_"):
            raise RuntimeError("Model must be fitted before decision_function")
        X_fg = self.granular_transformer_.transform(X)
        return self.classifier_.decision_function(X_fg)
