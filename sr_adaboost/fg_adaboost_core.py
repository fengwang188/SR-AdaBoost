"""SampleRouted-AdaBoost 使用的固定 Li-Hang AdaBoost 与固定 FG 分支核心。

本模块只保留分类器后端和固定 FG 分类器，不包含任何输入表示择优流程。
"""
from __future__ import annotations
import numbers
import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, check_X_y, check_array
from fuzzy_granulation_features import ClassContrastFuzzyGranularTransformer

class LiHangAdaBoostClassifier(BaseEstimator, ClassifierMixin):
    """教材离散 AdaBoost；输出原标签，内部统一映射为{-1,+1}。"""

    def __init__(self, estimator=None, *, n_estimators=100, learning_rate=1.0,
                 random_state=42, tie_break="negative", store_weight_history=False):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.tie_break = tie_break
        self.store_weight_history = store_weight_history

    def fit(self, X, y, sample_weight=None):
        if isinstance(self.n_estimators, bool) or not isinstance(self.n_estimators, numbers.Integral) or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer.")
        if not np.isfinite(self.learning_rate) or float(self.learning_rate) != 1.0:
            raise ValueError("Strict Li Hang Algorithm 8.1 requires learning_rate=1.")
        if self.tie_break not in {"negative", "positive"}:
            raise ValueError("tie_break must be negative or positive.")
        X_array, y_array = check_X_y(X, y, accept_sparse=("csr", "csc"), dtype=np.float64)
        self.classes_ = np.unique(y_array)
        if len(self.classes_) != 2:
            raise ValueError("Li Hang Algorithm 8.1 requires exactly two classes.")
        self.n_features_in_ = X_array.shape[1]
        # 对应教材8.1.2节：负类映射为-1，正类映射为+1；预测时恢复原标签。
        signed_y = np.where(y_array == self.classes_[1], 1, -1)
        n_samples = len(y_array)
        if sample_weight is not None:
            supplied = np.asarray(sample_weight, dtype=float)
            if supplied.shape != (n_samples,) or not np.isfinite(supplied).all() or (supplied <= 0).any() or not np.all(supplied == supplied[0]):
                raise ValueError("Textbook initialization is uniform; nonuniform initial weights are not accepted.")
        self.estimator_ = self.estimator if self.estimator is not None else DecisionTreeClassifier(max_depth=1)
        rng = check_random_state(self.random_state)
        self.estimators_, errors, alphas = [], [], []
        self.round_records_ = []
        self.perfect_estimator_ = None
        if hasattr(self, "rejected_round_"):
            del self.rejected_round_
        self.termination_reason_ = "max_rounds_reached"
        # 对应算法8.1步骤(1)：w_1i=1/N。内部log_w表示log(w)，不改变初始化。
        log_w = np.full(n_samples, -np.log(float(n_samples)), dtype=np.float64)
        self.sample_weight_history_ = [np.exp(log_w)] if self.store_weight_history else []
        for round_id in range(int(self.n_estimators)):
            weights = np.exp(log_w)
            # 对应算法8.1步骤(2)(a)：使用D_m进行加权弱学习，不重采样数据。
            weak = clone(self.estimator_)
            weak_params = weak.get_params(deep=False)
            weak_seed = int(rng.randint(np.iinfo(np.int32).max))
            if "random_state" in weak_params:
                weak.set_params(random_state=weak_seed)
            weak.fit(X_array, signed_y, sample_weight=weights)
            signed_pred = np.asarray(weak.predict(X_array))
            if signed_pred.shape != signed_y.shape or not np.isin(signed_pred, [-1, 1]).all():
                raise ValueError("Weak classifier predictions must be {-1,+1}.")
            # 对应教材式(8.1)：e_m=sum_i w_mi I(G_m(x_i)!=y_i)。
            error = float(np.dot(weights, signed_pred != signed_y))
            if not np.isfinite(error) or error < 0 or error > 1 + 1e-12:
                raise RuntimeError("Invalid weighted error.")
            if error >= 0.5:
                # 边界约定，不冒称教材新增公式：无有效弱学习收益则停止。
                self.termination_reason_ = "weak_error_not_below_half"
                self.rejected_round_ = {"round": round_id + 1, "error": error, "weak_seed": weak_seed}
                if not self.estimators_:
                    raise ValueError("First weak classifier has error >=0.5; no fitted fallback model.")
                break
            self.estimators_.append(weak)
            errors.append(error)
            if error == 0.0:
                # 式(8.2)在e→0+时alpha→+∞；只采用这个分类极限并终止。
                alphas.append(np.inf)
                self.perfect_estimator_ = weak
                self.termination_reason_ = "zero_error_limit"
                self.round_records_.append({"round": round_id + 1, "error": 0.0,
                    "alpha": np.inf, "normalization_factor": 0.0, "weak_seed": weak_seed,
                    "weight_update": "undefined_at_zero_error_classification_limit_only"})
                break
            # 对应教材式(8.2)：alpha_m=1/2*ln((1-e_m)/e_m)，自然对数，无收缩。
            alpha = 0.5 * (np.log1p(-error) - np.log(error))
            alphas.append(float(alpha))
            # 对应教材式(8.4)：未归一化的新权重为w_mi*exp(-alpha_m*y_i*G_m)。
            log_unnormalized = log_w - alpha * signed_y * signed_pred
            # 对应教材式(8.5)：Z_m为未归一化权重之和；logsumexp仅稳健求和。
            log_z = float(logsumexp(log_unnormalized))
            if not np.isfinite(log_z):
                raise RuntimeError("Nonfinite normalization factor.")
            log_w = log_unnormalized - log_z
            self.round_records_.append({"round": round_id + 1, "error": error,
                "alpha": float(alpha), "normalization_factor": float(np.exp(log_z)),
                "weak_seed": weak_seed, "weight_update": "textbook_equations_8.4_8.5"})
            if self.store_weight_history:
                self.sample_weight_history_.append(np.exp(log_w))
        self.estimator_errors_ = np.asarray(errors, dtype=float)
        self.estimator_weights_ = np.asarray(alphas, dtype=float)
        self.n_estimators_fitted_ = len(self.estimators_)
        self.final_sample_weight_ = np.exp(log_w)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimator_weights_")
        X_array = check_array(X, accept_sparse=("csr", "csc"), dtype=np.float64)
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from the fitted model.")
        if self.perfect_estimator_ is not None:
            # 公开的零错误分类极限：最后的无限系数弱分类器主导，不裁剪为有限值。
            pred = self.perfect_estimator_.predict(X_array)
            return np.where(pred == 1, np.inf, -np.inf)
        # 对应教材式(8.6)：f(x)=sum_m alpha_m G_m(x)，不除以系数和。
        score = np.zeros(X_array.shape[0], dtype=float)
        for alpha, weak in zip(self.estimator_weights_, self.estimators_):
            score += alpha * weak.predict(X_array)
        return score

    def predict(self, X):
        # 对应教材式(8.7)：按f(x)符号分类；f=0采用预先声明的平票约定。
        score = self.decision_function(X)
        positive = score >= 0 if self.tie_break == "positive" else score > 0
        return np.where(positive, self.classes_[1], self.classes_[0])

def create_adaboost_classifier(
    max_depth=1,
    min_samples_leaf=1,
    min_samples_split=2,
    criterion="gini",
    n_estimators=100,
    learning_rate=1.0,
    random_state=42,
):

    base_tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        criterion=criterion,
        random_state=random_state,
    )
    if float(learning_rate) != 1.0:
        raise ValueError("Strict Li Hang backend requires learning_rate=1.")
    return LiHangAdaBoostClassifier(
        estimator=base_tree, n_estimators=n_estimators, learning_rate=1.0,
        random_state=random_state,
    )

class ClassContrastFGAdaBoostClassifier(BaseEstimator, ClassifierMixin):
    """类别对比模糊粒化 AdaBoost，不在模型内部执行采样。"""

    def __init__(
        self,
        n_pos_refs=5,
        n_neg_refs=5,
        theta=0.8,
        feature_select_k=20,
        discrete_feature_mask=None,
        concat_original=True,
        n_estimators=100,
        learning_rate=1.0,
        max_depth=None,
        base_max_depth=2,
        base_min_samples_leaf=1,
        base_min_samples_split=2,
        base_criterion="gini",
        random_state=42,
    ):
        self.n_pos_refs = n_pos_refs
        self.n_neg_refs = n_neg_refs
        self.theta = theta
        self.feature_select_k = feature_select_k
        self.discrete_feature_mask = discrete_feature_mask
        self.concat_original = concat_original
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.base_max_depth = base_max_depth
        self.base_min_samples_leaf = base_min_samples_leaf
        self.base_min_samples_split = base_min_samples_split
        self.base_criterion = base_criterion
        self.random_state = random_state

    def fit(self, X, y):
        X_array = _to_numpy_2d(X)
        y_array = np.asarray(y).ravel().astype(int)
        if X_array.shape[0] != y_array.shape[0]:
            raise ValueError("X and y have different sample counts.")
        if len(np.unique(y_array)) < 2:
            raise ValueError("At least two classes are required.")
        self.classes_ = np.unique(y_array)
        self.n_features_in_ = int(X_array.shape[1])

        # 对应论文式(26)、(32)、(34)：由训练集拟合粒化器，并构造
        # T_FG={(x_tilde_i,y_i)}；concat_original=True 时 x_tilde=[V,R]。
        self.granular_transformer_ = ClassContrastFuzzyGranularTransformer(
            n_pos_refs=self.n_pos_refs,
            n_neg_refs=self.n_neg_refs,
            theta=self.theta,
            ref_strategy="boundary",
            feature_select_k=self.feature_select_k,
            concat_original=self.concat_original,
            random_state=self.random_state,
            discrete_feature_mask=self.discrete_feature_mask,
        )
        X_fg = self.granular_transformer_.fit_transform(X_array, y_array)

        # 本次后端改动：使用教材算法8.1、式(8.1)-(8.7)训练离散AdaBoost。
        # 原始路径和增强路径使用同一个显式后端，不调用SAMME.R概率贡献。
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
            "model": "FG-AdaBoost-LiHang-no-relation-scaling",
            "n_features_original": int(X_array.shape[1]),
            "n_features_after_granulation": int(X_fg.shape[1]),
            "transformer_stats": self.granular_transformer_.stats_,
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "base_max_depth": int(effective_depth),
            "base_min_samples_leaf": int(self.base_min_samples_leaf),
            "base_min_samples_split": int(self.base_min_samples_split),
            "base_criterion": self.base_criterion,
        }
        return self

    def predict(self, X):
        _check_fitted(self)
        X_fg = self.granular_transformer_.transform(_to_numpy_2d(X))
        # 对应教材式(8.6)-(8.7)：累计alpha_m*G_m(x)，按符号输出类别。
        return self.classifier_.predict(X_fg)

    def predict_proba(self, X):
        _check_fitted(self)
        X_fg = self.granular_transformer_.transform(_to_numpy_2d(X))
        if hasattr(self.classifier_, "predict_proba"):
            return self.classifier_.predict_proba(X_fg)
        pred = self.classifier_.predict(X_fg)
        proba = np.zeros((len(pred), len(self.classes_)), dtype=float)
        for index, label in enumerate(self.classes_):
            proba[:, index] = pred == label
        return proba

def _to_numpy_2d(X):
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    if hasattr(X, "toarray"):
        X = X.toarray()
    X_array = np.asarray(X, dtype=float)
    if X_array.ndim != 2:
        raise ValueError("X must be a 2D array.")
    return X_array

def _check_fitted(model):
    if not hasattr(model, "granular_transformer_") or not hasattr(model, "classifier_"):
        raise RuntimeError("Model must be fitted before prediction.")
