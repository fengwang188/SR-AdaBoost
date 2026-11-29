"""固定参数 AdaBoost 消融实验使用的预处理与类别对比模糊粒化。

保留原互信息筛选、隶属映射及参考样本选择；12 维关系特征的前 10 维
保持不变，第 11 维为成对优势比例 A(x)，第 12 维为共同支持强度 S(x)。
增强输入为 [V(x), R(x)]，不使用关系特征缩放 gamma。
"""

from __future__ import annotations


import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

__all__ = [
    "ClassContrastFuzzyGranularTransformer",
    "TrainColumnDropper",
    "build_preprocessor",
    "build_raw_preprocessing_pipeline",
    "preprocess_train_test",
]

# 参考样本选择的固定理论常数；不参与超参数搜索。
BOUNDARY_K = 5
SAME_CLASS_K = 5
DENSITY_EPS = 1e-8
DISTANCE_EPS = 1e-8
REFERENCE_NUMERICAL_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------
# 训练折内预处理：形成论文式(2)中的归一化完整原始表示 V(x)
# ---------------------------------------------------------------------------


class TrainColumnDropper(BaseEstimator, TransformerMixin):
    """仅依据拟合训练折删除全缺失列，防止验证集或测试集信息泄漏。"""

    def fit(self, X, y=None):
        frame = _to_frame(X)
        self.columns_in_ = [str(c) for c in frame.columns]
        self.keep_columns_ = [str(c) for c in frame.columns if not frame[c].isna().all()]
        if not self.keep_columns_:
            raise ValueError("All feature columns are empty in the training partition.")
        return self

    def transform(self, X):
        if not hasattr(self, "keep_columns_"):
            raise RuntimeError("TrainColumnDropper must be fitted before transform.")
        frame = _to_frame(X)
        missing = [c for c in self.keep_columns_ if c not in frame.columns]
        if missing:
            raise ValueError("Input is missing fitted feature columns: %s" % missing)
        return frame.loc[:, self.keep_columns_].copy()


def build_preprocessor():
    """构造原代码的中位数/Min-Max 与众数/One-Hot 预处理器。"""
    # 对应论文式(2)：数值属性经缺失值填补与 Min-Max 归一化后进入 V(x)。
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]
    )

    # 对应论文式(2)：类别属性经缺失值填补和类别编码后并入 V(x)。
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", _make_one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_raw_preprocessing_pipeline(model):
    """将任意估计器包装为训练折内拟合的预处理流水线。"""
    return Pipeline(
        steps=[
            ("drop_empty_train_columns", TrainColumnDropper()),
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def preprocess_train_test(X_train_raw, X_test_raw):
    """在一个训练分区上拟合预处理器，再变换测试或验证分区。"""
    dropper = TrainColumnDropper()
    X_train_kept = dropper.fit_transform(X_train_raw)
    X_test_kept = dropper.transform(X_test_raw)
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_kept)
    X_test = preprocessor.transform(X_test_kept)
    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()
    if hasattr(X_test, "toarray"):
        X_test = X_test.toarray()
    return (
        np.asarray(X_train, dtype=np.float32),
        np.asarray(X_test, dtype=np.float32),
        dropper,
        preprocessor,
    )


# ---------------------------------------------------------------------------
# 类别对比模糊粒化：论文第 3.2 节，式(3)-(33)
# ---------------------------------------------------------------------------


class ClassContrastFuzzyGranularTransformer:
    """构造固定 12 维类别对比模糊粒化特征。

    前 10 维沿用原统计定义；第 11、12 维分别为成对优势比例 A(x)
    与共同支持强度 S(x)。``fit`` 只使用训练集选择属性和参考样本。
    推理时 ``transform`` 复用已拟合的参考集合，不重新选择参考样本。
    """

    def __init__(
            self,
            n_pos_refs=5,
            n_neg_refs=5,
            theta=0.8,
            ref_strategy="boundary",
            feature_select_k=20,
            discrete_feature_mask=None,
            concat_original=True,
            random_state=42,
    ):
        self.n_pos_refs = n_pos_refs
        self.n_neg_refs = n_neg_refs
        self.theta = theta
        self.ref_strategy = ref_strategy
        self.feature_select_k = feature_select_k
        self.discrete_feature_mask = discrete_feature_mask
        self.concat_original = concat_original
        self.random_state = random_state

    def fit(self, X, y):
        X_array = _to_numpy_2d(X)
        y_array = np.asarray(y).ravel().astype(int)
        if X_array.shape[0] != y_array.shape[0]:
            raise ValueError("X and y have different numbers of samples.")
        if not set(np.unique(y_array)).issubset({0, 1}) or len(np.unique(y_array)) < 2:
            raise ValueError("ClassContrastFuzzyGranularTransformer requires binary labels 0/1.")
        if not (0 < float(self.theta) <= 1):
            raise ValueError("theta must be in (0, 1].")

        self.n_features_in_ = int(X_array.shape[1])
        # 检查输入特征的类型掩码
        if self.discrete_feature_mask is None:
            self.discrete_feature_mask_ = np.zeros(
                self.n_features_in_, dtype=bool
            )
        else:
            mask = np.asarray(
                self.discrete_feature_mask, dtype=bool
            )

            if mask.ndim != 1 or len(mask) != self.n_features_in_:
                raise ValueError(
                    "离散特征掩码与输入特征维度不一致"
                )

            self.discrete_feature_mask_ = mask.copy()
        # 对应论文式(3)：按 I(c;Y) 降序选取 k_s=min(k,d) 个粒化属性。
        # 完整原始表示仍保留，所选子空间只服务于后续模糊关系计算。
        self.selected_feature_indices_ = self._select_features(X_array, y_array)
        X_sel = X_array[:, self.selected_feature_indices_]

        rng = np.random.RandomState(self.random_state)

        # 新参考选择：只在当前 fit 训练数据的 MI 子空间计算 beta 与同类密度；
        # 验证折/测试集绝不参与参考样本确定。正式 boundary 分支不使用 rng。
        if self.ref_strategy == "boundary":
            beta, boundary_neighbors = self._compute_boundary_scores(X_sel, y_array)
            rho_raw, same_neighbors = self._compute_same_class_density(X_sel, y_array)
        else:
            # 保留原有非 boundary 策略的随机选择接口，不改变正式实验策略。
            beta = np.zeros(len(y_array), dtype=float)
            rho_raw = np.zeros(len(y_array), dtype=float)
            boundary_neighbors = [np.empty(0, dtype=int) for _ in y_array]
            same_neighbors = [np.empty(0, dtype=int) for _ in y_array]

        self.pos_reference_samples_, self.pos_reference_indices_, pos_diag = self._select_class_refs(
            X_sel,
            y_array,
            cls=1,
            n_refs=int(self.n_pos_refs),
            rng=rng,
            beta=beta,
            rho_raw=rho_raw,
            boundary_neighbors=boundary_neighbors,
            same_neighbors=same_neighbors,
        )
        self.neg_reference_samples_, self.neg_reference_indices_, neg_diag = self._select_class_refs(
            X_sel,
            y_array,
            cls=0,
            n_refs=int(self.n_neg_refs),
            rng=rng,
            beta=beta,
            rho_raw=rho_raw,
            boundary_neighbors=boundary_neighbors,
            same_neighbors=same_neighbors,
        )
        # 仅供自检与机制分析；transform/predict 不读取这些诊断记录。
        self.reference_diagnostics_ = sorted(
            pos_diag + neg_diag, key=lambda record: record["sample_index"]
        )
        self.stats_ = {
            "n_samples_fit": int(X_array.shape[0]),
            "n_features_original": int(X_array.shape[1]),
            "n_features_selected": int(X_sel.shape[1]),
            "n_pos_refs": int(self.pos_reference_samples_.shape[0]),
            "n_neg_refs": int(self.neg_reference_samples_.shape[0]),
            "theta": float(self.theta),
            "ref_strategy": self.ref_strategy,
            "feature_select_k": self.feature_select_k,
            "concat_original": bool(self.concat_original),
            "reference_selection": (
                "boundary_density_diversity" if self.ref_strategy == "boundary"
                else "random_compatibility"
            ),
            "boundary_k": BOUNDARY_K,
            "same_class_k": SAME_CLASS_K,
            "density_eps": DENSITY_EPS,
            "distance_eps": DISTANCE_EPS,
            "n_discrete_features": int(
                self.discrete_feature_mask_.sum()
            ),
            "n_continuous_features": int(
                (~self.discrete_feature_mask_).sum()
            ),
        }
        return self

    @staticmethod
    def _contrast_features(pos_phi, neg_phi):
        """根据两类参考关系值构造 12 维 R(x)。

        前 8 维：正、负类参考关系值各自的均值、最大值、最小值、总体标准差；
        第 9-10 维：正负类均值差和最大值差；
        第 11 维：成对优势比例 A(x)=P(r+>r-)+0.5 P(r+=r-)；
        第 12 维：共同支持强度 S(x)=min(mu+, mu-)。
        """
        pos_rel = np.asarray(pos_phi, dtype=float).mean(axis=2)
        neg_rel = np.asarray(neg_phi, dtype=float).mean(axis=2)
        if pos_rel.ndim != 2 or neg_rel.ndim != 2 or pos_rel.shape[0] != neg_rel.shape[0]:
            raise ValueError("Positive/negative reference relation arrays have incompatible shapes.")
        if pos_rel.shape[1] < 1 or neg_rel.shape[1] < 1:
            raise ValueError("Both classes must retain at least one reference relation.")

        pos_mean = pos_rel.mean(axis=1)
        pos_max = pos_rel.max(axis=1)
        pos_min = pos_rel.min(axis=1)
        pos_std = pos_rel.std(axis=1, ddof=0)
        neg_mean = neg_rel.mean(axis=1)
        neg_max = neg_rel.max(axis=1)
        neg_min = neg_rel.min(axis=1)
        neg_std = neg_rel.std(axis=1, ddof=0)

        # 每个正类参考关系与每个负类参考关系两两比较；平局计 1/2。
        greater = pos_rel[:, :, None] > neg_rel[:, None, :]
        equal = pos_rel[:, :, None] == neg_rel[:, None, :]
        pairwise_advantage = (
            greater.astype(float) + 0.5 * equal.astype(float)
        ).mean(axis=(1, 2))
        shared_support = np.minimum(pos_mean, neg_mean)

        return np.column_stack(
            [
                pos_mean, pos_max, pos_min, pos_std,
                neg_mean, neg_max, neg_min, neg_std,
                pos_mean - neg_mean,
                pos_max - neg_max,
                pairwise_advantage,
                shared_support,
            ]
        )

    def transform(self, X):
        if not hasattr(self, "pos_reference_samples_"):
            raise RuntimeError("Transformer must be fitted before transform.")
        X_array = _to_numpy_2d(X)
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Feature dimension mismatch: fitted {self.n_features_in_}, "
                f"got {X_array.shape[1]}."
            )
        X_sel = X_array[:, self.selected_feature_indices_]

        # 对应论文式(6)-(10)：在粒化属性子空间内，分别计算样本相对于
        # 正、负参考样本的属性级模糊隶属度集合 g_c^+(x)、g_c^-(x)。
        pos_phi = self._membership(X_sel, self.pos_reference_samples_)
        neg_phi = self._membership(X_sel, self.neg_reference_samples_)

        # 前 10 维保持原定义；第 11 维改为成对优势比例 A(x)，
        # 第 12 维改为共同支持强度 S(x)。推理样本使用完整参考集合。
        contrast = self._contrast_features(pos_phi, neg_phi)

        # 本次明确修改原式(26)-(33)的缩放环节：直接拼接[V(x),R(x)]。
        # 不引入缩放参数；样本数不变，原始表示全部保留，维数从d变为d+12。
        if self.concat_original:
            return np.concatenate([X_array, contrast], axis=1)
        return contrast

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def _select_features(self, X, y):
        """执行论文式(3)的互信息 Top-k 属性选择。"""
        n_features = X.shape[1]
        if self.feature_select_k is None:
            return np.arange(n_features)
        k = max(1, min(int(self.feature_select_k), n_features))
        if k >= n_features:
            return np.arange(n_features)
        try:
            scores = mutual_info_classif(
                X,
                y,
                discrete_features=self.discrete_feature_mask_,
                random_state=self.random_state
            )
        except Exception as exc:
            # 论文式(3)定义为 MI Top-k；失败不能静默改成原始列顺序。
            raise RuntimeError("mutual_info_classif failed during FG feature selection") from exc
        scores = np.asarray(scores, dtype=float)
        if scores.ndim != 1 or len(scores) != n_features:
            raise RuntimeError("mutual_info_classif returned an invalid score vector length")
        if not np.isfinite(scores).any():
            raise RuntimeError("mutual_info_classif returned no finite feature scores")
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        # MI 高分优先；同分时原特征索引小者优先，结果不受排序算法平局影响。
        return np.lexsort((np.arange(n_features), -scores))[:k]

    @staticmethod
    def _nearest_nonself_neighbors(X, requested_k):
        """显式按索引排除自身，兼容多个样本具有相同零距离特征向量。"""
        n_samples = len(X)
        effective_k = min(int(requested_k), n_samples - 1)
        if effective_k <= 0:
            return (np.empty((n_samples, 0), dtype=int),
                    np.empty((n_samples, 0), dtype=float))

        # 多请求一位后按“neighbor_idx != i”过滤；绝不假设首列是自身。
        model = NearestNeighbors(n_neighbors=effective_k + 1)
        model.fit(X)
        distances, indices = model.kneighbors(X, return_distance=True)
        chosen_indices = np.empty((n_samples, effective_k), dtype=int)
        chosen_distances = np.empty((n_samples, effective_k), dtype=float)
        for i in range(n_samples):
            not_self = indices[i] != i
            candidates = indices[i][not_self]
            candidate_distances = distances[i][not_self]
            # 等距离时按输入行索引排序，避免近邻内部的随机平局。
            order = np.lexsort((candidates, candidate_distances))[:effective_k]
            if len(order) != effective_k:
                raise RuntimeError("Insufficient non-self neighbors after index exclusion.")
            chosen_indices[i] = candidates[order]
            chosen_distances[i] = candidate_distances[order]
        return chosen_indices, chosen_distances

    def _compute_boundary_scores(self, X, y):
        """边界性 beta：MI 子空间内有效近邻的异类比例。"""
        neighbors, _ = self._nearest_nonself_neighbors(X, BOUNDARY_K)
        beta = np.mean(y[neighbors] != y[:, None], axis=1)
        return np.clip(beta, 0.0, 1.0), [row.copy() for row in neighbors]

    def _compute_same_class_density(self, X, y):
        """同类局部支持：rho_i=1/(同类近邻平均欧氏距离+1e-8)。"""
        rho_raw = np.zeros(len(y), dtype=float)
        same_neighbors = [np.empty(0, dtype=int) for _ in y]
        for cls in (0, 1):
            class_indices = np.flatnonzero(y == cls)
            if len(class_indices) == 1:
                # 单样本类别不计算密度；诊断使用有限的 0.0 占位值。
                continue
            local_neighbors, local_distances = self._nearest_nonself_neighbors(
                X[class_indices], SAME_CLASS_K
            )
            rho_raw[class_indices] = 1.0 / (local_distances.mean(axis=1) + DENSITY_EPS)
            for local_i, global_i in enumerate(class_indices):
                same_neighbors[global_i] = class_indices[local_neighbors[local_i]].copy()
        return rho_raw, same_neighbors

    @staticmethod
    def _normalize_density_within_class(rho_raw, class_indices):
        """仅在当前类别内归一化；全部相等时设为 1 而不是压成 0。"""
        values = rho_raw[class_indices]
        spread = float(values.max() - values.min())
        if spread <= REFERENCE_NUMERICAL_TOLERANCE:
            return np.ones(len(class_indices), dtype=float)
        return np.clip((values - values.min()) / spread, 0.0, 1.0)

    @staticmethod
    def _greedy_diverse_reference_selection(X, class_indices, quality, actual):
        """先选最大 q，随后反复最大化 q_i 乘已选参考的归一化最近距离。"""
        # class_indices 是升序；np.argmax 在平局时自然选择原始行索引最小者。
        first = int(class_indices[np.argmax(quality[class_indices])])
        chosen = [first]
        selected_order = np.zeros(len(X), dtype=int)
        selected_order[first] = 1
        last_distance = np.zeros(len(X), dtype=float)
        last_distance_norm = np.zeros(len(X), dtype=float)
        last_score = np.zeros(len(X), dtype=float)

        while len(chosen) < actual:
            remaining = class_indices[~np.isin(class_indices, chosen)]
            distances = np.linalg.norm(
                X[remaining, None, :] - X[np.asarray(chosen)][None, :, :], axis=2
            ).min(axis=1)
            normalized = np.clip(
                distances / (np.sqrt(X.shape[1]) + DISTANCE_EPS), 0.0, 1.0
            )
            scores = quality[remaining] * normalized
            last_distance[remaining] = distances
            last_distance_norm[remaining] = normalized
            last_score[remaining] = scores
            winner = int(remaining[np.argmax(scores)])
            chosen.append(winner)
            selected_order[winner] = len(chosen)
        return (np.asarray(chosen, dtype=int), selected_order,
                last_distance, last_distance_norm, last_score)

    def _select_class_refs(self, X, y, cls, n_refs, rng, beta, rho_raw,
                           boundary_neighbors, same_neighbors):
        """逐类执行“边界性 × 同类密度 × 空间多样性”的参考样本确定。"""
        class_indices = np.where(y == cls)[0]
        if len(class_indices) == 0:
            raise ValueError(f"No samples found for class {cls}.")
        actual = min(max(1, n_refs), len(class_indices))
        selected_order = np.zeros(len(X), dtype=int)
        last_distance = np.zeros(len(X), dtype=float)
        last_distance_norm = np.zeros(len(X), dtype=float)
        last_score = np.zeros(len(X), dtype=float)
        rho_norm = np.zeros(len(class_indices), dtype=float)
        quality = np.zeros(len(X), dtype=float)

        if self.ref_strategy != "boundary":
            chosen = rng.choice(class_indices, size=actual, replace=False)
            for rank, sample_index in enumerate(chosen, start=1):
                selected_order[sample_index] = rank
        else:
            rho_norm = self._normalize_density_within_class(rho_raw, class_indices)
            # 若该类别没有边界信息，退化为按同类密度和多样性选代表样本。
            if float(np.max(beta[class_indices])) <= REFERENCE_NUMERICAL_TOLERANCE:
                quality[class_indices] = rho_norm
            else:
                quality[class_indices] = beta[class_indices] * rho_norm

            if len(class_indices) == 1:
                # 无同类近邻时直接选唯一候选，不计算密度或多样性。
                chosen = class_indices.copy()
                selected_order[chosen[0]] = 1
            else:
                chosen, selected_order, last_distance, last_distance_norm, last_score = (
                    self._greedy_diverse_reference_selection(X, class_indices, quality, actual)
                )

        diagnostics = []
        for local_i, sample_index in enumerate(class_indices):
            diagnostics.append({
                "sample_index": int(sample_index),
                "class_label": int(cls),
                "beta": float(beta[sample_index]),
                "rho_raw": float(rho_raw[sample_index]),
                "rho_norm": float(rho_norm[local_i]),
                "quality_q": float(quality[sample_index]),
                "selected": bool(selected_order[sample_index]),
                "selected_order": int(selected_order[sample_index]),
                "diversity_distance": float(last_distance[sample_index]),
                "diversity_distance_norm": float(last_distance_norm[sample_index]),
                "diversity_score": float(last_score[sample_index]),
                "boundary_neighbor_indices": boundary_neighbors[sample_index].tolist(),
                "same_class_neighbor_indices": same_neighbors[sample_index].tolist(),
            })
        return X[chosen].copy(), chosen.copy(), diagnostics

    def _membership(self, X, refs):
        """执行论文式(6)-(8)的属性相似度与分段线性模糊隶属映射。"""
        # 对应论文式(6)：s_c(x,p)=1-|v(x,c)-v(p,c)|。
        diff = np.abs(X[:, None, :] - refs[None, :, :])
        sim = 1.0 - diff

        # 对应论文式(7)：a=(1-theta)/2，b=(1+theta)/2。
        a = (1.0 - float(self.theta)) / 2.0
        b = (1.0 + float(self.theta)) / 2.0

        # 对应论文式(8)：分段函数等价写为线性缩放后截断到 [0,1]。
        return np.clip((sim - a) / (b - a), 0.0, 1.0)

    @staticmethod
    def _similarity_stats(phi):
        """执行论文式(11)-(20)的两级聚合。"""
        # 式(11)-(12)：对每个 reference 的全部粒化属性求平均，得到 r_j^±(x)。
        ref_sim = phi.mean(axis=2)

        # 式(13)-(20)：分别在正、负类 reference 集合内计算四个统计量。
        # np.std 默认 ddof=0，与论文总体标准差定义及原代码保持一致。
        return np.column_stack(
            [
                ref_sim.mean(axis=1),
                ref_sim.max(axis=1),
                ref_sim.min(axis=1),
                ref_sim.std(axis=1),
            ]
        )


def _make_one_hot_encoder():
    """兼容原项目记录环境与较新 sklearn 的 OneHotEncoder 参数名。"""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _to_frame(X):
    if isinstance(X, pd.DataFrame):
        frame = X.copy()
        frame.columns = [str(c) for c in frame.columns]
        return frame
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError("Expected a 2D feature matrix.")
    return pd.DataFrame(array, columns=["f%d" % i for i in range(array.shape[1])])


def _to_numpy_2d(X):
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    if hasattr(X, "toarray"):
        X = X.toarray()
    X_array = np.asarray(X, dtype=float)
    if X_array.ndim != 2:
        raise ValueError("X must be a 2D array.")
    return X_array
