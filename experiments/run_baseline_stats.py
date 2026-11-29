
# -*- coding: utf-8 -*-
"""
14个数据集、10个随机种子：
SampleRouted-AdaBoost 与八个传统基线模型的显著性检验。

输入：
1. results_baselines/raw/main_experiment_results.csv
   八个传统基线模型。

2. results/raw/main_experiment_results.csv
   SampleRouted主实验，只提取SampleRouted-AdaBoost。

统计设计：
1. 每个数据集、每个模型先计算10个种子的均值；
2. 以14个数据集作为统计单元；
3. 九个模型进行Friedman总体检验；
4. SR与八个传统基线模型进行配对Wilcoxon检验；
5. Holm校正：
   A. 每项指标内8次比较；
   B. 五项指标共40次比较（补充严格检验）。

不把140个dataset-seed pair视为140个独立统计样本。
本脚本只进行统计分析，不重新训练模型。
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


# ============================================================
# 一、实验配置
# ============================================================

ROOT = Path(__file__).resolve().parent

# 当前14数据集实验使用的10个随机种子
SEEDS = [
    44, 45, 46, 48, 49,
    50, 54, 58, 60, 61
]

# 八个传统基线模型
BASELINE_MODELS = [
    "LR",
    "SVM",
    "RF",
    "ExtraTrees",
    "AdaBoost",
    "XGBoost",
    "LightGBM",
    "CatBoost",
]

# SampleRouted完整模型
SR_MODEL = "SampleRouted-AdaBoost"

# 九个模型
ALL_MODELS = BASELINE_MODELS + [SR_MODEL]

# 五项评价指标
METRICS = ["ACC", "PRE", "RE", "FPR", "F1"]

# 显著性水平
ALPHA = 0.10

# 数值容差
TOL = 1e-12

# 八个基线模型结果
BASELINE_CSV = (
    ROOT / "results_baselines"
    / "raw" / "main_experiment_results.csv"
)

# SampleRouted主实验结果
SR_CSV = (
    ROOT / "results"
    / "raw" / "main_experiment_results.csv"
)

# 显著性检验结果输出目录
OUTPUT_DIR = (
    ROOT / "results_baselines"
    / "statistics"
)


# ============================================================
# 二、读取及检查实验结果
# ============================================================

def read_result_csv(path, label, require_status=False):
    """读取实验结果并检查字段、运行状态及指标有效性。"""

    if not path.is_file():
        raise FileNotFoundError(
            f"{label}结果文件不存在：{path}"
        )

    df = pd.read_csv(path)

    required = {
        "dataset", "seed", "model", *METRICS
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{label}缺少字段：{sorted(missing)}"
        )

    if require_status and "status" not in df.columns:
        raise ValueError(
            f"{label}缺少status字段，无法确认实验是否完整。"
        )

    df = df.copy()

    df["dataset"] = df["dataset"].astype(str).str.strip()
    df["model"] = df["model"].astype(str).str.strip()
    df["seed"] = pd.to_numeric(
        df["seed"], errors="raise"
    ).astype(int)

    # 如果存在status字段，所有记录必须成功。
    # SR结果文件没有status字段时允许继续检查。
    if "status" in df.columns:

        status = (
            df["status"].astype(str).str.strip().str.lower()
        )

        failed = df[status != "success"]

        if not failed.empty:

            columns = [
                c for c in [
                    "dataset", "seed", "model",
                    "status", "error_message"
                ]
                if c in failed.columns
            ]

            raise RuntimeError(
                f"{label}存在失败记录：\n"
                f"{failed[columns].head(15).to_string(index=False)}"
            )

    # 检查五项指标。
    for metric in METRICS:
        df[metric] = pd.to_numeric(
            df[metric], errors="coerce"
        )

    values = df[METRICS].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{label}存在NaN或Inf。"
        )

    if (values < -TOL).any() or (values > 1 + TOL).any():
        raise ValueError(
            f"{label}指标超出[0,1]范围。"
        )

    return df


def validate_complete_grid(
    df, datasets, models, seeds, label
):
    """
    检查每个数据集、每个模型是否恰好有10个种子，
    并检查重复记录、缺失记录和额外记录。
    """

    part = df[df["model"].isin(models)].copy()

    duplicated = part.duplicated(
        ["dataset", "seed", "model"],
        keep=False
    )

    if duplicated.any():

        raise ValueError(
            f"{label}存在重复实验记录：\n"
            f"{part.loc[duplicated, ['dataset','seed','model']].head(15)}"
        )

    expected = {
        (str(d), int(s), str(m))
        for d in datasets
        for s in seeds
        for m in models
    }

    actual = {
        (str(d), int(s), str(m))
        for d, s, m in zip(
            part["dataset"],
            part["seed"],
            part["model"]
        )
    }

    missing = expected - actual
    extra = actual - expected

    if missing or extra:

        raise ValueError(
            f"{label}实验记录不完整。\n"
            f"缺失记录：{len(missing)}\n"
            f"额外记录：{len(extra)}\n"
            f"缺失示例：{list(missing)[:10]}"
        )


# ============================================================
# 三、检查两组实验是否使用相同预处理包
# ============================================================

def read_config(csv_path):
    """读取实验结果目录下的config.json。"""

    config_path = csv_path.parent.parent / "config.json"

    if not config_path.is_file():
        return None

    return json.loads(
        config_path.read_text(encoding="utf-8")
    )


def check_configs(baseline_csv, sr_csv, datasets):
    """
    比较两组实验的预处理文件SHA256，
    并检查数据集、随机种子配置。
    """

    baseline_config = read_config(baseline_csv)
    sr_config = read_config(sr_csv)

    if baseline_config is None or sr_config is None:

        warnings.warn(
            "至少一个实验目录缺少config.json，"
            "无法通过配置文件完整核验预处理文件。"
        )

        return

    baseline_hash = baseline_config.get(
        "input_joblib_sha256"
    )

    sr_hash = sr_config.get(
        "input_joblib_sha256"
    )

    if baseline_hash and sr_hash:

        if baseline_hash != sr_hash:

            raise ValueError(
                "基线实验和SR主实验使用的"
                "preprocessed_14.joblib不一致！"
            )

        print(
            "[CHECK] 两组实验的预处理文件SHA256一致。",
            flush=True
        )

    else:

        warnings.warn(
            "config.json未同时提供input_joblib_sha256，"
            "请人工确认两组实验使用相同预处理文件。"
        )

    for label, config in [
        ("Baseline", baseline_config),
        ("SR", sr_config)
    ]:

        cfg_datasets = config.get("datasets")

        if cfg_datasets is not None:

            if set(map(str, cfg_datasets)) != set(datasets):

                raise ValueError(
                    f"{label}实验配置的数据集清单不一致。"
                )

        cfg_seeds = config.get("seeds")

        if cfg_seeds is not None:

            if set(map(int, cfg_seeds)) != set(SEEDS):

                raise ValueError(
                    f"{label}实验配置的随机种子不一致。"
                )


def check_split_counts(baseline, sr):
    """核对两组实验每个dataset-seed的训练/测试样本数量。"""

    columns = ["n_train", "n_test"]

    if not all(
        c in baseline.columns and c in sr.columns
        for c in columns
    ):

        warnings.warn(
            "结果CSV缺少n_train或n_test，跳过该项检查。"
        )

        return

    keys = ["dataset", "seed"]

    b = (
        baseline[keys + columns]
        .drop_duplicates()
        .sort_values(keys)
        .reset_index(drop=True)
    )

    s = (
        sr[keys + columns]
        .drop_duplicates()
        .sort_values(keys)
        .reset_index(drop=True)
    )

    if b.duplicated(keys).any() or s.duplicated(keys).any():

        raise ValueError(
            "同一个dataset-seed存在不一致的训练/测试样本数量。"
        )

    merged = b.merge(
        s,
        on=keys,
        how="outer",
        suffixes=("_baseline", "_sr"),
        indicator=True
    )

    if not merged["_merge"].eq("both").all():

        raise ValueError(
            "两组实验的dataset-seed组合不一致。"
        )

    for col in columns:

        if not np.array_equal(
            merged[f"{col}_baseline"].to_numpy(),
            merged[f"{col}_sr"].to_numpy()
        ):

            raise ValueError(
                f"两组实验的{col}不一致。"
            )

    print(
        "[CHECK] 两组实验训练/测试样本数量一致。",
        flush=True
    )


def check_split_audits(baseline_csv, sr_csv):
    """检查两组实验的split_audit.csv。"""

    b_path = (
        baseline_csv.parent.parent
        / "logs" / "split_audit.csv"
    )

    s_path = (
        sr_csv.parent.parent
        / "logs" / "split_audit.csv"
    )

    if not b_path.is_file() or not s_path.is_file():

        warnings.warn(
            "至少一组缺少split_audit.csv，跳过该项检查。"
        )

        return

    b = pd.read_csv(b_path)
    s = pd.read_csv(s_path)

    required = {
        "dataset",
        "seed",
        "n_train",
        "n_test",
        "train_test_group_overlap"
    }

    if not required.issubset(b.columns) or not required.issubset(s.columns):

        warnings.warn(
            "split_audit.csv字段不完整，跳过该项检查。"
        )

        return

    keys = ["dataset", "seed"]

    cols = [
        "n_train",
        "n_test",
        "train_test_group_overlap"
    ]

    b = b[keys + cols].copy()
    s = s[keys + cols].copy()

    for frame in [b, s]:

        frame["dataset"] = frame["dataset"].astype(str)
        frame["seed"] = frame["seed"].astype(int)

    if b.duplicated(keys).any() or s.duplicated(keys).any():

        raise ValueError(
            "split_audit.csv存在重复dataset-seed记录。"
        )

    merged = b.merge(
        s,
        on=keys,
        how="outer",
        suffixes=("_baseline", "_sr"),
        indicator=True
    )

    if not merged["_merge"].eq("both").all():

        raise ValueError(
            "两组split_audit的dataset-seed组合不一致。"
        )

    for col in cols:

        a = merged[f"{col}_baseline"].to_numpy()
        b = merged[f"{col}_sr"].to_numpy()

        if not np.array_equal(a, b):

            raise ValueError(
                f"两组split_audit中的{col}不一致。"
            )

    for col in [
        "train_test_group_overlap_baseline",
        "train_test_group_overlap_sr"
    ]:

        if (
            pd.to_numeric(merged[col], errors="raise") != 0
        ).any():

            raise ValueError(
                f"存在训练/测试重复组交叉：{col}"
            )

    print(
        "[CHECK] split_audit一致，重复组交叉均为0。",
        flush=True
    )


# ============================================================
# 四、统计检验函数
# ============================================================

def safe_friedman(matrix):
    """
    Friedman检验。

    输入矩阵：
        行：14个数据集
        列：9个模型
    """

    if matrix.ndim != 2 or not np.isfinite(matrix).all():

        raise ValueError(
            "Friedman输入矩阵格式错误或存在缺失值。"
        )

    if np.all(np.ptp(matrix, axis=1) <= TOL):

        return 0.0, 1.0

    result = stats.friedmanchisquare(
        *[
            matrix[:, j]
            for j in range(matrix.shape[1])
        ]
    )

    statistic = float(result.statistic)
    p_value = float(result.pvalue)

    if not np.isfinite(statistic) or not np.isfinite(p_value):

        raise RuntimeError(
            "Friedman检验返回非有限结果。"
        )

    return statistic, p_value


def safe_wilcoxon(difference):
    """
    双侧配对Wilcoxon符号秩检验。

    零差值采用Pratt方法。
    """

    difference = np.asarray(
        difference, dtype=float
    ).ravel()

    if not np.isfinite(difference).all():

        raise ValueError(
            "Wilcoxon差值存在NaN或Inf。"
        )

    if np.all(np.abs(difference) <= TOL):

        return 0.0, 1.0

    try:

        result = stats.wilcoxon(
            difference,
            zero_method="pratt",
            alternative="two-sided",
            method="auto"
        )

    except TypeError:

        # 兼容旧版本SciPy
        result = stats.wilcoxon(
            difference,
            zero_method="pratt",
            alternative="two-sided",
            mode="auto"
        )

    return (
        float(result.statistic),
        float(result.pvalue)
    )


# ============================================================
# 五、主统计分析
# ============================================================

def run_analysis(
    baseline_csv,
    sr_csv,
    output_dir,
    alpha
):

    print("=" * 65)
    print("八个传统基线模型与SampleRouted-AdaBoost显著性检验")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. 读取八个传统基线模型
    # --------------------------------------------------------

    baseline = read_result_csv(
        baseline_csv,
        "八个基线模型",
        require_status=True
    )

    if set(baseline["model"].unique()) != set(BASELINE_MODELS):

        raise ValueError(
            "基线模型清单不完整或模型名称不一致。"
        )

    datasets = sorted(
        baseline["dataset"].unique()
    )

    if len(datasets) != 14:

        raise ValueError(
            f"应有14个数据集，实际为{len(datasets)}。"
        )

    validate_complete_grid(
        baseline,
        datasets,
        BASELINE_MODELS,
        SEEDS,
        "八个基线模型"
    )

    # --------------------------------------------------------
    # 2. 读取SR主实验，只提取完整SR模型
    # --------------------------------------------------------

    main = read_result_csv(
        sr_csv,
        "SR主实验",
        require_status=False
    )

    sr = main[
        main["model"] == SR_MODEL
    ].copy()

    if sr.empty:

        raise ValueError(
            f"SR主实验中没有找到{SR_MODEL}。"
            f"实际模型：{sorted(main['model'].unique())}"
        )

    if set(sr["dataset"].unique()) != set(datasets):

        raise ValueError(
            "SR和基线实验的数据集清单不一致。"
        )

    validate_complete_grid(
        sr,
        datasets,
        [SR_MODEL],
        SEEDS,
        "SampleRouted-AdaBoost"
    )

    # --------------------------------------------------------
    # 3. 核验两组实验的预处理包和外层划分
    # --------------------------------------------------------

    check_configs(
        baseline_csv,
        sr_csv,
        datasets
    )

    check_split_counts(
        baseline,
        sr
    )

    check_split_audits(
        baseline_csv,
        sr_csv
    )

    # --------------------------------------------------------
    # 4. 合并八个基线模型和SR
    # --------------------------------------------------------

    combined = pd.concat(
        [
            baseline[baseline["model"].isin(BASELINE_MODELS)],
            sr
        ],
        ignore_index=True
    )

    validate_complete_grid(
        combined,
        datasets,
        ALL_MODELS,
        SEEDS,
        "九模型合并结果"
    )

    expected_rows = (
        14 * 10 * 9
    )

    if len(combined) != expected_rows:

        raise ValueError(
            f"合并结果应为{expected_rows}行，"
            f"实际为{len(combined)}行。"
        )

    print(f"[DATASETS] {len(datasets)}")
    print(f"[SEEDS] {SEEDS}")
    print(f"[MODELS] {len(ALL_MODELS)}")
    print(f"[ROWS] {len(combined)}")

    # --------------------------------------------------------
    # 5. 每个数据集、每个模型计算10个种子的均值和标准差
    # --------------------------------------------------------

    aggregation = {
        metric: ["mean", "std"]
        for metric in METRICS
    }

    if "constant_prediction" in combined.columns:

        aggregation["constant_prediction"] = "sum"

    summary = (
        combined
        .groupby(["dataset", "model"])
        .agg(aggregation)
    )

    summary.columns = [
        f"{a}_{b}"
        for a, b in summary.columns.to_flat_index()
    ]

    summary = summary.reset_index()

    # --------------------------------------------------------
    # 6. 构造14数据集×9模型的指标矩阵
    # --------------------------------------------------------

    matrices = {}

    for metric in METRICS:

        wide = (
            summary
            .pivot(
                index="dataset",
                columns="model",
                values=f"{metric}_mean"
            )
            .reindex(
                index=datasets,
                columns=ALL_MODELS
            )
        )

        if wide.shape != (14, 9) or wide.isna().any().any():

            raise ValueError(
                f"{metric}矩阵不是完整的14×9矩阵。"
            )

        matrices[metric] = wide

    # --------------------------------------------------------
    # 7. Friedman总体检验和平均秩
    # --------------------------------------------------------

    friedman_rows = []
    rank_rows = []

    for metric in METRICS:

        wide = matrices[metric]

        statistic, p_value = safe_friedman(
            wide.to_numpy(dtype=float)
        )

        friedman_rows.append({
            "metric": metric,
            "n_datasets": 14,
            "n_models": 9,
            "friedman_statistic": statistic,
            "p_value": p_value,
            "alpha": alpha,
            "significant": p_value < alpha
        })

        # 平均秩：1代表最好
        # FPR越小越好，其余指标越大越好。
        ranks = wide.rank(
            axis=1,
            method="average",
            ascending=(metric == "FPR")
        )

        mean_ranks = ranks.mean(axis=0)

        for model in ALL_MODELS:

            rank_rows.append({
                "metric": metric,
                "model": model,
                "average_rank": float(mean_ranks[model]),
                "n_datasets": 14
            })

    friedman_df = pd.DataFrame(friedman_rows)
    ranks_df = pd.DataFrame(rank_rows)

    # --------------------------------------------------------
    # 8. SR与八个基线模型进行配对Wilcoxon检验
    # --------------------------------------------------------

    wilcoxon_rows = []

    for metric in METRICS:

        wide = matrices[metric]

        sr_values = wide[SR_MODEL].to_numpy(dtype=float)

        for model in BASELINE_MODELS:

            baseline_values = (
                wide[model].to_numpy(dtype=float)
            )

            # 差值统一定义为SR-基线模型
            difference = sr_values - baseline_values

            statistic, p_raw = safe_wilcoxon(
                difference
            )

            # FPR越低越好
            if metric == "FPR":

                wins = int(
                    np.sum(difference < -TOL)
                )

                losses = int(
                    np.sum(difference > TOL)
                )

                sr_better_macro = (
                    np.mean(difference) < -TOL
                )

            else:

                wins = int(
                    np.sum(difference > TOL)
                )

                losses = int(
                    np.sum(difference < -TOL)
                )

                sr_better_macro = (
                    np.mean(difference) > TOL
                )

            ties = 14 - wins - losses

            wilcoxon_rows.append({
                "metric": metric,
                "model_a": SR_MODEL,
                "model_b": model,
                "n_datasets": 14,
                "wilcoxon_statistic": statistic,
                "p_raw": p_raw,
                "mean_diff_sr_minus_baseline": float(
                    np.mean(difference)
                ),
                "median_diff_sr_minus_baseline": float(
                    np.median(difference)
                ),
                "sr_wins": wins,
                "ties": ties,
                "sr_losses": losses,
                "sr_better_on_macro_mean": bool(
                    sr_better_macro
                )
            })

    wilcoxon_df = pd.DataFrame(
        wilcoxon_rows
    )

    # --------------------------------------------------------
    # 9. Holm校正：每项指标内8次比较
    # --------------------------------------------------------

    wilcoxon_df["p_holm_within_metric"] = np.nan

    wilcoxon_df[
        "significant_holm_within_metric"
    ] = False

    for metric in METRICS:

        mask = (
            wilcoxon_df["metric"] == metric
        )

        p_values = wilcoxon_df.loc[
            mask, "p_raw"
        ].to_numpy(dtype=float)

        reject, adjusted_p, _, _ = multipletests(
            p_values,
            alpha=alpha,
            method="holm"
        )

        wilcoxon_df.loc[
            mask, "p_holm_within_metric"
        ] = adjusted_p

        wilcoxon_df.loc[
            mask, "significant_holm_within_metric"
        ] = reject

    # --------------------------------------------------------
    # 10. 全局Holm校正：五项指标共40次比较
    # --------------------------------------------------------

    reject_global, adjusted_global, _, _ = multipletests(
        wilcoxon_df["p_raw"].to_numpy(dtype=float),
        alpha=alpha,
        method="holm"
    )

    wilcoxon_df["p_holm_global_40"] = adjusted_global

    wilcoxon_df[
        "significant_holm_global_40"
    ] = reject_global

    # --------------------------------------------------------
    # 11. 九个模型的14数据集宏平均
    # --------------------------------------------------------

    overall_rows = []

    for model in ALL_MODELS:

        part = summary[
            summary["model"] == model
        ]

        row = {
            "model": model,
            "n_datasets": int(
                part["dataset"].nunique()
            ),
            "n_seeds_per_dataset": 10
        }

        for metric in METRICS:

            values = part[
                f"{metric}_mean"
            ].to_numpy(dtype=float)

            row[f"{metric}_macro_mean"] = float(
                np.mean(values)
            )

            row[f"{metric}_across_dataset_std"] = float(
                np.std(values, ddof=1)
            )

        overall_rows.append(row)

    overall_df = pd.DataFrame(
        overall_rows
    )

    # --------------------------------------------------------
    # 12. 单类别预测诊断
    # --------------------------------------------------------

    constant_rows = []

    if "constant_prediction" in combined.columns:

        const = combined[
            ["dataset", "seed", "model", "constant_prediction"]
        ].copy()

        const["constant_prediction"] = (
            const["constant_prediction"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "true": True,
                "1": True,
                "yes": True,
                "false": False,
                "0": False,
                "no": False
            })
        )

        if const["constant_prediction"].isna().any():

            warnings.warn(
                "constant_prediction字段存在无法识别的值。"
            )

        const = const.dropna(
            subset=["constant_prediction"]
        )

        for model in ALL_MODELS:

            part = const[
                const["model"] == model
            ]

            constant_rows.append({
                "model": model,
                "n_records": len(part),
                "constant_prediction_count": int(
                    part["constant_prediction"].sum()
                )
            })

    constant_df = pd.DataFrame(
        constant_rows
    )

    # --------------------------------------------------------
    # 13. 保存结果
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        output_dir / "dataset_model_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    overall_df.to_csv(
        output_dir / "overall_macro_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    friedman_df.to_csv(
        output_dir / "friedman_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    ranks_df.sort_values(
        ["metric", "average_rank"]
    ).to_csv(
        output_dir / "average_ranks.csv",
        index=False,
        encoding="utf-8-sig"
    )

    wilcoxon_df.to_csv(
        output_dir / "wilcoxon_holm_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    if not constant_df.empty:

        constant_df.to_csv(
            output_dir / "constant_prediction_summary.csv",
            index=False,
            encoding="utf-8-sig"
        )

    # --------------------------------------------------------
    # 14. 保存统计检验状态
    # --------------------------------------------------------

    status_lines = [
        "BASELINE_VS_SR_SIGNIFICANCE_COMPLETE",
        f"n_datasets={len(datasets)}",
        f"datasets={datasets}",
        f"seeds={SEEDS}",
        "n_seeds=10",
        "n_baseline_models=8",
        "n_total_models=9",
        f"n_baseline_rows={len(baseline)}",
        f"n_sr_rows={len(sr)}",
        f"n_combined_rows={len(combined)}",
        f"n_dataset_model_means={len(summary)}",
        "statistical_unit=dataset",
        "seed_aggregation=mean",
        "friedman=14 datasets x 9 models",
        "wilcoxon=paired across 14 datasets",
        "holm_within_metric=8 comparisons",
        "holm_global=40 comparisons",
        f"alpha={alpha}"
    ]

    (
        output_dir / "BASELINE_VS_SR_STATUS.txt"
    ).write_text(
        "\n".join(status_lines) + "\n",
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 15. 输出控制台结果
    # --------------------------------------------------------

    print("\n===== 九模型宏平均结果 =====")
    print(overall_df.to_string(index=False))

    print("\n===== Friedman检验 =====")
    print(friedman_df.to_string(index=False))

    print("\n===== Wilcoxon-Holm：每项指标内8次比较 =====")

    print(
        wilcoxon_df[
            [
                "metric",
                "model_b",
                "p_raw",
                "p_holm_within_metric",
                "significant_holm_within_metric",
                "sr_wins",
                "ties",
                "sr_losses"
            ]
        ].to_string(index=False)
    )

    print("\n===== Wilcoxon-Holm：全局40次比较 =====")

    print(
        wilcoxon_df[
            [
                "metric",
                "model_b",
                "p_raw",
                "p_holm_global_40",
                "significant_holm_global_40"
            ]
        ].to_string(index=False)
    )

    if not constant_df.empty:

        print("\n===== 单类别预测诊断 =====")
        print(constant_df.to_string(index=False))

    print("\n[OUTPUT]", output_dir)

    print(
        "[COMPLETE] BASELINE_VS_SR_SIGNIFICANCE_COMPLETE"
    )


# ============================================================
# 六、程序入口
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="14数据集、10种子下的九模型显著性检验"
    )

    parser.add_argument(
        "--baseline-csv",
        type=Path,
        default=BASELINE_CSV
    )

    parser.add_argument(
        "--sr-csv",
        type=Path,
        default=SR_CSV
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA
    )

    args = parser.parse_args()

    if not 0 < args.alpha < 1:

        raise ValueError(
            "alpha必须在0和1之间。"
        )

    run_analysis(
        baseline_csv=args.baseline_csv.resolve(),
        sr_csv=args.sr_csv.resolve(),
        output_dir=args.output_dir.resolve(),
        alpha=args.alpha
    )


if __name__ == "__main__":
    main()
