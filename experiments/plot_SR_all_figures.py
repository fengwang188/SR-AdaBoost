#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SR-AdaBoost 参数敏感性绘图脚本

功能：
1. 读取 dataset_summary*.csv、macro_summary*.csv、pair_weighted_summary*.csv；
2. 根据逐数据集结果重新计算跨数据集宏平均值及数据集间标准差；
3. 与已有汇总 CSV 进行一致性检查；
4. 生成 t、theta、q_hard 三组性能敏感性曲线；
5. 生成预设 OOF 分位数与实际增强分支使用比例对比图；
6. 生成 2×2 组合图；
7. 导出 PNG（600 dpi）、PDF、SVG。

默认目录结构：
项目目录/
    plot_SR_all_figures.py
    dataset_summary.csv
    macro_summary.csv
    pair_weighted_summary.csv
    figures/

也支持把 CSV 放在项目目录下的 data/ 子目录中。
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ------------------------- 默认参数 -------------------------

DEFAULT_VALUES = {
    "t": 5.0,
    "theta": 0.80,
    "q_hard": 0.25,
}

SWEEP_INFO = {
    "t": {
        "title": "(a) Reference sample number $t$",
        "xlabel": "Reference sample number $t$",
        "filename": "sensitivity_t",
    },
    "theta": {
        "title": "(b) Fuzzy membership parameter $\\theta$",
        "xlabel": "Fuzzy membership parameter $\\theta$",
        "filename": "sensitivity_theta",
    },
    "q_hard": {
        "title": "(c) Hard-sample quantile $q_{\\mathrm{hard}}$",
        "xlabel": "OOF hard-sample quantile $q_{\\mathrm{hard}}$",
        "filename": "sensitivity_q_hard",
    },
}


# ------------------------- 文件读取 -------------------------

def find_csv(data_dir: Path, prefix: str, required: bool = True) -> Path | None:
    """在指定目录及其 data/ 子目录中查找 CSV；存在多个时优先选择修改时间最新者。"""
    search_dirs = [
        data_dir / "summary",
        data_dir,
        data_dir / "data"
    ]
    candidates = []
    for folder in search_dirs:
        if folder.exists():
            candidates.extend(folder.glob(f"{prefix}*.csv"))

    # 去重并按修改时间排序
    candidates = list({p.resolve(): p for p in candidates}.values())
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    if not candidates:
        if required:
            raise FileNotFoundError(
                f"未找到 {prefix}*.csv。\n"
                f"请将对应 CSV 放在脚本所在目录或其 data/ 子目录中。"
            )
        return None

    if len(candidates) > 1:
        print(f"[提示] 检测到多个 {prefix} 文件，使用最新文件：{candidates[0].name}")
    else:
        print(f"[读取] {candidates[0].name}")
    return candidates[0]


def load_data(data_dir: Path):
    dataset_path = find_csv(data_dir, "dataset_summary", required=True)
    macro_path = find_csv(data_dir, "macro_summary", required=False)
    pair_path = find_csv(data_dir, "pair_weighted_summary", required=False)

    dataset_df = pd.read_csv(dataset_path)
    macro_df = pd.read_csv(macro_path) if macro_path else None
    pair_df = pd.read_csv(pair_path) if pair_path else None

    required_cols = {
        "dataset", "sweep", "parameter_value",
        "ACC_mean", "PRE_mean", "RE_mean", "FPR_mean", "F1_mean",
        "hard_fraction_mean",
    }
    missing = required_cols - set(dataset_df.columns)
    if missing:
        raise ValueError(f"dataset_summary 缺少必要字段：{sorted(missing)}")

    dataset_df["sweep"] = dataset_df["sweep"].astype(str).str.strip()
    dataset_df["parameter_value"] = pd.to_numeric(
        dataset_df["parameter_value"], errors="coerce"
    )
    dataset_df = dataset_df.dropna(subset=["parameter_value"])

    return dataset_df, macro_df, pair_df


# ------------------------- 汇总与一致性检查 -------------------------

def calculate_macro_summary(dataset_df: pd.DataFrame) -> pd.DataFrame:
    """由每个数据集的指标均值计算跨数据集宏平均值和数据集间标准差。"""
    metrics = ["ACC", "PRE", "RE", "FPR", "F1", "hard_fraction"]

    agg_dict = {}
    for metric in metrics:
        col = f"{metric}_mean"
        if col not in dataset_df.columns:
            continue
        agg_dict[f"{metric}_macro_mean"] = (col, "mean")
        agg_dict[f"{metric}_between_dataset_sd"] = (col, "std")

    summary = (
        dataset_df.groupby(["sweep", "parameter_value"], as_index=False)
        .agg(**agg_dict)
        .sort_values(["sweep", "parameter_value"])
        .reset_index(drop=True)
    )
    return summary


def check_summary_consistency(calculated: pd.DataFrame,
                              macro_df: pd.DataFrame | None,
                              pair_df: pd.DataFrame | None):
    """检查原始逐数据集结果与已有汇总文件是否一致。"""
    if macro_df is not None:
        checks = [
            ("ACC_macro_mean", "ACC_macro_mean"),
            ("F1_macro_mean", "F1_macro_mean"),
            ("hard_fraction_macro_mean", "hard_fraction_macro_mean"),
        ]
        merged = calculated.merge(
            macro_df,
            on=["sweep", "parameter_value"],
            suffixes=("_calc", "_file"),
        )
        for calc_col, file_col in checks:
            a, b = f"{calc_col}_calc", f"{file_col}_file"
            if a in merged.columns and b in merged.columns:
                diff = np.nanmax(np.abs(merged[a] - merged[b]))
                if diff > 1e-6:
                    warnings.warn(
                        f"macro_summary 与 dataset_summary 的 {calc_col} "
                        f"最大差异为 {diff:.3e}，请核对数据文件。"
                    )
        print("[检查] dataset_summary 与 macro_summary 已完成一致性核对。")

    if pair_df is not None:
        merged = calculated.merge(
            pair_df,
            on=["sweep", "parameter_value"],
            suffixes=("_calc", "_file"),
        )
        for metric in ["ACC", "PRE", "RE", "FPR", "F1"]:
            calc_col = f"{metric}_macro_mean"
            if calc_col in merged.columns and metric in merged.columns:
                diff = np.nanmax(np.abs(merged[calc_col] - merged[metric]))
                if diff > 1e-6:
                    warnings.warn(
                        f"pair_weighted_summary 与逐数据集宏平均的 {metric} "
                        f"最大差异为 {diff:.3e}，请核对数据文件。"
                    )
        print("[检查] dataset_summary 与 pair_weighted_summary 已完成一致性核对。")


# ------------------------- 字体与绘图样式 -------------------------

def configure_fonts():
    """优先使用常见中文字体，避免 Windows 下中文标题显示为方框。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
        "Source Han Sans SC", "PingFang SC", "Arial Unicode MS",
    ]
    selected = next((name for name in candidates if name in available), None)
    if selected:
        plt.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
        print(f"[字体] 使用中文字体：{selected}")
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        print("[提示] 未检测到常见中文字体；若图中中文显示异常，请安装微软雅黑或思源黑体。")

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 11
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"


def get_sweep(summary: pd.DataFrame, sweep: str) -> pd.DataFrame:
    sub = summary[summary["sweep"].astype(str) == sweep].copy()
    if sub.empty:
        raise ValueError(f"汇总数据中没有找到 sweep='{sweep}'。")
    return sub.sort_values("parameter_value")


def draw_metric_panel(ax, summary: pd.DataFrame, sweep: str,
                      show_title: bool = True, compact: bool = False):
    sub = get_sweep(summary, sweep)
    x = sub["parameter_value"].to_numpy()

    ax.plot(
        x, sub["ACC_macro_mean"].to_numpy(),
        marker="o", linewidth=1.8, markersize=5, label="ACC"
    )
    ax.plot(
        x, sub["F1_macro_mean"].to_numpy(),
        marker="s", linewidth=1.8, markersize=5, label="F1"
    )

    default_value = DEFAULT_VALUES[sweep]
    ax.axvline(
        default_value, linestyle="--", linewidth=1.3,
        label=f"Default = {default_value:g}"
    )

    info = SWEEP_INFO[sweep]
    if show_title:
        ax.set_title(info["title"], pad=7)

    ax.set_xlabel(info["xlabel"])
    ax.set_ylabel("Macro mean")
    ax.set_ylim(0.880, 0.905)
    ax.set_yticks(np.arange(0.880, 0.9051, 0.005))
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.legend(loc="best", frameon=True, ncol=1 if compact else 3)

    # 参数取值较少，保留所有实际取值作为横坐标刻度
    ax.set_xticks(x)
    if sweep == "q_hard":
        ax.set_xticklabels([f"{v:.2f}" for v in x])
    elif sweep == "theta":
        ax.set_xticklabels([f"{v:.2f}" for v in x])
    else:
        ax.set_xticklabels([f"{v:g}" for v in x])


def draw_routing_panel(ax, summary: pd.DataFrame,
                       show_title: bool = True, compact: bool = False):
    sub = get_sweep(summary, "q_hard")
    x = sub["parameter_value"].to_numpy()
    y = sub["hard_fraction_macro_mean"].to_numpy()

    sd_col = "hard_fraction_between_dataset_sd"
    yerr = sub[sd_col].to_numpy() if sd_col in sub.columns else None

    ax.errorbar(
        x, y, yerr=yerr, marker="o", linewidth=1.8,
        markersize=5, capsize=3, label="Actual hard fraction"
    )
    ax.plot(
        [0.0, 1.0], [0.0, 1.0],
        linestyle=":", linewidth=1.5, label="Ideal proportion $y=x$"
    )
    ax.axvline(
        DEFAULT_VALUES["q_hard"], linestyle="--", linewidth=1.3,
        label=f"Default = {DEFAULT_VALUES['q_hard']:.2f}"
    )

    if show_title:
        ax.set_title("(d) Nominal vs. actual routing proportion", pad=7)

    ax.set_xlabel("Nominal OOF quantile $q_{\\mathrm{hard}}$")
    ax.set_ylabel("Actual hard fraction")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.05, 0.95)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.2f}" for v in x])
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.legend(loc="best", frameon=True, ncol=1 if compact else 2)


# ------------------------- 图片导出 -------------------------

def save_figure(fig, output_dir: Path, stem: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    svg_path = output_dir / f"{stem}.svg"

    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[生成] {png_path.name}")
    print(f"[生成] {pdf_path.name}")
    print(f"[生成] {svg_path.name}")


def make_individual_figures(summary: pd.DataFrame, output_dir: Path):
    for sweep in ["t", "theta", "q_hard"]:
        fig, ax = plt.subplots(figsize=(6.4, 4.5))
        draw_metric_panel(ax, summary, sweep, show_title=True, compact=False)
        fig.tight_layout()
        save_figure(fig, output_dir, SWEEP_INFO[sweep]["filename"])

    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    draw_routing_panel(ax, summary, show_title=True, compact=False)
    fig.tight_layout()
    save_figure(fig, output_dir, "routing_proportion")


def make_combined_figure(summary: pd.DataFrame, output_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4))

    draw_metric_panel(axes[0, 0], summary, "t", compact=True)
    draw_metric_panel(axes[0, 1], summary, "theta", compact=True)
    draw_metric_panel(axes[1, 0], summary, "q_hard", compact=True)
    draw_routing_panel(axes[1, 1], summary, compact=True)

    fig.subplots_adjust(
        left=0.085, right=0.985, top=0.965, bottom=0.085,
        wspace=0.27, hspace=0.34
    )
    save_figure(fig, output_dir, "fig_sr_sensitivity")


# ------------------------- 主程序 -------------------------

def main():
    parser = argparse.ArgumentParser(
        description="根据 SR-AdaBoost 参数敏感性 CSV 自动生成论文所需图表。"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="CSV 所在目录；默认使用脚本所在目录，并同时搜索其 data/ 子目录。"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="图片输出目录；默认输出到 data-dir/figures。"
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_dir = (
        Path(args.data_dir).resolve()
        if args.data_dir
        else script_dir / "results_sensitivity_14_ofat_14x10"
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else data_dir / "figures"
    )

    configure_fonts()
    dataset_df, macro_df, pair_df = load_data(data_dir)
    summary = calculate_macro_summary(dataset_df)
    check_summary_consistency(summary, macro_df, pair_df)

    n_datasets = dataset_df["dataset"].nunique()
    print(f"[数据] 共读取 {n_datasets} 个数据集，{len(dataset_df)} 条逐数据集记录。")

    # 保存脚本实际用于绘图的汇总值，便于复核和复现
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(
        output_dir / "sensitivity_plot_data.csv",
        index=False, encoding="utf-8-sig"
    )

    make_individual_figures(summary, output_dir)
    make_combined_figure(summary, output_dir)

    print("\n全部图表生成完成。")
    print(f"输出目录：{output_dir}")
    print("论文中优先使用：fig_sr_sensitivity.pdf")
    print("若需高分辨率预览：fig_sr_sensitivity.png")
    print("若需后续矢量编辑：fig_sr_sensitivity.svg")


if __name__ == "__main__":
    main()
