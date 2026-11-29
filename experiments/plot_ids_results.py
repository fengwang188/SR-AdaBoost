# -*- coding: utf-8 -*-
"""Generate publication-grade Times New Roman figures & LaTeX table for IDS Section 4.3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DS_ORDER = ["nsl_kdd", "unsw_nb15", "cic_ids2017"]


def plot_confusion_matrices(cm_json: Path, fig_dir: Path, target_model: str = "SR-Fast") -> None:
    with open(cm_json, "r", encoding="utf-8") as f:
        cm_data = json.load(f)

    avail = [d for d in DS_ORDER if d in cm_data and target_model in cm_data[d]]
    if not avail:
        return
    fig, axes = plt.subplots(1, len(avail), figsize=(4.9 * len(avail), 4.1))
    if len(avail) == 1:
        axes = [axes]

    tags = ["(a)", "(b)", "(c)"]
    for idx, ds_key in enumerate(avail):
        ax = axes[idx]
        info = cm_data[ds_key][target_model]
        cm = np.asarray(info["per_seed"].get("0", info["sum_cm"]), dtype=int)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")

        labels = info["class_names"]
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=10.5)
        ax.set_yticklabels(labels, fontsize=10.5)
        ax.set_xlabel("Predicted label", fontsize=10.5)
        ax.set_ylabel("True label", fontsize=10.5)
        ax.set_title(f"{tags[idx]} {info['display_name']}", fontsize=11.5, fontweight="bold", pad=8)

        for i in range(2):
            for j in range(2):
                color = "white" if cm_norm[i, j] > 0.55 else "#1a1a1a"
                ax.text(
                    j, i, f"{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)",
                    ha="center", va="center", color=color, fontsize=10.5,
                    fontweight="bold" if i == j else "normal",
                )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.5)
        if idx == len(avail) - 1:
            cbar.set_label("Row-normalized rate", fontsize=9.5)

    fig.tight_layout(w_pad=2.2)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig_ids_confusion_matrices.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {fig_dir / 'fig_ids_confusion_matrices.pdf'}")


def plot_f1_and_latency(summary_csv: Path, fig_dir: Path) -> None:
    df = pd.read_csv(summary_csv)
    avail = [d for d in DS_ORDER if d in df["dataset"].unique()]
    if not avail:
        return
    fig, axes = plt.subplots(2, len(avail), figsize=(5.3 * len(avail), 7.4))
    if len(avail) == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for col, ds_key in enumerate(avail):
        sub = df[df["dataset"] == ds_key].copy()
        models = sub["model"].tolist()
        disp_models = ["SR-AdaBoost (Fast)" if m == "SR-Fast" else m for m in models]
        y_pos = np.arange(len(models))
        colors = ["#C62828" if m == "SR-Fast" else ("#1565C0" if m in ("AdaBoost", "FG-sub") else "#546E7A") for m in models]

        # Row 0: F1 (%)
        ax0 = axes[0, col]
        vals = sub["F1_mean"].to_numpy() * 100.0
        stds = sub["F1_std"].fillna(0.0).to_numpy() * 100.0
        bars = ax0.barh(y_pos, vals, xerr=stds, color=colors, alpha=0.90, edgecolor="#222222", linewidth=0.5, capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#222222"})
        ax0.set_yticks(y_pos)
        ax0.set_yticklabels(disp_models, fontsize=8.8)
        ax0.invert_yaxis()
        ax0.set_xlabel("F1 Score (%)", fontsize=10)
        ax0.set_title(f"{sub['display_name'].iloc[0]} — F1 Score", fontsize=11, fontweight="bold")
        ax0.grid(axis="x", linestyle="--", alpha=0.4)
        ax0.set_xlim(0, min(115.0, float(np.max(vals + stds)) + 16.0))
        for b, v, s in zip(bars, vals, stds):
            ax0.text(v + s + 1.2, b.get_y() + b.get_height() / 2.0, f"{v:.2f}", va="center", fontsize=8.2)

        # Row 1: Inference latency (s, log scale)
        ax1 = axes[1, col]
        pvals = np.maximum(sub["pred_sec_mean"].to_numpy(), 1e-4)
        bars1 = ax1.barh(y_pos, pvals, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.5)
        ax1.set_xscale("log")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(disp_models, fontsize=8.8)
        ax1.invert_yaxis()
        ax1.set_xlabel("Inference Time (s, log scale)", fontsize=10)
        ax1.set_title(f"{sub['display_name'].iloc[0]} — Inference Latency", fontsize=11, fontweight="bold")
        ax1.grid(axis="x", which="both", linestyle="--", alpha=0.35)
        ax1.set_xlim(pvals.min() * 0.45, pvals.max() * 6.0)
        for b, v in zip(bars1, pvals):
            lbl = f"{v:.3f}s" if v < 1.0 else f"{v:.2f}s"
            ax1.text(v * 1.15, b.get_y() + b.get_height() / 2.0, lbl, va="center", fontsize=8.0)

    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig_ids_f1_latency.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {fig_dir / 'fig_ids_f1_latency.pdf'}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, default=str(Path(__file__).resolve().parent.parent / "results_ids"))
    args = p.parse_args()
    res_dir = Path(args.results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if (res_dir / "ids_confusion_matrices.json").exists():
        plot_confusion_matrices(res_dir / "ids_confusion_matrices.json", fig_dir)
    if (res_dir / "ids_summary.csv").exists():
        plot_f1_and_latency(res_dir / "ids_summary.csv", fig_dir)


if __name__ == "__main__":
    main()
