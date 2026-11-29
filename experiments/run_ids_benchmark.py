# -*- coding: utf-8 -*-
"""Resumable multi-process benchmark for Network Intrusion Detection (3 IDS datasets)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from datasets_ids import IDS_META, load_ids_split
from models_ids import (
    ALL_MODELS,
    DL_MODELS,
    prepare_features,
    run_classical_baseline,
    run_dl_baseline,
    run_sr_family,
)

DEFAULT_DATASETS = ["nsl_kdd", "unsw_nb15", "cic_ids2017"]
DEFAULT_SEEDS = [0, 1, 2]


def _ckpt_paths(out_dir: Path, ds_key: str, seed: int, model_name: str) -> Tuple[Path, Path]:
    stem = f"{ds_key}__seed{seed}__{model_name.replace('/', '_')}"
    return out_dir / "checkpoints" / f"{stem}.json", out_dir / "preds" / f"{stem}.npz"


def run_single_task(task: Dict[str, Any]) -> Dict[str, Any]:
    ds_key = task["dataset"]
    seed = int(task["seed"])
    model_name = task["model"]
    out_dir = Path(task["out_dir"])
    dl_epochs = int(task["dl_epochs"])
    smoke = bool(task["smoke"])
    resume = bool(task["resume"])

    ckpt_json, pred_npz = _ckpt_paths(out_dir, ds_key, seed, model_name)
    if resume and ckpt_json.exists() and pred_npz.exists():
        with open(ckpt_json, "r", encoding="utf-8") as f:
            rec = json.load(f)
        rec["skipped"] = True
        return rec

    split = load_ids_split(ds_key, seed=seed, raw_dir=task.get("raw_dir"), smoke=smoke)
    X_tr, X_te, disc_mask = prepare_features(split.X_train_raw, split.X_test_raw)

    if model_name in ("AdaBoost", "FG-sub", "SR-Fast"):
        res = run_sr_family(model_name, split.X_train_raw, X_tr, X_te, split.y_train, split.y_test, disc_mask, seed)
    elif model_name in DL_MODELS:
        res = run_dl_baseline(model_name, X_tr, X_te, split.y_train, seed, epochs=dl_epochs)
    else:
        res = run_classical_baseline(model_name, X_tr, X_te, split.y_train, seed)

    y_pred = np.asarray(res["y_pred"], dtype=int).ravel()
    cm = confusion_matrix(split.y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    extra = dict(res.get("extra", {}))
    npz_payload = {"y_true": split.y_test.astype(np.int16), "y_pred": y_pred.astype(np.int16)}
    for k in ("hard_mask", "raw_pred", "fg_pred"):
        if k in extra:
            npz_payload[k] = np.asarray(extra.pop(k))

    record = {
        "dataset": ds_key,
        "display_name": split.display_name,
        "n_train": int(len(split.y_train)),
        "n_test": int(len(split.y_test)),
        "n_features": int(X_tr.shape[1]),
        "n_cat_cols": int(disc_mask.sum()),
        "seed": seed,
        "model": model_name,
        "ACC": float(accuracy_score(split.y_test, y_pred)),
        "PRE": float(precision_score(split.y_test, y_pred, zero_division=0)),
        "RE": float(recall_score(split.y_test, y_pred, zero_division=0)),
        "FPR": fpr,
        "F1": float(f1_score(split.y_test, y_pred, zero_division=0)),
        "fit_seconds": float(res["fit_seconds"]),
        "predict_seconds": float(res["predict_seconds"]),
        "device": str(res["device"]),
        "confusion_matrix": cm.tolist(),
        "extra": extra,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    pred_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_npz, **npz_payload)
    tmp_json = ckpt_json.with_suffix(".json.tmp")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    tmp_json.replace(ckpt_json)
    record["skipped"] = False
    return record


def aggregate_results(out_dir: Path) -> None:
    ckpt_dir = out_dir / "checkpoints"
    files = sorted(ckpt_dir.glob("*.json"))
    if not files:
        print(f"[Aggregate] No checkpoints in {ckpt_dir}", flush=True)
        return

    rows, diag_rows = [], []
    cm_store: Dict[str, Dict[str, Any]] = {}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            r = json.load(f)
        rows.append({
            k: r[k]
            for k in (
                "dataset", "display_name", "n_train", "n_test", "n_features",
                "seed", "model", "ACC", "PRE", "RE", "FPR", "F1",
                "fit_seconds", "predict_seconds", "device",
            )
        })
        ex = r.get("extra", {}) or {}
        if "routed_rate" in ex:
            diag_rows.append({
                "dataset": r["dataset"],
                "display_name": r["display_name"],
                "seed": r["seed"],
                "model": r["model"],
                "routed_rate": ex.get("routed_rate"),
                "threshold": ex.get("threshold"),
                "err_low_raw": ex.get("err_low_raw"),
                "err_low_fg": ex.get("err_low_fg"),
                "err_high_raw": ex.get("err_high_raw"),
                "err_high_fg": ex.get("err_high_fg"),
                "err_sr_all": ex.get("err_sr_all"),
                "err_matched_random": ex.get("err_matched_random"),
                "oof_fit_seconds": ex.get("oof_fit_seconds"),
                "raw_fit_seconds": ex.get("raw_fit_seconds"),
                "fg_fit_seconds": ex.get("fg_fit_seconds"),
            })
        ds_b = cm_store.setdefault(r["dataset"], {})
        m_b = ds_b.setdefault(r["model"], {"display_name": r["display_name"], "class_names": IDS_META[r["dataset"]]["class_names"], "per_seed": {}})
        m_b["per_seed"][str(r["seed"])] = r["confusion_matrix"]

    for ds_key, mdict in cm_store.items():
        for mname, info in mdict.items():
            mats = [np.asarray(m, dtype=int) for m in info["per_seed"].values()]
            info["sum_cm"] = np.sum(mats, axis=0).tolist()
            info["n_seeds"] = len(mats)

    raw_df = pd.DataFrame(rows).sort_values(["dataset", "model", "seed"]).reset_index(drop=True)
    raw_df.to_csv(out_dir / "ids_raw.csv", index=False, encoding="utf-8-sig")

    summary = (
        raw_df.groupby(["dataset", "display_name", "model"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            ACC_mean=("ACC", "mean"),
            ACC_std=("ACC", "std"),
            PRE_mean=("PRE", "mean"),
            PRE_std=("PRE", "std"),
            RE_mean=("RE", "mean"),
            RE_std=("RE", "std"),
            FPR_mean=("FPR", "mean"),
            FPR_std=("FPR", "std"),
            F1_mean=("F1", "mean"),
            F1_std=("F1", "std"),
            fit_sec_mean=("fit_seconds", "mean"),
            pred_sec_mean=("predict_seconds", "mean"),
            device=("device", "first"),
        )
    )
    ds_ord = {d: i for i, d in enumerate(DEFAULT_DATASETS)}
    m_ord = {m: i for i, m in enumerate(ALL_MODELS)}
    summary["_d"] = summary["dataset"].map(lambda x: ds_ord.get(x, 99))
    summary["_m"] = summary["model"].map(lambda x: m_ord.get(x, 99))
    summary = summary.sort_values(["_d", "_m"]).drop(columns=["_d", "_m"]).reset_index(drop=True)
    summary.to_csv(out_dir / "ids_summary.csv", index=False, encoding="utf-8-sig")

    macro = (
        summary.groupby("model", as_index=False)
        .agg(
            ACC_macro=("ACC_mean", "mean"),
            PRE_macro=("PRE_mean", "mean"),
            RE_macro=("RE_mean", "mean"),
            FPR_macro=("FPR_mean", "mean"),
            F1_macro=("F1_mean", "mean"),
            fit_sec_macro=("fit_sec_mean", "mean"),
            pred_sec_macro=("pred_sec_mean", "mean"),
        )
    )
    macro["_m"] = macro["model"].map(lambda x: m_ord.get(x, 99))
    macro = macro.sort_values("_m").drop(columns=["_m"]).reset_index(drop=True)
    macro.to_csv(out_dir / "ids_macro3.csv", index=False, encoding="utf-8-sig")

    if diag_rows:
        diag_df = pd.DataFrame(diag_rows).sort_values(["dataset", "model", "seed"])
        diag_df.to_csv(out_dir / "ids_routing_diagnostics_raw.csv", index=False, encoding="utf-8-sig")
        diag_sum = diag_df.groupby(["dataset", "display_name", "model"], as_index=False).mean(numeric_only=True).drop(columns=["seed"])
        diag_sum["_d"] = diag_sum["dataset"].map(lambda x: ds_ord.get(x, 99))
        diag_sum = diag_sum.sort_values("_d").drop(columns=["_d"]).reset_index(drop=True)
        diag_sum.to_csv(out_dir / "ids_routing_diagnostics.csv", index=False, encoding="utf-8-sig")

    with open(out_dir / "ids_confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(cm_store, f, indent=2, ensure_ascii=False)

    print("\n=== IDS 3-DATASET BENCHMARK SUMMARY ===", flush=True)
    cols = ["display_name", "model", "n_seeds", "ACC_mean", "PRE_mean", "RE_mean", "FPR_mean", "F1_mean", "fit_sec_mean", "pred_sec_mean"]
    print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print("\n=== IDS 3-DATASET MACRO AVERAGE ===", flush=True)
    print(macro.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Network Intrusion Detection 3-Dataset Benchmark")
    p.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, choices=DEFAULT_DATASETS)
    p.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--dl-epochs", type=int, default=20)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--raw-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=str(THIS_DIR.parent / "results_ids"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate_results(out_dir)
        return

    dl_epochs = 3 if args.smoke else args.dl_epochs
    print(
        f"[Config] host={platform.node()} datasets={args.datasets} models={args.models} "
        f"seeds={args.seeds} dl_epochs={dl_epochs} workers={args.workers} resume={args.resume} smoke={args.smoke}",
        flush=True,
    )

    cpu_tasks, dl_tasks = [], []
    # Submit longest CPU tasks first (FGSVM & SR-Fast on UNSW/NSL) for optimal load balance!
    priority = {"FGSVM": 0, "SR-Fast": 1, "FG-sub": 2, "AdaBoost": 3}
    ds_pri = {"unsw_nb15": 0, "nsl_kdd": 1, "cic_ids2017": 2}
    for ds_key in args.datasets:
        for seed in args.seeds:
            for model_name in args.models:
                t = {
                    "dataset": ds_key,
                    "seed": seed,
                    "model": model_name,
                    "out_dir": str(out_dir),
                    "raw_dir": args.raw_dir,
                    "dl_epochs": dl_epochs,
                    "smoke": args.smoke,
                    "resume": args.resume,
                }
                if model_name in DL_MODELS:
                    dl_tasks.append(t)
                else:
                    cpu_tasks.append(t)

    cpu_tasks.sort(key=lambda t: (priority.get(t["model"], 5), ds_pri.get(t["dataset"], 5), t["seed"]))
    failures = []

    if cpu_tasks:
        n_workers = max(1, min(int(args.workers), len(cpu_tasks)))
        print(f"\n[Stage 1/2] Running {len(cpu_tasks)} CPU tasks with {n_workers} worker(s)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            fut_map = {pool.submit(run_single_task, t): t for t in cpu_tasks}
            for fut in concurrent.futures.as_completed(fut_map):
                t = fut_map[fut]
                try:
                    rec = fut.result()
                    tag = "SKIP" if rec.get("skipped") else "DONE"
                    print(
                        f"  [{tag}] {rec['dataset']:11s} s={rec['seed']} {rec['model']:9s} "
                        f"ACC={rec['ACC']:.4f} F1={rec['F1']:.4f} FPR={rec['FPR']:.4f} "
                        f"fit={rec['fit_seconds']:.2f}s pred={rec['predict_seconds']:.4f}s",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [FAIL] {t['dataset']} s={t['seed']} {t['model']}: {exc}", flush=True)
                    failures.append((t, str(exc)))

    if dl_tasks:
        print(f"\n[Stage 2/2] Running {len(dl_tasks)} DL tasks sequentially on GPU/CPU...", flush=True)
        for t in dl_tasks:
            try:
                rec = run_single_task(t)
                tag = "SKIP" if rec.get("skipped") else "DONE"
                print(
                    f"  [{tag}] {rec['dataset']:11s} s={rec['seed']} {rec['model']:9s} "
                    f"ACC={rec['ACC']:.4f} F1={rec['F1']:.4f} FPR={rec['FPR']:.4f} "
                    f"fit={rec['fit_seconds']:.2f}s pred={rec['predict_seconds']:.4f}s ({rec['device']})",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [FAIL] {t['dataset']} s={t['seed']} {t['model']}: {exc}", flush=True)
                traceback.print_exc()
                failures.append((t, str(exc)))

    aggregate_results(out_dir)
    if failures:
        print(f"\n[WARNING] {len(failures)} task(s) failed:", flush=True)
        for t, msg in failures:
            print(f"  - {t['dataset']} s={t['seed']} {t['model']}: {msg}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
