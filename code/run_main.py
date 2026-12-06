"""Experiment 1: multi-horizon PM2.5 forecasting on one station (Dongsi)."""

from __future__ import annotations

import json
import os

import numpy as np
import torch

import baselines as B
import data as D
from train import train_forecaster

ROOT = D.ROOT
OUT = os.path.join(ROOT, "pm25", "outputs")
STATION = "Dongsi"


def summarize(tag: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    m = D.metrics(y_true, y_pred)
    m["mae_mean"] = float(np.mean(m["mae"]))
    m["rmse_mean"] = float(np.mean(m["rmse"]))
    print(f"{tag:<16} " + "  ".join(
        f"h{h}: MAE {mae:6.2f} RMSE {rmse:6.2f}" for h, mae, rmse in zip(D.HORIZONS, m["mae"], m["rmse"])))
    return m


def main():
    os.makedirs(OUT, exist_ok=True)
    split = D.prepare(STATION, target_mode="delta")
    df = D.load_station(STATION)
    print(f"station={STATION} train={len(split.Xtr)} val={len(split.Xva)} test={len(split.Xte)}")

    results = {}

    pred = B.persistence(split)
    results["persistence"] = summarize("persistence", split.Yte, pred)
    np.save(os.path.join(OUT, "pred_persistence.npy"), pred)

    pred = B.seasonal_naive(split, df)
    results["seasonal_naive"] = summarize("seasonal_naive", split.Yte, pred)
    np.save(os.path.join(OUT, "pred_seasonal_naive.npy"), pred)

    sweep = B.ridge_alpha_sweep(split)
    print("ridge alpha sweep (val RMSE):", sweep["scores"], "->", sweep["best_alpha"])
    pred = B.ridge(split, alpha=sweep["best_alpha"])
    results["ridge"] = summarize("ridge", split.Yte, pred)
    results["ridge"]["alpha"] = sweep["best_alpha"]
    np.save(os.path.join(OUT, "pred_ridge.npy"), pred)

    for name in ["mlp", "lstm", "tcn"]:
        print(f"\n=== training {name} ===", flush=True)
        r = train_forecaster(name, split, lr=3e-4, weight_decay=1e-3, epochs=30, patience=8)
        results[name] = summarize(name, split.Yte, r["pred"])
        results[name].update({k: r[k] for k in ("params", "epochs_run", "best_epoch",
                                                 "best_val_rmse", "train_seconds")})
        np.save(os.path.join(OUT, f"pred_{name}.npy"), r["pred"])
        torch.save(r["state_dict"], os.path.join(OUT, f"model_{name}.pt"))
    # skill score against persistence
    base = np.array(results["persistence"]["rmse"])
    for name, m in results.items():
        m["skill"] = [float(1 - r / b) for r, b in zip(m["rmse"], base)]

    with open(os.path.join(OUT, "results_main.json"), "w", encoding="utf-8") as f:
        json.dump({"station": STATION, "horizons": D.HORIZONS, "results": results},
                  f, ensure_ascii=False, indent=2)
    np.save(os.path.join(OUT, "y_test.npy"), split.Yte)
    np.save(os.path.join(OUT, "ts_test.npy"), split.ts_te.values)

    print("\n=== mean RMSE across horizons ===")
    for name, m in sorted(results.items(), key=lambda kv: kv[1]["rmse_mean"]):
        print(f"{name:<16} RMSE {m['rmse_mean']:6.2f}  MAE {m['mae_mean']:6.2f}  skill {np.mean(m['skill'])*100:5.1f}%")


if __name__ == "__main__":
    main()

