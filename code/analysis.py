"""Extra analyses for the discussion: seasonal / peak-level error and ridge weights."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import baselines as B
import data as D

OUT = os.path.join(D.ROOT, "results")


def rmse(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    split = D.prepare("Dongsi", target_mode="delta")
    ts = pd.DatetimeIndex(split.ts_te)
    y = split.Yte
    preds = {n: np.load(os.path.join(OUT, f"pred_{n}.npy"))
             for n in ["persistence", "ridge", "mlp", "lstm", "tcn"]}
    preds["ensemble"] = np.mean([preds["ridge"], preds["lstm"], preds["tcn"]], axis=0)

    h = 2  # 6-hour horizon
    obs = y[:, h]
    target_time = ts + pd.Timedelta(hours=D.HORIZONS[h])

    heating = ((target_time.month >= 11) | (target_time.month <= 3))
    out = {"seasonal": {}, "levels": {}, "ensemble": {}}

    print("=== heating vs non-heating (h=6) ===")
    for name, p in preds.items():
        r_heat = rmse(obs, p[:, h], heating)
        r_warm = rmse(obs, p[:, h], ~heating)
        out["seasonal"][name] = {"heating": r_heat, "non_heating": r_warm}
        print(f"{name:12s} heating {r_heat:6.2f}  non-heating {r_warm:6.2f}")

    print("\n=== error by observed level (h=6) ===")
    bins = [(0, 35), (35, 75), (75, 150), (150, 10000)]
    labels = ["<35", "35-75", "75-150", ">150"]
    header = "model        " + "".join(f"{lab:>9}" for lab in labels) + f"{'n':>8}"
    print(header)
    for name, p in preds.items():
        row = []
        for lo, hi in bins:
            m = (obs >= lo) & (obs < hi)
            row.append(rmse(obs, p[:, h], m))
        out["levels"][name] = dict(zip(labels, row))
        print(f"{name:12s} " + "".join(f"{v:9.2f}" for v in row) + f"{len(obs):8d}")
    counts = [int(((obs >= lo) & (obs < hi)).sum()) for lo, hi in bins]
    out["level_counts"] = dict(zip(labels, counts))
    print("counts      " + "".join(f"{c:9d}" for c in counts))

    # ensemble skill
    base = np.array([rmse(y[:, j], preds["persistence"][:, j]) for j in range(y.shape[1])])
    ens = np.array([rmse(y[:, j], preds["ensemble"][:, j]) for j in range(y.shape[1])])
    out["ensemble"] = {"rmse": ens.tolist(), "skill": (1 - ens / base).tolist(),
                       "mean_rmse": float(ens.mean())}
    print("\nensemble per-horizon RMSE", np.round(ens, 2), "mean", round(float(ens.mean()), 2))

    # ridge weights, most recent hour, horizon 24
    W = B._ridge_fit(split, 10.0).reshape(48, D.FEATURE_GROUPS["full"].__len__(), y.shape[1])
    names = D.FEATURE_GROUPS["full"]
    w24 = W[-1, :, 4]
    order = np.argsort(np.abs(w24))[::-1][:8]
    print("\n=== ridge weights (last hour, h=24, standardized) ===")
    out["ridge_weights_h24"] = []
    for i in order:
        print(f"{names[i]:10s} {w24[i]:+.2f}")
        out["ridge_weights_h24"].append({"feature": names[i], "weight": float(w24[i])})

    with open(os.path.join(OUT, "results_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
