"""Experiments 2-3: input-feature ablation and lookback-window sensitivity."""

from __future__ import annotations

import json
import os

import numpy as np

import baselines as B
import data as D
from train import train_forecaster

OUT = os.path.join(D.ROOT, "results")
STATION = "Dongsi"


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {"feature_groups": {}, "lookback": {}, "target_mode": {}}

    def dump():
        with open(os.path.join(OUT, "results_ablation.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    print("=== feature-group ablation (ridge + lstm, delta target) ===", flush=True)
    for group, cols in D.FEATURE_GROUPS.items():
        split = D.prepare(STATION, features=cols, target_mode="delta")
        r_ridge = B.ridge(split, alpha=10.0)
        m_ridge = D.metrics(split.Yte, r_ridge)
        print(f"[{group}] ridge  mean RMSE {np.mean(m_ridge['rmse']):.2f}", flush=True)

        r = train_forecaster("lstm", split, lr=3e-4, weight_decay=1e-3, epochs=18, patience=5, verbose=False)
        print(f"[{group}] lstm   mean RMSE {np.mean(r['test']['rmse']):.2f}"
              f"  ({r['train_seconds']}s, {r['epochs_run']} ep)", flush=True)
        out["feature_groups"][group] = {
            "n_features": len(cols),
            "ridge": m_ridge,
            "lstm": r["test"],
            "lstm_train_seconds": r["train_seconds"],
        }
        dump()

    print("\n=== lookback sensitivity (lstm, full features) ===", flush=True)
    for lb in [24, 48, 72]:
        split = D.prepare(STATION, lookback=lb, target_mode="delta")
        r = train_forecaster("lstm", split, lr=3e-4, weight_decay=1e-3, epochs=18, patience=5, verbose=False)
        print(f"[lookback={lb}] lstm mean RMSE {np.mean(r['test']['rmse']):.2f}"
              f"  ({r['train_seconds']}s)", flush=True)
        out["lookback"][str(lb)] = {"lstm": r["test"],
                                    "lstm_train_seconds": r["train_seconds"]}
        dump()

    print("\n=== target parameterisation: direct value vs increment ===", flush=True)
    for mode in ["raw", "delta"]:
        split = D.prepare(STATION, target_mode=mode)
        m_ridge = D.metrics(split.Yte, B.ridge(split, alpha=10.0))
        r = train_forecaster("lstm", split, lr=3e-4, weight_decay=1e-3, epochs=18, patience=5, verbose=False)
        print(f"[{mode}] ridge {np.mean(m_ridge['rmse']):.2f}  "
              f"lstm {np.mean(r['test']['rmse']):.2f}", flush=True)
        out["target_mode"][mode] = {"ridge": m_ridge, "lstm": r["test"],
                                    "lstm_train_seconds": r["train_seconds"]}
        dump()

    print("done")


if __name__ == "__main__":
    main()


