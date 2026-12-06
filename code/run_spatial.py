"""Experiment 5: does neighbourhood information change the ranking of models?"""

from __future__ import annotations

import json
import os

import numpy as np

import baselines as B
import data as D
from data_spatial import prepare_spatial
from train import train_forecaster

OUT = os.path.join(D.ROOT, "results")


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {"single": {}, "spatial": {}}

    for tag, kwargs in [("single", {"with_neighbors": False}),
                        ("spatial", {"with_neighbors": True})]:
        print(f"\n=== {tag} ===", flush=True)
        split = prepare_spatial("Dongsi", **kwargs)
        n_feat = split.Xtr.shape[2]
        print(f"features: {n_feat}", flush=True)

        m_ridge = D.metrics(split.Yte, B.ridge(split, alpha=10.0))
        out[tag]["ridge"] = m_ridge
        print(f"ridge mean RMSE {np.mean(m_ridge['rmse']):.2f}  h24 {m_ridge['rmse'][-1]:.2f}",
              flush=True)

        for name in ["lstm", "tcn"]:
            r = train_forecaster(name, split, lr=3e-4, weight_decay=1e-3,
                                 epochs=30, patience=8, verbose=False)
            out[tag][name] = r["test"]
            out[tag][name]["n_features"] = n_feat
            print(f"{name} mean RMSE {np.mean(r['test']['rmse']):.2f}  "
                  f"h24 {r['test']['rmse'][-1]:.2f}  ({r['train_seconds']}s)", flush=True)

        with open(os.path.join(OUT, "results_spatial.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    print("done")


if __name__ == "__main__":
    main()
