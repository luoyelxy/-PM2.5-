"""Experiment 4: spatial transfer - a Dongsi-trained model applied to other stations."""

from __future__ import annotations

import json
import os

import numpy as np
import torch

import baselines as B
import data as D
from models import LSTMForecaster
from train import predict

OUT = os.path.join(D.ROOT, "results")
SOURCE = "Dongsi"


def main():
    src = D.prepare(SOURCE)
    lookback, n_feat = src.Xtr.shape[1], src.Xtr.shape[2]
    n_out = src.Ytr.shape[1]

    model = LSTMForecaster(n_feat, n_out, hidden=64, layers=2)
    model.load_state_dict(torch.load(os.path.join(OUT, "model_lstm.pt"), weights_only=True))
    model.eval()

    # ridge trained on the source station, same protocol as the main run
    Xtr = src.Xtr.reshape(len(src.Xtr), -1).astype(np.float64)
    Ytr = D.target_of(src.Ytr, src.Btr, src.target_mode)
    Ytr = (Ytr - src.y_mean) / src.y_std
    XtX = Xtr.T @ Xtr
    XtX[np.diag_indices_from(XtX)] += 10.0
    W = np.linalg.solve(XtX, Xtr.T @ Ytr.astype(np.float64))

    rows = {}
    for station in D.STATIONS:
        sp = D.prepare(station, feat_scaler=src.feat_scaler,
                       y_stats=(src.y_mean, src.y_std))
        pred_lstm = D.restore_target(
            predict(model, sp.Xte) * src.y_std + src.y_mean, sp.Bte, "delta")
        pred_ridge = D.restore_target(
            (sp.Xte.reshape(len(sp.Xte), -1).astype(np.float64) @ W) * src.y_std + src.y_mean,
            sp.Bte, "delta")
        pred_pers = B.persistence(sp)

        m_lstm = D.metrics(sp.Yte, pred_lstm)
        m_ridge = D.metrics(sp.Yte, pred_ridge)
        m_pers = D.metrics(sp.Yte, pred_pers)
        rows[station] = {
            "n_test": int(len(sp.Yte)),
            "pm25_mean": float(np.nanmean(sp.Yte)),
            "lstm_rmse_mean": float(np.mean(m_lstm["rmse"])),
            "ridge_rmse_mean": float(np.mean(m_ridge["rmse"])),
            "persistence_rmse_mean": float(np.mean(m_pers["rmse"])),
            "lstm_skill": float(1 - np.mean(m_lstm["rmse"]) / np.mean(m_pers["rmse"])),
            "ridge_skill": float(1 - np.mean(m_ridge["rmse"]) / np.mean(m_pers["rmse"])),
            "lstm": m_lstm,
            "ridge": m_ridge,
        }
        print(f"{station:<16} pm={rows[station]['pm25_mean']:6.1f}  "
              f"pers={rows[station]['persistence_rmse_mean']:6.2f}  "
              f"ridge={rows[station]['ridge_rmse_mean']:6.2f}  "
              f"lstm={rows[station]['lstm_rmse_mean']:6.2f}  "
              f"skill={rows[station]['lstm_skill']*100:5.1f}%", flush=True)

    with open(os.path.join(OUT, "results_transfer.json"), "w", encoding="utf-8") as f:
        json.dump({"source": SOURCE, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("done")


if __name__ == "__main__":
    main()
