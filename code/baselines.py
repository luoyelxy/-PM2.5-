"""Non-neural baselines: persistence, seasonal naive, and ridge regression."""

from __future__ import annotations

import numpy as np
import pandas as pd

import data as D


def persistence(split: D.Split) -> np.ndarray:
    """y_hat(t+h) = PM2.5(t): the last observed value, repeated for every horizon."""
    return np.repeat(split.Bte[:, None], split.Yte.shape[1], axis=1)


def seasonal_naive(split: D.Split, df: pd.DataFrame, horizons=D.HORIZONS) -> np.ndarray:
    """y_hat(t+h) = PM2.5(t+h-24): the same hour one day earlier."""
    pm = df["pm25"]
    base = persistence(split)
    preds = []
    for j, h in enumerate(horizons):
        idx = split.ts_te + pd.Timedelta(hours=h - 24)
        v = pm.reindex(idx).values
        preds.append(np.where(np.isnan(v), base[:, j], v))
    return np.stack(preds, axis=1)


def _ridge_fit(split: D.Split, alpha: float):
    Xtr = split.Xtr.reshape(len(split.Xtr), -1).astype(np.float64)
    Ytr = D.target_of(split.Ytr, split.Btr, split.target_mode)
    Ytr = (Ytr - split.y_mean) / split.y_std
    XtX = Xtr.T @ Xtr
    XtX[np.diag_indices_from(XtX)] += alpha
    return np.linalg.solve(XtX, Xtr.T @ Ytr.astype(np.float64))


def ridge(split: D.Split, alpha: float = 10.0) -> np.ndarray:
    """Direct multi-output ridge on the flattened lookback window."""
    W = _ridge_fit(split, alpha)
    Xte = split.Xte.reshape(len(split.Xte), -1).astype(np.float64)
    pred = (Xte @ W) * split.y_std + split.y_mean
    return D.restore_target(pred, split.Bte, split.target_mode)


def ridge_alpha_sweep(split: D.Split, alphas=(1, 10, 100, 1000)) -> dict:
    """Pick alpha on validation RMSE (validation data only)."""
    Xva = split.Xva.reshape(len(split.Xva), -1).astype(np.float64)
    Xtr = split.Xtr.reshape(len(split.Xtr), -1).astype(np.float64)
    Ytr = D.target_of(split.Ytr, split.Btr, split.target_mode)
    Ytr = (Ytr - split.y_mean) / split.y_std
    XtX = Xtr.T @ Xtr
    XtY = Xtr.T @ Ytr.astype(np.float64)
    results = {}
    for a in alphas:
        A = XtX.copy()
        A[np.diag_indices_from(A)] += a
        W = np.linalg.solve(A, XtY)
        pred = (Xva @ W) * split.y_std + split.y_mean
        pred = D.restore_target(pred, split.Bva, split.target_mode)
        results[a] = D.masked_rmse(split.Yva, pred)
    best = min(results, key=results.get)
    return {"scores": results, "best_alpha": best}
