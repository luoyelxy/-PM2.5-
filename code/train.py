"""Training / evaluation utilities for the direct multi-horizon forecasters."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import data as D
from models import LSTMForecaster, MLP, TCNForecaster, count_params


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_model(name: str, lookback: int, n_feat: int, n_out: int) -> nn.Module:
    if name == "mlp":
        return MLP(lookback, n_feat, n_out)
    if name == "lstm":
        return LSTMForecaster(n_feat, n_out, hidden=64, layers=2)
    if name == "tcn":
        return TCNForecaster(n_feat, n_out, channels=64)
    raise ValueError(f"unknown model {name}")


def _loader(X, Y, batch_size, shuffle):
    x = torch.from_numpy(np.ascontiguousarray(X)).float()
    y = torch.from_numpy(np.ascontiguousarray(Y)).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle,
                      drop_last=False)


def predict(model, X, batch_size=1024) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size])).float()
            outs.append(model(xb).numpy())
    return np.concatenate(outs, axis=0)


def train_forecaster(name: str, split: D.Split, *, epochs: int = 40, lr: float = 1e-3,
                     batch_size: int = 256, patience: int = 6, seed: int = 42,
                     weight_decay: float = 1e-4,
                     verbose: bool = True) -> dict:
    """Train one model on the chronological split; early-stop on validation RMSE."""
    set_seed(seed)
    torch.set_num_threads(max(1, min(8, (torch.get_num_threads()))))

    lookback, n_feat = split.Xtr.shape[1], split.Xtr.shape[2]
    n_out = split.Ytr.shape[1]
    model = make_model(name, lookback, n_feat, n_out)

    y_mu, y_sd = np.float32(split.y_mean), np.float32(split.y_std)
    tr_target = D.target_of(split.Ytr, split.Btr, split.target_mode)
    tr_loader = _loader(split.Xtr, (tr_target - y_mu) / y_sd, batch_size, True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.MSELoss()

    best = {"rmse": np.inf, "state": None, "epoch": -1}
    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(xb)
        train_loss = total / len(split.Xtr)

        val_pred = predict(model, split.Xva) * y_sd + y_mu
        val_pred = D.restore_target(val_pred, split.Bva, split.target_mode)
        val_rmse = D.masked_rmse(split.Yva, val_pred)
        sched.step(val_rmse)
        history.append({"epoch": epoch, "train_mse": train_loss, "val_rmse": val_rmse})
        if verbose:
            print(f"  epoch {epoch:2d}  train_mse={train_loss:.4f}  val_rmse={val_rmse:.2f}",
                  flush=True)

        if val_rmse < best["rmse"] - 1e-4:
            best = {"rmse": val_rmse, "state": {k: v.clone() for k, v in model.state_dict().items()},
                    "epoch": epoch}
        elif epoch - best["epoch"] >= patience:
            if verbose:
                print(f"  early stop at epoch {epoch}", flush=True)
            break

    train_time = time.time() - t0
    model.load_state_dict(best["state"])
    test_pred = predict(model, split.Xte) * y_sd + y_mu
    test_pred = D.restore_target(test_pred, split.Bte, split.target_mode)
    test_metrics = D.metrics(split.Yte, test_pred)
    return {
        "model": name,
        "params": count_params(model),
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "best_val_rmse": best["rmse"],
        "train_seconds": round(train_time, 1),
        "test": test_metrics,
        "pred": test_pred,
        "history": history,
        "state_dict": model.state_dict(),
    }
