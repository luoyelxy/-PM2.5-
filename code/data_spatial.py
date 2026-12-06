"""Spatial variant: add the other stations' PM2.5 at every lookback step."""

from __future__ import annotations

import numpy as np
import pandas as pd

import data as D


def neighbor_frame(target: str, stations=D.STATIONS) -> pd.DataFrame:
    """Hourly PM2.5 of every station except ``target``, aligned on the full index."""
    idx = pd.date_range("2013-03-01", "2017-02-28 23:00", freq="h")
    cols = {}
    for st in stations:
        if st == target:
            continue
        s = D.load_station(st)["pm25"].reindex(idx)
        s = s.interpolate(method="time", limit=3, limit_area="inside")
        cols[f"nb_{st}"] = s
    nb = pd.DataFrame(cols, index=idx)
    # long outages: fall back to the cross-station median at that hour, then edges
    nb = nb.fillna(nb.median(axis=1))
    return nb.ffill().bfill()


def prepare_spatial(station: str = "Dongsi", lookback: int = 48,
                    horizons=D.HORIZONS, target_mode: str = "delta",
                    with_neighbors: bool = True) -> D.Split:
    df = D.load_station(station)
    features = list(D.FEATURE_GROUPS["full"])
    if with_neighbors:
        nb = neighbor_frame(station)
        df = df.join(nb)
        df[list(nb.columns)] = df[list(nb.columns)].astype(float)
        features += list(nb.columns)

    X, Y, ts = D.build_arrays(df, features, lookback, horizons)
    base = X[:, -1, 0].astype(np.float32)

    t0, t1, t2, t3 = D.split_bounds()
    m_tr = (ts >= t0) & (ts < t1)
    m_va = (ts >= t1) & (ts < t2)
    m_te = ts >= t3

    scaler = D.Standardizer.fit(X[m_tr])
    tgt_tr = Y[m_tr] - base[m_tr, None] if target_mode == "delta" else Y[m_tr]
    y_mean, y_std = float(tgt_tr.mean()), float(tgt_tr.std())

    return D.Split(
        Xtr=scaler.transform(X[m_tr]), Ytr=Y[m_tr],
        Xva=scaler.transform(X[m_va]), Yva=Y[m_va],
        Xte=scaler.transform(X[m_te]), Yte=Y[m_te],
        Btr=base[m_tr], Bva=base[m_va], Bte=base[m_te],
        ts_tr=ts[m_tr], ts_va=ts[m_va], ts_te=ts[m_te],
        feat_scaler=scaler, y_mean=y_mean, y_std=y_std, target_mode=target_mode,
    )
