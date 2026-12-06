"""Data pipeline for the Beijing multi-site PM2.5 forecasting study.

Raw data: UCI Machine Learning Repository, Beijing Multi-Site Air Quality
(2013-03-01 .. 2017-02-28, hourly, 12 stations).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CANDIDATES = [
    os.path.join(ROOT, "data", "PRSA", "PRSA_Data_20130301-20170228"),
    os.path.join(ROOT, "data", "PRSA_Data_20130301-20170228"),
]
RAW_DIR = next((p for p in _CANDIDATES if os.path.isdir(p)), _CANDIDATES[0])

STATIONS = [
    "Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
    "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong",
]

HORIZONS = [1, 3, 6, 12, 24]

# 16-point compass -> radians
_WD_ANGLE = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5, "E": 90.0, "ESE": 112.5,
    "SE": 135.0, "SSE": 157.5, "S": 180.0, "SSW": 202.5, "SW": 225.0,
    "WSW": 247.5, "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}

FEATURE_GROUPS = {
    "target": ["pm25"],
    "pollutants": ["pm25", "pm10", "so2", "no2", "co", "o3"],
    "meteo": ["pm25", "pm10", "so2", "no2", "co", "o3", "temp", "pres", "dewp",
              "rain", "wspm", "wd_sin", "wd_cos"],
    "full": ["pm25", "pm10", "so2", "no2", "co", "o3", "temp", "pres", "dewp",
             "rain", "wspm", "wd_sin", "wd_cos",
             "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos"],
}


def load_station(station: str) -> pd.DataFrame:
    """Read one station, engineer features, and impute short gaps."""
    path = os.path.join(RAW_DIR, f"PRSA_Data_{station}_20130301-20170228.csv")
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values("datetime").set_index("datetime")

    df = df.rename(columns={
        "PM2.5": "pm25", "PM10": "pm10", "SO2": "so2", "NO2": "no2",
        "CO": "co", "O3": "o3", "TEMP": "temp", "PRES": "pres", "DEWP": "dewp",
        "RAIN": "rain", "WSPM": "wspm",
    })

    # wind direction -> unit vector (keeps the circular geometry, 2 columns)
    ang = df["wd"].map(_WD_ANGLE).astype(float) * np.pi / 180.0
    df["wd_sin"] = np.sin(ang)
    df["wd_cos"] = np.cos(ang)

    # calendar features (cyclic)
    hour = df.index.hour.values
    month = df.index.month.values
    dow = df.index.dayofweek.values
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    cols = ["pm25", "pm10", "so2", "no2", "co", "o3", "temp", "pres", "dewp",
            "rain", "wspm", "wd_sin", "wd_cos", "hour_sin", "hour_cos",
            "month_sin", "month_cos", "dow_sin", "dow_cos"]
    df = df[cols].astype(float)

    # PM2.5 is the label: only fill short outages, leave long gaps as NaN so the
    # windows touching them get dropped instead of inventing a target.
    df["pm25"] = df["pm25"].interpolate(method="time", limit=3, limit_area="inside")
    # covariates: short gaps interpolated, then edge fill
    cov = [c for c in cols if c != "pm25"]
    df[cov] = df[cov].interpolate(method="time", limit=3, limit_area="inside")
    df[cov] = df[cov].ffill().bfill()
    return df


def split_bounds():
    """Chronological split: 2.5y train, winter validation, one-year test.

    Validation deliberately sits in a winter (heating season) because the test
    year contains a winter too; a summer validation made early stopping pick
    models that were far too cautious for winter smog episodes.
    """
    return (
        pd.Timestamp("2013-03-01"), pd.Timestamp("2015-09-01"),
        pd.Timestamp("2016-03-01"), pd.Timestamp("2016-03-03"),
    )


def window_indices(index: pd.DatetimeIndex, lookback: int, horizons):
    """Anchor indices whose lookback window and all targets are fully observed."""
    H = max(horizons)
    n = len(index)
    anchors = np.arange(lookback - 1, n - H)
    return anchors


def build_arrays(df: pd.DataFrame, features: list[str], lookback: int = 48,
                 horizons=HORIZONS):
    """Return supervised arrays (X, Y, anchor timestamps).

    X: (N, lookback, F) float32
    Y: (N, len(horizons)) float32, in raw ug/m3
    """
    pm = df["pm25"].values
    Xall = df[features].values.astype(np.float32)
    n = len(df)
    H = max(horizons)
    anchors = np.arange(lookback - 1, n - H)

    ok = ~np.isnan(pm[anchors])
    for h in horizons:
        ok &= ~np.isnan(pm[anchors + h])
    ok &= ~np.isnan(Xall[anchors]).any(axis=1)
    anchors = anchors[ok]

    # sliding windows (view then copy)
    idx = anchors[:, None] + np.arange(-lookback + 1, 1)[None, :]
    X = Xall[idx]
    Y = np.stack([pm[anchors + h] for h in horizons], axis=1).astype(np.float32)

    # an anchor is usable only if the whole lookback window is observed
    win_ok = ~np.isnan(X).any(axis=(1, 2))
    return X[win_ok], Y[win_ok], df.index[anchors[win_ok]]


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        flat = X.reshape(-1, X.shape[-1])
        mean = flat.mean(0)
        std = flat.std(0)
        std[std < 1e-6] = 1.0
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


def masked_rmse(y_true, y_pred):
    m = ~np.isnan(y_true)
    return float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2)))


@dataclass
class Split:
    Xtr: np.ndarray
    Ytr: np.ndarray
    Xva: np.ndarray
    Yva: np.ndarray
    Xte: np.ndarray
    Yte: np.ndarray
    Btr: np.ndarray
    Bva: np.ndarray
    Bte: np.ndarray
    ts_tr: pd.DatetimeIndex
    ts_va: pd.DatetimeIndex
    ts_te: pd.DatetimeIndex
    feat_scaler: Standardizer
    y_mean: float
    y_std: float
    target_mode: str = "delta"


def prepare(station: str = "Dongsi", features: list[str] | None = None,
            lookback: int = 48, horizons=HORIZONS,
            feat_scaler: Standardizer | None = None,
            y_stats: tuple[float, float] | None = None,
            target_mode: str = "delta") -> Split:
    """Load one station and return chronologically split, standardized arrays.

    ``target_mode='delta'`` models ``y(t+h) - y(t)`` (the increment over the last
    observed value, i.e. relative to persistence); ``'raw'`` models ``y(t+h)``.
    ``feat_scaler`` / ``y_stats`` let a model trained on one station be applied to
    another without refitting on the target station (transfer evaluation).
    """
    features = features or FEATURE_GROUPS["full"]
    df = load_station(station)
    X, Y, ts = build_arrays(df, features, lookback, horizons)
    base = X[:, -1, 0].astype(np.float32)  # raw pm25 at the anchor time

    t0, t1, t2, t3 = split_bounds()
    m_tr = (ts >= t0) & (ts < t1)
    m_va = (ts >= t1) & (ts < t2)
    m_te = ts >= t3

    scaler = feat_scaler or Standardizer.fit(X[m_tr])
    tgt_tr = Y[m_tr] - base[m_tr, None] if target_mode == "delta" else Y[m_tr]
    y_mean, y_std = y_stats if y_stats is not None else (
        float(tgt_tr.mean()), float(tgt_tr.std()))

    return Split(
        Xtr=scaler.transform(X[m_tr]), Ytr=Y[m_tr],
        Xva=scaler.transform(X[m_va]), Yva=Y[m_va],
        Xte=scaler.transform(X[m_te]), Yte=Y[m_te],
        Btr=base[m_tr], Bva=base[m_va], Bte=base[m_te],
        ts_tr=ts[m_tr], ts_va=ts[m_va], ts_te=ts[m_te],
        feat_scaler=scaler, y_mean=y_mean, y_std=y_std, target_mode=target_mode,
    )


def target_of(Y: np.ndarray, base: np.ndarray, mode: str) -> np.ndarray:
    """Raw label space -> modeled target space (increment or absolute value)."""
    return (Y - base[:, None]) if mode == "delta" else Y


def restore_target(raw_pred: np.ndarray, base: np.ndarray, mode: str) -> np.ndarray:
    """Modeled target space -> ug/m3."""
    return (base[:, None] + raw_pred) if mode == "delta" else raw_pred


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE / RMSE / R2 per horizon (columns of Y)."""
    out = {"mae": [], "rmse": [], "r2": []}
    for j in range(y_true.shape[1]):
        yt, yp = y_true[:, j], y_pred[:, j]
        m = ~np.isnan(yt)
        yt, yp = yt[m], yp[m]
        err = yp - yt
        out["mae"].append(float(np.mean(np.abs(err))))
        out["rmse"].append(float(np.sqrt(np.mean(err ** 2))))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        out["r2"].append(float(1 - ss_res / ss_tot))
    return out
