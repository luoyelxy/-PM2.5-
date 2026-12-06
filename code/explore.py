import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data", "PRSA", "PRSA_Data_20130301-20170228")
files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
print("station files:", len(files))

frames = []
for f in files:
    df = pd.read_csv(f)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    frames.append(df)
    print(f"{df['station'].iloc[0]:<16} rows={len(df):>6}  {df['datetime'].min()} -> {df['datetime'].max()}")

all_df = pd.concat(frames, ignore_index=True)
print("\ntotal rows:", len(all_df))
print("\nmissing rate (%):")
print((all_df.isna().mean() * 100).round(2).sort_values(ascending=False).to_string())

print("\nPM2.5 describe by station:")
print(all_df.groupby("station")["PM2.5"].describe()[["count", "mean", "std", "50%", "max"]].round(2).to_string())

print("\nwind direction values:", sorted(all_df["wd"].dropna().unique()))
print("PM2.5 overall quantiles:", np.round(all_df["PM2.5"].quantile([0.5, 0.9, 0.99, 0.999]).values, 1))

# consecutive missing run length for PM2.5
runs = []
for st, g in all_df.groupby("station"):
    g = g.sort_values("datetime")
    m = g["PM2.5"].isna().values
    best = cur = 0
    for v in m:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    runs.append((st, int(m.sum()), best))
print("\nPM2.5 missing count / longest gap:")
for st, n, b in runs:
    print(f"  {st:<16} missing={n:>5} longest_gap={b}")
