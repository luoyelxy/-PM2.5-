"""Generate every figure used by the report from the experiment outputs."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import data as D

OUT = os.path.join(D.ROOT, "results")
FIG = os.path.join(D.ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

font_manager.fontManager.addfont(r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

COLORS = {
    "persistence": "#9e9e9e",
    "seasonal_naive": "#bdbdbd",
    "ridge": "#1f77b4",
    "mlp": "#ff7f0e",
    "lstm": "#d62728",
    "tcn": "#2ca02c",
}
LABELS = {
    "persistence": "持久化",
    "seasonal_naive": "日周期朴素",
    "ridge": "岭回归",
    "mlp": "MLP",
    "lstm": "LSTM",
    "tcn": "TCN",
}


def fig_pipeline():
    steps = [
        ("UCI 北京多站点\n12 站 · 4 年逐时\n420,768 条", "#e3f2fd"),
        ("数据清洗\n缺失 ≤3h 插值\n长缺口整窗剔除", "#e8f5e9"),
        ("特征工程\n污染物 5 + 气象 7\n+ 时间编码 6", "#fff3e0"),
        ("滑动窗口\n回看 48h × 19 维\n直接多步目标", "#f3e5f5"),
        ("模型\n持久化/岭回归\nMLP · LSTM · TCN", "#fce4ec"),
        ("评估\nMAE/RMSE/R²/Skill\n按步长与季节", "#e0f7fa"),
    ]
    fig, ax = plt.subplots(figsize=(13, 2.9))
    ax.set_xlim(0, 6 * 2.0)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h = 1.72, 0.56
    for i, (text, color) in enumerate(steps):
        x = i * 2.0 + 0.14
        box = FancyBboxPatch((x, 0.5 - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                             linewidth=1.1, edgecolor="#616161", facecolor=color)
        ax.add_patch(box)
        ax.text(x + w / 2, 0.5, text, ha="center", va="center", fontsize=9.5, linespacing=1.5)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, 0.5), (x + w + 0.24, 0.5),
                                         arrowstyle="-|>", mutation_scale=14, color="#616161",
                                         linewidth=1.2))
    fig.savefig(os.path.join(FIG, "fig1_pipeline.png"))
    plt.close(fig)


def fig_horizon(main: dict):
    horizons = main["horizons"]
    results = main["results"]
    order = ["persistence", "ridge", "mlp", "lstm", "tcn"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    for name in order:
        r = results[name]
        axes[0].plot(horizons, r["rmse"], marker="o", ms=4, label=LABELS[name],
                     color=COLORS[name], lw=1.8)
        skill = [1 - rm / b for rm, b in zip(r["rmse"], results["persistence"]["rmse"])]
        axes[1].plot(horizons, [s * 100 for s in skill], marker="s", ms=4,
                     label=LABELS[name], color=COLORS[name], lw=1.8)
    axes[0].set_xlabel("预测步长 / 小时")
    axes[0].set_ylabel("RMSE / (µg/m³)")
    axes[0].set_title("(a) 各步长预测误差")
    axes[0].set_xticks(horizons)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="#9e9e9e", lw=0.8, ls="--")
    axes[1].set_xlabel("预测步长 / 小时")
    axes[1].set_ylabel("相对持久化的技巧得分 / %")
    axes[1].set_title("(b) 相对持久化基线的改进")
    axes[1].set_xticks(horizons)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_horizon.png"))
    plt.close(fig)


def fig_ablation(abl: dict):
    groups = ["target", "pollutants", "meteo", "full"]
    glabel = {"target": "仅 PM2.5", "pollutants": "+污染物", "meteo": "+气象", "full": "+时间编码"}
    ridge = [np.mean(abl["feature_groups"][g]["ridge"]["rmse"]) for g in groups]
    lstm = [np.mean(abl["feature_groups"][g]["lstm"]["rmse"]) for g in groups]

    lbs = ["24", "48", "72"]
    lb_rmse = [np.mean(abl["lookback"][k]["lstm"]["rmse"]) for k in lbs]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5))
    x = np.arange(len(groups))
    axes[0].bar(x - 0.19, ridge, 0.38, label="岭回归", color=COLORS["ridge"])
    axes[0].bar(x + 0.19, lstm, 0.38, label="LSTM", color=COLORS["lstm"])
    for i, (a, b) in enumerate(zip(ridge, lstm)):
        axes[0].text(i - 0.19, a + 0.4, f"{a:.1f}", ha="center", fontsize=7.5)
        axes[0].text(i + 0.19, b + 0.4, f"{b:.1f}", ha="center", fontsize=7.5)
    axes[0].set_xticks(x, [glabel[g] for g in groups])
    axes[0].set_ylabel("平均 RMSE / (µg/m³)")
    axes[0].set_title("(a) 输入特征消融")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(lbs, lb_rmse, 0.5, color=COLORS["lstm"])
    for i, v in enumerate(lb_rmse):
        axes[1].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
    axes[1].set_xlabel("回看窗口 / 小时")
    axes[1].set_ylabel("平均 RMSE / (µg/m³)")
    axes[1].set_title("(b) 回看窗口长度")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_ablation.png"))
    plt.close(fig)


def fig_case(main: dict):
    y = np.load(os.path.join(OUT, "y_test.npy"))
    ts = np.load(os.path.join(OUT, "ts_test.npy"))
    preds = {n: np.load(os.path.join(OUT, f"pred_{n}.npy"))
             for n in ["persistence", "ridge", "lstm", "tcn"]}
    h_idx = 2  # 6-hour horizon
    target_time = ts + np.timedelta64(6, "h")
    obs = y[:, h_idx]
    order = np.argsort(obs)[::-1]
    peak = order[0]
    lo, hi = max(0, peak - 60), min(len(obs), peak + 100)
    sl = slice(lo, hi)

    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    ax.plot(target_time[sl], obs[sl], color="black", lw=1.6, label="实测 PM2.5")
    ax.plot(target_time[sl], preds["persistence"][sl, h_idx], color=COLORS["persistence"],
            lw=1.2, ls="--", label="持久化")
    ax.plot(target_time[sl], preds["ridge"][sl, h_idx], color=COLORS["ridge"], lw=1.3,
            label="岭回归")
    ax.plot(target_time[sl], preds["lstm"][sl, h_idx], color=COLORS["lstm"], lw=1.5,
            label="LSTM")
    ax.plot(target_time[sl], preds["tcn"][sl, h_idx], color=COLORS["tcn"], lw=1.3,
            label="TCN")
    ax.set_ylabel("PM2.5 / (µg/m³)")
    ax.set_xlabel("时间")
    ax.set_title("测试期最严重污染过程（提前 6 小时预测）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_case.png"))
    plt.close(fig)


def fig_transfer(trans: dict):
    rows = trans["rows"]
    stations = list(rows)
    stations.sort(key=lambda s: rows[s]["pm25_mean"])
    pers = [rows[s]["persistence_rmse_mean"] for s in stations]
    lstm = [rows[s]["lstm_rmse_mean"] for s in stations]
    y = np.arange(len(stations))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.barh(y + 0.19, pers, 0.38, color=COLORS["persistence"], label="持久化")
    ax.barh(y - 0.19, lstm, 0.38, color=COLORS["lstm"], label="源站 LSTM 零样本迁移")
    ax.set_yticks(y, stations, fontsize=8)
    ax.set_xlabel("平均 RMSE / (µg/m³)")
    ax.set_title("跨站点零样本迁移（按站点平均 PM2.5 升序）")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_transfer.png"))
    plt.close(fig)


def main():
    with open(os.path.join(OUT, "results_main.json"), encoding="utf-8") as f:
        main_res = json.load(f)
    with open(os.path.join(OUT, "results_ablation.json"), encoding="utf-8") as f:
        abl = json.load(f)
    with open(os.path.join(OUT, "results_transfer.json"), encoding="utf-8") as f:
        trans = json.load(f)

    fig_pipeline()
    fig_horizon(main_res)
    fig_ablation(abl)
    fig_case(main_res)
    fig_transfer(trans)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
