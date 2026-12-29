#!/usr/bin/env python3
"""集計の CSV から、質と速さのグラフ（PNG）を作る。使い方: python make_figures.py <public/results>"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11, "text.color": "#191919", "axes.edgecolor": "#d9d9d9", "xtick.color": "#666666", "ytick.color": "#191919",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.titlesize": 12, "axes.titlelocation": "left"})
BLUE, GRAY, INK2 = "#257de0", "#9a9a9a", "#666666"
MODELS = ["whisper", "cohere", "nano", "haas", "qwen3"]
NAME = {"whisper": "whisper-large-v3-turbo", "cohere": "Cohere 2.0", "nano": "Cohere 2.0 nano", "haas": "Haas-ja-v1.5", "qwen3": "Qwen3-ASR-1.7B"}
R = Path(sys.argv[1])
read = lambda f: list(csv.DictReader(open(R / f, encoding="utf-8")))


def dots(ax, rows, val, lo, hi, dy=0, color=BLUE, hollow=False, label=None, digits=0):
    for i, m in enumerate(MODELS):
        r, y = rows[m], i + dy
        ax.plot([float(r[lo]), float(r[hi])], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(float(r[val]), y, "o", ms=9, mfc="white" if hollow else color, mec=color if hollow else "white", mew=1.6, zorder=3, label=label if i == 0 else None)
        ax.annotate(f"{float(r[val]):.{digits}f}", (float(r[hi]), y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=10, color=INK2 if hollow else "#191919")


def frame(ax, title, xmax):
    ax.set_title(title, pad=10)
    ax.set_xlim(0, xmax)
    ax.set_ylim(4.6, -0.6)
    ax.set_yticks(range(5), [NAME[m] for m in MODELS])
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#ececec", lw=1)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharey=True)
for ax, s, t in ((axes[0, 0], "B", "B：用語の読み上げ 100 文（少ないほどよい）"), (axes[0, 1], "C", "C：原稿をもとにした発表 30 区切り（少ないほどよい）")):
    pick = lambda f: {r["model"]: r for r in read(f) if r["set"] == s}
    dots(ax, pick("judge_final.csv"), "change", "change_lo", "change_hi", -0.17, label="最終の判定（主の結果）")
    dots(ax, pick("judge_first.csv"), "change", "change_lo", "change_hi", 0.2, GRAY, True, label="最初の判定（参考）")
    frame(ax, f"意味が変わる取り違え（件）\n{t}", 112)
axes[0, 1].legend(loc="center right", frameon=False, fontsize=10, bbox_to_anchor=(1.02, 0.5))
dots(axes[1, 0], {r["model"]: r for r in read("quality_terms.csv") if r["hint"] == "none" and r["group"] == "全体"}, "rate_pct", "lo", "hi")
frame(axes[1, 0], "用語の正答率（%）\nB の用語 100 回（多いほどよい）", 100)
dots(axes[1, 1], {r["model"]: r for r in read("quality_cer.csv") if r["reference"] == "見直し後" and r["hint"] == "none" and r["set"] == "A"}, "cer_strict", "cer_strict_lo", "cer_strict_hi", digits=2)
frame(axes[1, 1], "CER（%、jacer strict）\nA：FLEURS 650 発話（少ないほどよい）", 8)
fig.text(0.01, 0.005, "点は値、横線は 95% 信頼区間（ブートストラップ）。判定は 1 人。線が重なっていても、差の検定は別（quality_pairs.csv、judge_final_pairs.csv）。", fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.5, w_pad=2)
fig.savefig(R / "fig_quality.png", dpi=160)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=True)
sp = {(r["device"], r["model"]): r for r in read("speed_summary.csv")}
for ax, d, t, x in ((axes[0], "gpu", "GPU（RTX 5090）：実時間の何倍か", 420), (axes[1], "cpu", "CPU（Ryzen 9 9950X3D2）：実時間の何倍か", 128)):
    for i, m in enumerate(MODELS):
        v = float(sp[d, m]["times_realtime"])
        ax.barh(i, v, height=0.5, color=BLUE)
        ax.annotate(f"{v:.0f}" if v >= 10 else f"{v:.1f}", (v, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=10.5)
    frame(ax, t, x)
fig.text(0.01, 0.01, "3 回の中央値。長いほど速い。2 つの図は横軸の目盛りが違う。CrispASR・F16・1 本ずつの処理での値。", fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2)
fig.savefig(R / "fig_speed.png", dpi=160)
