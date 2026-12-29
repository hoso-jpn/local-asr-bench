#!/usr/bin/env python3
"""速さの計測の記録（bench_speed.py の JSONL）を表にする。

  summarize_speed.py <runs/speed> <出力フォルダ>
- speed_explore.csv：CPU のスレッド数の事前探索と、選んだ数（最速。差が 5 % 以内なら少ないほう）
- speed_cold.csv：Cold。3 回の中央値と、最小・最大
- speed_runs.csv：本計測の 1 回ごと
- speed_summary.csv：本計測の 3 回の中央値（値ごとの中央値）と、RTF の最小・最大
Wh は「平均 W × 処理時間 ÷ 元の音声の時間」。CPU は CPU パッケージ、GPU は GPU ボードだけで、PC 全体ではない
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ORDER = ["whisper", "cohere", "nano", "haas", "qwen3"]
CCD0 = {*range(0, 8), *range(16, 24)}


def load(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def save(p, rows):
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(p.name, len(rows))


src, dst = Path(sys.argv[1]), Path(sys.argv[2])
ex = load(src / "explore.jsonl")
rows = []
for m in ORDER:
    v = sorted((r for r in ex if r["model"] == m), key=lambda r: r["threads"])
    assert [r["threads"] for r in v] == [8, 16, 32]
    best = min(r["wall_s"] for r in v)
    pick = next(r["threads"] for r in v if r["wall_s"] <= best * 1.05)
    rows += [{"model": m, "threads": r["threads"], "audio_s": r["audio_s"], "wall_s": r["wall_s"], "rtf": r["rtf"], "cpu_cores_used": r["cpu_cores_used"],
              "slower_than_best_pct": round(100 * (r["wall_s"] / best - 1), 1), "chosen": int(r["threads"] == pick)} for r in v]
save(dst / "speed_explore.csv", rows)
chosen = {r["model"]: r["threads"] for r in rows if r["chosen"]}

cold = defaultdict(list)
for r in load(src / "cold.jsonl"):
    assert r["got_text"]
    cold[r["device"], r["model"], r["weights_cached_pct"] > 50].append(r)
rows = []
for d in ("gpu", "cpu"):
    for m in ORDER:
        for c in (False, True):
            v = cold[d, m, c]
            f = [r["first_text_s"] for r in v]
            rows.append({"device": d, "model": m, "threads": v[0]["threads"], "weights_in_cache": int(c), "n": len(v), "ready_s": round(median(r["ready_s"] for r in v), 3),
                         "first_text_s": round(median(f), 3), "first_text_min": min(f), "first_text_max": max(f)})
save(dst / "speed_cold.csv", rows)

if not (src / "main.jsonl").exists():
    raise SystemExit("本計測はまだ")
runs = []
for r in load(src / "main.jsonl"):
    h = r["wall_s"] / r["audio_s"]
    on = {int(k): v for k, v in r["logical_cpus"].items()}
    n = sum(on.values()) or 1
    runs.append({k: r[k] for k in ("device", "model", "run", "at", "threads", "segments", "audio_s", "chunks_s", "wall_s", "cut_off", "rtf", "rtf_chunks")} | {
        "gpu_w": r["gpu_w"], "cpu_w": r["cpu_w"], "gpu_wh_per_h": round(r["gpu_w"] * h, 3), "cpu_wh_per_h": round(r["cpu_w"] * h, 3),
        "gpu_util_mean": r["gpu_util_mean"], "vram_mib": r["gpu_mem_mib"], "ram_mib": r["rss_peak_mib"], "pcie_rx_mb_s": r["pcie_rx_mb_s"], "pcie_tx_mb_s": r["pcie_tx_mb_s"],
        "cpu_cores_used": r["cpu_cores_used"], "other_cores_used": r["other_cores_used"], "logical_cpus_seen": len(on),
        "ccd0_pct": round(100 * sum(v for k, v in on.items() if k in CCD0) / n), "server_on_gpu": int(r["server_on_gpu"])})
save(dst / "speed_runs.csv", runs)
rows = []
for d in ("gpu", "cpu"):
    for m in ORDER:
        v = [r for r in runs if (r["device"], r["model"]) == (d, m)]
        assert len(v) == 3 and not any(r["cut_off"] for r in v) and {r["server_on_gpu"] for r in v} == {int(d == "gpu")}
        assert d == "gpu" or v[0]["threads"] == chosen[m]
        med = lambda k: round(median(r[k] for r in v), 5)
        rows.append({"device": d, "model": m, "threads": v[0]["threads"], "audio_s": v[0]["audio_s"], "wall_s": med("wall_s"), "rtf": med("rtf"), "rtf_min": min(r["rtf"] for r in v),
                     "rtf_max": max(r["rtf"] for r in v), "times_realtime": round(1 / median(r["rtf"] for r in v), 1), "rtf_chunks": med("rtf_chunks")} |
                    {k: med(k) for k in ("gpu_w", "cpu_w", "gpu_wh_per_h", "cpu_wh_per_h", "gpu_util_mean", "vram_mib", "ram_mib", "pcie_rx_mb_s", "pcie_tx_mb_s", "cpu_cores_used", "ccd0_pct")})
save(dst / "speed_summary.csv", rows)
