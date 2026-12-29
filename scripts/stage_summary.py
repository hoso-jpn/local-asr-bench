#!/usr/bin/env python3
"""stage_probe.so の記録から、1 発話の時間を 前処理・エンコーダ・デコード・後処理 に分ける。全モデル同じ方法。

- 前処理：依頼を送ってから、最初の計算グラフが始まるまで（音声の読み込み、メル変換）
- エンコーダ：最初のグラフの始まりから、エンコーダのグラフ（下の数）の終わりまで
- デコード：そこから、最後のグラフの終わりまで
- 後処理：最後のグラフの終わりから、返事が届くまで
各段階のうち「GPU」は CUDA に載ったグラフの実行時間、「CPU」は残り（グラフの外の処理。待ちや通信も含む）。
1 本目は準備運転として除く。
使い方: python stage_summary.py <出力 CSV> <run の jsonl> ...（同じ名前の .tsv に記録があること）
"""
import csv
import json
import sys
from pathlib import Path

# エンコーダに数える、先頭のグラフの数。whisper は畳み込み・本体・交差注意の準備、Cohere は本体・交差注意の準備
ENC = {"whisper": 3, "cohere": 2, "nano": 2, "haas": 1, "qwen3": 1}
rows = []
for p in map(Path, sys.argv[2:]):
    d = [json.loads(x) for x in open(p, encoding="utf-8")]
    model, utts = d[0]["model"], [x for x in d if x["type"] == "utt"][1:]
    g = [(float(a), float(b), int(n), int(gpu), int(cpu)) for a, b, n, gpu, cpu, _ in
         (x.rstrip("\n").split("\t") for x in open(p.with_suffix(".tsv"), encoding="utf-8"))]
    s = {k: [0.0, 0.0] for k in ("pre", "enc", "dec", "post")}
    cpu_nodes = 0
    for u in utts:
        t0, t1 = u["t_start"], u["t_start"] + u["infer_s"]
        x = [r for r in g if t0 <= r[0] < t1]
        k = ENC[model]
        assert len(x) > k, (model, u["file"])
        cpu_nodes += sum(r[4] for r in x)
        cut = {"pre": (t0, x[0][0], []), "enc": (x[0][0], x[k - 1][1], x[:k]), "dec": (x[k - 1][1], x[-1][1], x[k:]), "post": (x[-1][1], t1, [])}
        for name, (a, b, gr) in cut.items():
            on_gpu = sum(r[1] - r[0] for r in gr if r[3])
            s[name][0] += on_gpu
            s[name][1] += b - a - on_gpu
    n = len(utts)
    total = 1000 * sum(u["infer_s"] for u in utts) / n
    row = {"run": p.stem, "model": model, "n": n, "total_ms": round(total, 1)}
    for name, (a, b) in s.items():
        row[f"{name}_gpu_ms"], row[f"{name}_cpu_ms"] = round(1000 * a / n, 1), round(1000 * b / n, 1)
    row["cpu_share_pct"] = round(100 * sum(1000 * v[1] / n for v in s.values()) / total, 1)
    row["cpu_graph_nodes"] = cpu_nodes
    rows.append(row)
    print(row)
with open(sys.argv[1], "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
