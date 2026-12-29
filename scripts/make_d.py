#!/usr/bin/env python3
"""D（速さ専用）を作る：A の発話を種 20261226 で並べ替え、1 秒の無音をはさんで、1 時間を超えるまでつなぐ。

使い方: python make_d.py <作業フォルダ>   →  data/d/d.wav（リポジトリの外）と public/results/d_manifest.tsv
そのあと split_vad.py で最長 25 秒に 1 回だけ区切る。
"""
import csv
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SEED, SR, GAP, TARGET = 20261226, 16000, 1.0, 3600
REPO = Path(__file__).resolve().parents[2]
work = Path(sys.argv[1])
with open(REPO / "public/results/fleurs_manifest.tsv", encoding="utf-8", newline="") as fh:
    rows = list(csv.DictReader(fh, delimiter="\t"))
random.Random(SEED).shuffle(rows)
parts, out, t = [], [], 0.0
for r in rows:
    if t >= TARGET:
        break
    if parts:
        parts.append(np.zeros(int(GAP * SR), np.int16))
        t += GAP
    x, sr = sf.read(work / "data/fleurs/wav16" / r["file"], dtype="int16")
    assert sr == SR and x.ndim == 1
    out.append({"file": r["file"], "start": f"{t:.4f}", "end": f"{t + len(x) / SR:.4f}"})
    parts.append(x)
    t += len(x) / SR
(work / "data/d").mkdir(parents=True, exist_ok=True)
sf.write(work / "data/d/d.wav", np.concatenate(parts), SR, subtype="PCM_16")
with open(REPO / "public/results/d_manifest.tsv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, out[0].keys(), delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(out)
print(f"{len(out)} 発話、{t:.1f} 秒")
