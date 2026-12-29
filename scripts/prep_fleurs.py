#!/usr/bin/env python3
"""FLEURS ja_jp test を 16kHz・モノラル・16bit WAV にし、100 発話を選ぶ。

元の音声は書き換えない。音声は作業フォルダに置き、一覧だけを public/results に置く。
使い方: python prep_fleurs.py <作業フォルダ>
"""
import csv
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SEED = 20261226
N = 100
REPO = Path(__file__).resolve().parents[2]
work = Path(sys.argv[1])
src = work / "data/fleurs/audio/test"
dst = work / "data/fleurs/wav16"
dst.mkdir(parents=True, exist_ok=True)

rows = []
clipped = 0
for line in (work / "data/fleurs/test.tsv").read_text(encoding="utf-8").splitlines():
    f = line.split("\t")
    x, sr = sf.read(src / f[1], dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        x = soxr.resample(x, sr, 16000, quality="VHQ")
    clipped += int(np.sum(np.abs(x) > 1.0))
    # ディザなしで丸める（何度作っても同じバイトになる）
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    sf.write(dst / f[1], pcm, 16000, subtype="PCM_16")
    rows.append({"sentence_id": f[0], "file": f[1], "seconds": f"{len(pcm)/16000:.3f}",
                 "source_sr": sr, "sha256": hashlib.sha256((dst / f[1]).read_bytes()).hexdigest(), "ref": f[2]})

rows.sort(key=lambda r: r["file"])
out = REPO / "public/results"


def write(path, items):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys(), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(items)


write(out / "fleurs_manifest.tsv", rows)
sample = sorted(random.Random(SEED).sample(rows, N), key=lambda r: r["file"])
write(out / "sample100.tsv", sample)
sec = [float(r["seconds"]) for r in rows]
s100 = [float(r["seconds"]) for r in sample]
print(f"all {len(rows)} utt {sum(sec)/3600:.3f} h max {max(sec):.1f}s over25 {sum(s>25 for s in sec)} over30 {sum(s>30 for s in sec)} "
      f"over35 {sum(s>35 for s in sec)} clipped_samples {clipped} source_sr {sorted({r['source_sr'] for r in rows})}")
print(f"sample seed={SEED} n={N} {sum(s100):.0f}s max {max(s100):.1f}s over30 {sum(s>30 for s in s100)}")
