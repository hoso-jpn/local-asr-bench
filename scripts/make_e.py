#!/usr/bin/env python3
"""E（文字が出ないのが正解の音声）を 30 秒 × 20 本作る。

- 環境音・打鍵音：録音の前後 10 秒を捨て、10 秒の所から 30 秒ずつ 4 本に切る。元の録音は読むだけ
- 完全な無音：すべて 0
- 白色雑音 -50 dBFS、ピンク雑音 -30 dBFS：4 本ずつ、種 20261226 から作る。音量は RMS（振幅 1.0 を 0 dBFS とする）。
  ピンク雑音は 20 Hz〜8 kHz、パワーが周波数に反比例
- どれも 16kHz・モノラル・16bit
使い方: python make_e.py <出力フォルダ> <環境音の録音> <打鍵音の録音>
"""
import csv
import sys
from pathlib import Path

import numpy as np
from split_b import SR, load16, write16

SEC, SKIP, N, SEED = 30, 10, 4, 20261226


def noise(rng, dbfs, pink):
    n = SEC * SR
    x = rng.standard_normal(n)
    if pink:
        f = np.fft.rfftfreq(n, 1 / SR)
        gain = np.zeros_like(f)
        gain[f >= 20] = 1 / np.sqrt(f[f >= 20])
        x = np.fft.irfft(np.fft.rfft(x) * gain, n)
    return x * 10 ** (dbfs / 20) / np.sqrt(np.mean(x ** 2))


def main():
    out, room, keyboard = map(Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def put(kind, i, x, source="作った音", start=""):
        name = f"e_{kind}_{i}.wav"
        write16(out / name, x, 0, SEC)
        y, _, clipped = load16(out / name)
        assert len(y) == SEC * SR and not clipped, name
        rms = np.sqrt(np.mean(y ** 2))
        rows.append({"file": name, "kind": kind, "source": source, "start": start, "end": start + SEC if start != "" else "",
                     "rms_dbfs": f"{20 * np.log10(rms):.1f}" if rms else "-inf", "peak_dbfs": f"{20 * np.log10(abs(y).max()):.1f}" if rms else "-inf"})
        print("  ", *rows[-1].values())

    rng = np.random.default_rng(SEED)
    for i in range(1, N + 1):
        put("silence", i, np.zeros(SEC * SR))
    for i in range(1, N + 1):
        put("white", i, noise(rng, -50, False))
    for i in range(1, N + 1):
        put("pink", i, noise(rng, -30, True))
    for kind, p in (("room", room), ("keyboard", keyboard)):
        x, _, _ = load16(p)
        assert len(x) / SR >= 2 * SKIP + N * SEC, f"短い: {p}"
        for i in range(1, N + 1):
            s = SKIP + (i - 1) * SEC
            put(kind, i, x[s * SR:(s + SEC) * SR], p.name, s)
    with open(out / "segments.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
