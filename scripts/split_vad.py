#!/usr/bin/env python3
"""C と D の音声を、VAD（Silero v6.2.0、CrispASR の crispasr-vad-speech-segments）で最長 25 秒に 1 回だけ区切る。

- VAD は、0.1 秒の間でも声を切り分ける。そのまま使うと言葉の途中で切れやすいので、次の決まりでまとめる
  - 先頭から順に、25 秒に収まる範囲で、いちばん長い無音の所で切る。ただし 10 秒より短い所では切らない
  - 同じ長さの無音が並んだら、後ろのほうで切る。残りが 25 秒に収まれば、そこで終わり
- 前後に最大 0.3 秒ずつ余白を残す（隣との間の半分まで。前後の区切りは重ならない）
- 元の音声は書き換えない。16kHz・モノラル・16bit に変換した写しから切り出す
- 開始・終了の時刻は元の音声のもの。VAD の時間は 1 回だけ測り、vad.json に残す
使い方: python split_vad.py <出力フォルダ> <録音> --prefix c
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from split_b import SR, load16, write16

WORK = Path.home() / "asr-bench-work"
VAD = WORK / "build-cpu/bin/crispasr-vad-speech-segments"
MODEL = WORK / "src/CrispASR/models/for-tests-silero-v6.2.0-ggml.bin"
LIMIT, SHORTEST, PAD, THREADS = 25.0, 10.0, 0.3, 4


def run_vad(wav):
    cmd = [str(VAD), "-f", str(wav), "-vm", str(MODEL), "-t", str(THREADS), "-vmsd", str(int(LIMIT) - 1), "-np"]
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall = time.perf_counter() - t
    return [(float(a), float(b)) for a, b in re.findall(r"start = ([\d.]+)s?, end = ([\d.]+)", r.stdout)], wall, cmd


def group(seg):
    out, i, room = [], 0, LIMIT - 2 * PAD
    while i < len(seg):
        fit = [j for j in range(i, len(seg)) if seg[j][1] - seg[i][0] <= room]
        if not fit:
            raise SystemExit(f"25 秒に収まらない声がある: {seg[i]}")
        if fit[-1] == len(seg) - 1:
            j = fit[-1]
        else:
            late = [j for j in fit if seg[j][1] - seg[i][0] >= SHORTEST] or fit[-1:]
            j = max(late, key=lambda k: (round(seg[k + 1][0] - seg[k][1], 2), k))
        out.append((i, j))
        i = j + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", type=Path)
    ap.add_argument("file", type=Path)
    ap.add_argument("--prefix", required=True)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    x, _, _ = load16(a.file)
    dur = len(x) / SR
    whole = a.outdir / "whole_16k.wav"
    write16(whole, x, 0, dur)
    seg, wall, cmd = run_vad(whole)
    rows, prev = [], 0.0
    groups = group(seg)
    for n, (i, j) in enumerate(groups, 1):
        s, e = seg[i][0], seg[j][1]
        before = s - seg[i - 1][1] if i else s
        after = seg[j + 1][0] - e if j + 1 < len(seg) else dur - e
        s0, e0 = max(0, s - min(PAD, before / 2)), min(dur, e + min(PAD, after / 2))
        assert s0 >= prev and e0 - s0 <= LIMIT + 1e-6
        prev = e0
        name = f"{a.prefix}{n:03d}.wav"
        write16(a.outdir / name, x, s0, e0)
        rows.append({"file": name, "source": a.file.name, "start": f"{s0:.3f}", "end": f"{e0:.3f}", "length_s": f"{e0 - s0:.3f}",
                     "speech_s": f"{sum(q[1] - q[0] for q in seg[i:j + 1]):.2f}", "gap_after_s": f"{after:.2f}", "text": ""})
        print("  ", *[rows[-1][k] for k in ("file", "start", "end", "length_s", "speech_s", "gap_after_s")])
    with open(a.outdir / "segments.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    total = sum(float(r["length_s"]) for r in rows)
    info = {"source": a.file.name, "sha256": hashlib.sha256(a.file.read_bytes()).hexdigest(), "duration_s": dur, "vad_segments": len(seg),
            "chunks": len(rows), "chunks_total_s": round(total, 3), "vad_wall_s": round(wall, 3), "vad_threads": THREADS,
            "vad_wall_note": "CPU。プロセスの起動とモデルの読み込みを含む。1 回だけ測った", "command": [Path(cmd[0]).name, *cmd[1:2], whole.name, *cmd[3:4], MODEL.name, *cmd[5:]],
            "limit_s": LIMIT, "shortest_s": SHORTEST, "pad_s": PAD, "raw": seg}
    (a.outdir / "vad.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.file.name}: {dur:.2f} 秒、VAD {len(seg)} 区間 → {len(rows)} 本、合計 {total:.1f} 秒、VAD {wall:.2f} 秒")


if __name__ == "__main__":
    main()
