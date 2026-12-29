#!/usr/bin/env python3
"""B の録音を文の間の無音で切り、1 文 1 ファイル（16kHz・モノラル・16bit）にする。モデルは使わない。

- 元の録音は読むだけ。書き換えない
- 10ms ごとの音量で「声」と「無音」を分ける。しきい値は録音ごとに自動で決める
  （無音の音量 = 下位 10 %、声の音量 = 上位 10 %。その間の 35 % の高さ、ただし無音より 6 dB 以上上）
- 無音が --gap 秒（既定 1.8）以上続いた所で切る。前後に最大 0.8 秒ずつ残す（隣の文との間の半分まで。前後は重ならない）
- 前後 0.6 秒以内に声が無い、0.15 秒より短い音（クリック音など）は、声とみなさない
- 本数が合わなくても直さない。長さが目安から外れたものに印を付けて一覧にする
- 手で直すときは、直す前の番号（piece の番号）で指定する。間の無音は削らずに残し、直した所は edits.tsv に残す
    --join "16+17:理由"   16 本目から 17 本目までを 1 本につなぐ
    --drop "26:理由"      26 本目を除く
    --cut "22@255.0:理由" 22 本目のうち、録音の 255.0 秒より前の声を切り落とす（言い間違えて、最初から読み直したとき）。
                          時刻は、間の無音の中を指す。聞き比べ用に、切る前・切り落とした部分・切れ目の前後 2 秒ずつを check/ に書く
使い方: python split_b.py <出力フォルダ> <録音> [<録音の続き> ...] [--first 1] [--count 100] [--gap 1.8] [--join ...] [--drop ...] [--cut ...]
"""
import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

REPO = Path(__file__).resolve().parents[2]
SR, HOP, PAD = 16000, 160, 0.8


def load16(path):
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    clipped = int(np.sum(np.abs(x) >= 0.999))
    if sr != SR:
        x = soxr.resample(x, sr, SR, quality="VHQ")
    return x, sr, clipped


def runs(mask):
    """True が続く区間の [始まり, 終わり)"""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def split(x, gap):
    n = len(x) // HOP
    f = x[:n * HOP].reshape(n, HOP)
    db = 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-7)
    db = np.convolve(np.pad(db, 2, mode="edge"), np.ones(5) / 5, mode="valid")  # 50ms でならす
    lo, hi = np.percentile(db, 10), np.percentile(db, 90)
    thr = max(lo + 6, lo + 0.35 * (hi - lo))
    near = []  # 0.6 秒以内の音をまとめる。文頭の短い音を落とさないため
    for s, e in runs(db > thr):
        if near and (s - near[-1][1]) * 0.01 < 0.6:
            near[-1][1:] = [e, near[-1][2] + e - s]
        else:
            near.append([s, e, e - s])
    voiced = [(s, e) for s, e, v in near if v * 0.01 >= 0.15]
    out, gaps = [], []
    for a, b in voiced:
        if out and (a - out[-1][1]) * 0.01 < gap:
            gaps.append((a - out[-1][1]) * 0.01)
            out[-1][1] = b
        else:
            out.append([a, b])
    between = [(out[i + 1][0] - out[i][1]) * 0.01 for i in range(len(out) - 1)]
    parts = [(a * 0.01, b * 0.01) for a, b in voiced]
    return [(a * 0.01, b * 0.01) for a, b in out], parts, dict(silence_db=round(lo, 1), voice_db=round(hi, 1), thr_db=round(thr, 1),
                                                               max_inner=max(gaps, default=0), min_between=min(between, default=0))


def write16(path, x, s, e):
    pcm = np.clip(np.round(x[int(s * SR):int(e * SR)] * 32767), -32768, 32767).astype(np.int16)
    sf.write(path, pcm, SR, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", type=Path)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--first", type=int, default=1, help="最初の文の番号")
    ap.add_argument("--count", type=int, default=100, help="読んだはずの文の数")
    ap.add_argument("--gap", type=float, default=1.8)
    ap.add_argument("--join", action="append", default=[])
    ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--cut", action="append", default=[])
    a = ap.parse_args()
    with open(REPO / "public/terms/sentences_b.tsv", encoding="utf-8", newline="") as fh:
        sent = list(csv.DictReader(fh, delimiter="\t"))[a.first - 1:a.first - 1 + a.count]
    a.outdir.mkdir(parents=True, exist_ok=True)
    pieces, parts = [], {}
    for p in a.files:
        x, sr, clipped = load16(p)
        seg, parts[p], info = split(x, a.gap)
        print(f"{p.name}: 元 {sr} Hz、{len(x)/SR:.1f} 秒、{len(seg)} 本。無音 {info['silence_db']} dB、声 {info['voice_db']} dB、"
              f"しきい値 {info['thr_db']} dB、文の中の最長の間 {info['max_inner']:.2f} 秒、文の間の最短 {info['min_between']:.2f} 秒、音割れ {clipped} 点")
        pieces += [(p, x, s, e) for s, e in seg]
    pieces = [(p, x, s, e, e - s, str(i)) for i, (p, x, s, e) in enumerate(pieces, 1)]  # 声の長さ、直す前の番号
    raw, edits = list(pieces), []
    print(f"直す前：{len(raw)} 本 / {len(sent)} 文")

    def edit(kind, spec):
        nums, _, why = spec.partition(":")
        ids = [int(n) for n in nums.split("+")]
        assert why.strip() and all(1 <= n <= len(raw) for n in ids), f"番号か理由がおかしい: {spec}"
        assert ids == list(range(ids[0], ids[0] + len(ids))) and len(ids) >= (2 if kind == "つなぐ" else 1), spec
        assert len({raw[n - 1][0] for n in ids}) == 1, f"別の録音はつなげない: {spec}"
        q = raw[ids[0] - 1][0]
        edits.append({"source": q.name, "sha256": hashlib.sha256(q.read_bytes()).hexdigest(), "action": kind, "pieces": nums,
                      "voice": "、".join(f"{raw[n - 1][2]:.2f}-{raw[n - 1][3]:.2f}" for n in ids), "reason": why.strip()})
        return ids

    cut_off = {}  # 番号 → 切り落とした声の [始まり, 終わり]
    for spec in a.cut:
        at, _, why = spec.partition(":")
        n, t = int(at.split("@")[0]), float(at.split("@")[1])
        p, x, s, e, _, orig = raw[n - 1]
        inside = [q for q in parts[p] if s <= q[0] and q[1] <= e]
        head, rest = [q for q in inside if q[1] <= t], [q for q in inside if q[0] >= t]
        assert why.strip() and head and rest and len(head) + len(rest) == len(inside), f"時刻が無音の中にないか、理由がない: {spec}"
        cut_off[n] = (head[0][0], head[-1][1])
        raw[n - 1] = (p, x, rest[0][0], e, e - rest[0][0], orig)
        edits.append({"source": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "action": "頭を切る", "pieces": str(n),
                      "voice": f"{cut_off[n][0]:.2f}-{cut_off[n][1]:.2f}", "reason": why.strip()})

    joins, drops = [edit("つなぐ", s) for s in a.join], [n for s in a.drop for n in edit("除く", s)]
    used = [n for j in joins for n in j] + drops
    assert len(used) == len(set(used)), "同じ番号を 2 回指定している"
    assert not set(used) & set(cut_off), "つなぐ・除くと、頭を切るは、同じ番号に使えない"
    skip = set(drops) | {n for j in joins for n in j[1:]}
    head = {j[0]: j for j in joins}
    pieces = []
    for n, (p, x, s, e, v, _) in enumerate(raw, 1):
        if n in skip:
            continue
        j = head.get(n, [n])
        pieces.append((p, x, s, raw[j[-1] - 1][3], sum(raw[k - 1][4] for k in j), "+".join(map(str, j))))
    ok = len(pieces) == len(sent)
    print(f"{'一致' if ok else '不一致'}：{len(pieces)} 本 / {len(sent)} 文")
    chars = [len(re.sub(r"[\s、。]", "", s["text"])) for s in sent]
    rate = np.median([c / q[4] for c, q in zip(chars, pieces)]) if pieces else 0
    rows = []
    for i, (p, x, s, e, v, orig) in enumerate(pieces):
        # 余白は隣の音（除いた音、切り落とした音も含む）との間の半分まで
        lo = max([(q[3] + s) / 2 for q in raw if q[0] == p and q[3] <= s]
                 + [(cut_off[int(n)][1] + s) / 2 for n in [orig] if n.isdigit() and int(n) in cut_off], default=0)
        hi = min([(e + q[2]) / 2 for q in raw if q[0] == p and q[2] >= e], default=len(x) / SR)
        s0, e0 = max(lo, s - PAD), min(hi, e + PAD)
        uid = sent[i]["utt_id"] if i < len(sent) else f"extra{i + 1}"
        name = f"{uid}.wav" if ok else f"piece{i + 1:03d}.wav"  # 数が合わないときは文の番号を付けない
        write16(a.outdir / name, x, s0, e0)
        if orig.isdigit() and int(orig) in cut_off:
            c0 = max(0, cut_off[int(orig)][0] - PAD)
            (a.outdir / "check").mkdir(exist_ok=True)
            for kind, u, w in (("uncut", c0, e0), ("dropped", c0, s0), ("around", s0 - 2, s0 + 2)):
                write16(a.outdir / "check" / f"{Path(name).stem}_{kind}.wav", x, u, w)
        ratio = v * rate / chars[i] if ok else None  # つないだときは、間の無音を除いた声の長さで見る
        rows.append({"file": name, "source": p.name, "start": f"{s0:.2f}", "end": f"{e0:.2f}", "voice_s": f"{v:.2f}", "pieces": orig, "chars": chars[i] if ok else "",
                     "len_ratio": f"{ratio:.2f}" if ok else "", "check": "長さを確認" if ok and not 0.7 <= ratio <= 1.4 else "",
                     "text": sent[i]["text"] if ok else ""})
        print("  ", rows[-1]["file"], rows[-1]["start"], rows[-1]["end"], rows[-1]["voice_s"], "秒", rows[-1]["len_ratio"], "（" + orig + "）", rows[-1]["check"], rows[-1]["text"][:20])
    with open(a.outdir / "segments.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["file", "source", "pieces", "start", "end", "voice_s", "chars", "len_ratio", "check", "text"], delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(a.outdir / "edits.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["source", "sha256", "action", "pieces", "voice", "reason"], delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(edits)


if __name__ == "__main__":
    main()
