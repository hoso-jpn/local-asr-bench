#!/usr/bin/env python3
"""Haas のヒントの強さを、FLEURS の dev だけで決める（A・B・C は使わない）。1 回目の選び方で、あとで haas_boost_retry.py で選び直した。

決まり（動かす前に固定）
- 強さ 1、1.5、2、3、4、5 を試す
- 合格：CER strict の悪化がヒントなしから 0.3 ポイント以内で、「出ない 10 語」が 1 度も出ない
- 合格の中から、対象語の正答率が最も高いもの。同点なら弱いほう。合格が無ければ既定の 2
- 正答率：正解文に語が出た回数のうち、出力にも出た回数（発話ごと。空白を除いて照合）
使い方: python pick_haas_boost.py <作業フォルダ> <dev_list.tsv> <出力フォルダ>
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import jacer

REPO = Path(__file__).resolve().parents[2]
BOOSTS = ["1", "1.5", "2", "3", "4", "5"]
MAX_WORSE, DEFAULT = 0.3, "2"
work, lst, outdir = map(Path, sys.argv[1:4])


def tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


hints = tsv(REPO / "public/results/haas_boost_hints.tsv")
joined = ",".join(h["word"] for h in hints)
present = [h["word"] for h in hints if h["kind"] == "出る語"]
absent = [h["word"] for h in hints if h["kind"] != "出る語"]
ref = {r["file"]: r["ref"] for r in tsv(lst)}
strip = lambda s: re.sub(r"\s", "", s)  # noqa: E731
rows = []
for b in ["なし", *BOOSTS]:
    out = outdir / f"haas_dev_{'none' if b == 'なし' else b}.jsonl"
    if not out.exists():
        cmd = [sys.executable, str(REPO / "public/scripts/run_crispasr.py"), "--work", str(work), "--model", "haas", "--device", "gpu",
               "--list", str(lst), "--audio-dir", str(work / "data/fleurs/wav16_dev"), "--out", str(out)]
        if b != "なし":
            cmd += ["--field", f"hotwords={joined}", "--field", f"hotwords_boost={b}"]
        subprocess.run(cmd, check=True)
    hyp = {d["file"]: d["text"] for d in map(json.loads, open(out, encoding="utf-8")) if d["type"] == "utt"}
    assert set(hyp) == set(ref) and None not in hyp.values()
    keys = list(ref)
    c = jacer.error_counts([ref[k] for k in keys], [hyp[k] for k in keys], "cer_strict")
    n = ok = 0
    for k in keys:
        r, h = strip(ref[k]), strip(hyp[k])
        for w in present:
            n += r.count(w)
            ok += min(r.count(w), h.count(w))
    false = {w: sum(strip(hyp[k]).count(w) for k in keys) for w in absent}
    rows.append({"boost": b, "cer_strict": round(100 * c.cer, 3), "ins": c.insertions, "del": c.deletions, "sub": c.substitutions,
                 "words_ok": ok, "words_total": n, "false_hits": sum(false.values()),
                 "false_words": "・".join(w for w in absent if false[w])})
base = rows[0]
for r in rows:
    r["cer_diff"] = round(r["cer_strict"] - base["cer_strict"], 3)
    r["pass"] = "" if r is base else int(r["cer_diff"] <= MAX_WORSE and r["false_hits"] == 0)
    print(r)
ok = [r for r in rows[1:] if r["pass"]]
pick = min(ok, key=lambda r: (-r["words_ok"], float(r["boost"])))["boost"] if ok else DEFAULT
for r in rows:
    r["picked"] = int(r["boost"] == pick)
with open(REPO / "public/results/haas_boost_dev.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("採用する強さ:", pick, "" if ok else "（合格なし。既定）")
