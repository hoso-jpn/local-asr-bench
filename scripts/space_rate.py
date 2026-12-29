#!/usr/bin/env python3
"""日本語の文字の間に空白が入った発話の割合を数える（空白を除く前の出力で数える）。

- 日本語の文字：ひらがな、カタカナ（長音を含む）、漢字、々・〆・ヶ
- 空白の両側がどちらも日本語の文字のときだけ数える。英数字や句読点に接する空白は数えない
使い方: python space_rate.py <出力 CSV> <run の jsonl> ...
"""
import csv
import json
import re
import sys
from pathlib import Path

JA = "\u3041-\u309f\u30a1-\u30fa\u30fc-\u30ff\uff66-\uff9f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆〇"
GAP = re.compile(f"(?<=[{JA}])\\s+(?=[{JA}])")
assert GAP.search("見 出す") and GAP.search("あ　い")
assert not any(GAP.search(x) for x in ("第 3 回", "GPU の", "です。 次", "AI と", "3 つ"))

if __name__ == "__main__":
    rows = []
    for p in map(Path, sys.argv[2:]):
        t = [d["text"] for d in map(json.loads, open(p, encoding="utf-8")) if d["type"] == "utt" and d.get("round", 0) == 0]
        c = [len(GAP.findall(x)) for x in t]
        rows.append({"run": p.stem, "utterances": len(t), "with_space": sum(x > 0 for x in c),
                     "rate_pct": round(100 * sum(x > 0 for x in c) / len(t), 1), "spaces": sum(c),
                     "example": next((x[max(0, m.start() - 8):m.end() + 8] for x in t if (m := GAP.search(x))), "")})
        print(rows[-1])
    with open(sys.argv[1], "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
