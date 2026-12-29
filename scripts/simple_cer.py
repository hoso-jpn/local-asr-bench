#!/usr/bin/env python3
"""jacer を使わない単純な CER。jacer（Haas の開発元の道具）と傾向が変わらないかを見る。

そろえるのは NFKC、英字の大小、句読点・空白の除去だけ。数字の書き方、漢字とかなの違いは、そのまま誤りになる。
使い方: python simple_cer.py <正解の TSV（file, ref の列）> <出力 JSONL> [...] [--jacer <score_sample.py の CSV>] [--csv out.csv]
"""
import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

from rapidfuzz.distance import Levenshtein

# NFKC のあとに残る形で書く（「，」→「,」、「！」→「!」、「…」→「...」）
DROP = re.compile(r"[\s、。,.!?・:;「」『』()\[\]{}〈〉《》【】〔〕\"'“”‘’]")


def norm(s):
    return DROP.sub("", unicodedata.normalize("NFKC", s).lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--jacer", type=Path)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    with open(a.ref, encoding="utf-8", newline="") as fh:
        ref = {r["file"]: norm(r["ref"]) for r in csv.DictReader(fh, delimiter="\t")}
    jac = {}
    if a.jacer:
        with open(a.jacer, encoding="utf-8", newline="") as fh:
            jac = {r["run"]: float(r["cer_strict"]) for r in csv.DictReader(fh)}
    rows = []
    for p in a.runs:
        hyp = {d["file"]: d["text"] for d in map(json.loads, open(p, encoding="utf-8"))
               if d["type"] == "utt" and d.get("round", 0) == 0}
        missing = [k for k in ref if hyp.get(k) is None]
        assert not missing, (p, missing)
        err = sum(Levenshtein.distance(ref[k], norm(hyp[k])) for k in ref)
        n = sum(map(len, ref.values()))
        rows.append({"run": p.stem, "simple_cer": round(100 * err / n, 3), "errors": err, "ref_chars": n,
                     "jacer_strict": jac.get(p.stem, "")})
    for r in rows:
        print(r)
    if a.csv:
        with open(a.csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
