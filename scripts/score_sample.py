#!/usr/bin/env python3
"""100 発話の出力を jacer v1.2.0 で採点し、異常な出力を数える。

使い方: python score_sample.py <正解の TSV> <出力 JSONL> [<出力 JSONL> ...] [--csv out.csv]
"""
import csv
import json
import re
import sys
from pathlib import Path

import jacer

args = sys.argv[1:]
csv_out = None
if "--csv" in args:
    i = args.index("--csv")
    csv_out = args[i + 1]
    del args[i:i + 2]
with open(args[0], encoding="utf-8", newline="") as fh:
    ref = {r["file"]: r["ref"] for r in csv.DictReader(fh, delimiter="\t")}


def loops(t):
    """同じ 6 文字以上の並びが、続けて 2 回以上出たか（空白と句読点は無視）。"""
    s = re.sub(r"[\s、。,.]", "", t)
    m = re.search(r"(.{6,}?)\1+", s)
    return bool(m)


rows = []
for p in args[1:]:
    hyp = {}
    for line in open(p, encoding="utf-8"):
        d = json.loads(line)
        if d["type"] == "utt" and d.get("round", 0) == 0:
            hyp[d["file"]] = d["text"]
    keys = [k for k in ref if hyp.get(k) is not None]
    r, h = [ref[k] for k in keys], [hyp[k] for k in keys]
    row = {"run": Path(p).stem, "n": len(keys), "missing": len(ref) - len(keys)}
    for m in jacer.METRICS:
        c = jacer.error_counts(r, h, m)
        row[m] = round(100 * c.cer, 3)
        if m == "cer_strict":
            row.update(sub=c.substitutions, dele=c.deletions, ins=c.insertions, ref_chars=c.reference_chars)
    row["empty"] = sum(not x.strip() for x in h)
    row["mojibake"] = sum("\ufffd" in x for x in h)
    row["loop"] = sum(loops(a) and not loops(b) for a, b in zip(h, r))
    rows.append(row)
    print(row)
if csv_out:
    with open(csv_out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
