#!/usr/bin/env python3
"""PDL の有無での出力例を 1 つの表にする。使い方: python3 pdl_examples.py <runs/pdl> <出力 TSV>"""
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
d = Path(sys.argv[1])
with open(REPO / "public/results/sample100.tsv", encoding="utf-8", newline="") as fh:
    ref = {r["file"]: r["ref"] for r in csv.DictReader(fh, delimiter="\t")}


def run(m, v, r):
    return {u["file"]: u["text"].strip() for u in map(json.loads, open(d / f"{m}_pdl{v}_r{r}.jsonl", encoding="utf-8")) if u["type"] == "utt"}


plain = lambda s: re.sub(r"[\s、。,.]", "", s)  # noqa: E731
rows = []
for m in ("whisper", "qwen3"):
    on, off = [run(m, 1, r) for r in (1, 2, 3)], [run(m, 0, r) for r in (1, 2, 3)]
    assert all(off[0][k] == off[1][k] == off[2][k] for k in ref)
    differ = [k for k in ref if any(plain(x[k]) != plain(off[0][k]) for x in on)]
    print(m, "3 回のどれかで、句読点と空白以外も違う発話", len(differ))
    rows += [{"model": m, "file": k, "ref": ref[k], "pdl_off": off[0][k], **{f"pdl_on_run{i + 1}": x[k] for i, x in enumerate(on)}} for k in differ]
with open(sys.argv[2], "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys(), delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
