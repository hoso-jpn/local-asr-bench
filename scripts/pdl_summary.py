#!/usr/bin/env python3
"""pdl_ab.sh の結果をまとめる。使い方: python3 pdl_summary.py <runs/pdl> <出力 CSV>"""
import csv
import json
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
rows = []
for m in ("whisper", "cohere", "nano", "haas", "qwen3"):
    for v in (1, 0):
        recs = [[json.loads(x) for x in open(d / f"{m}_pdl{v}_r{r}.jsonl", encoding="utf-8")] for r in (1, 2, 3)]
        assert all(x[0]["env"]["GGML_CUDA_PDL"] == str(v) for x in recs)
        t = [x[-1]["infer_s"] for x in recs]
        txt = [{u["file"]: u["text"] for u in x if u["type"] == "utt"} for x in recs]
        same = sum(len({y[k] for y in txt}) == 1 for k in txt[0])
        rows.append({"model": m, "pdl": v, "infer_s_r1": t[0], "infer_s_r2": t[1], "infer_s_r3": t[2],
                     "median_s": statistics.median(t), "same_text_all_3_runs": same, "n": len(txt[0])})
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
