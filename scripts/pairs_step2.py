#!/usr/bin/env python3
"""ヒントなしの 2 モデルの差と、ヒントあり − ヒントなしの差を、対にしたブートストラップで出す。

10,000 回、種 20261226。CER は A と B が発話、C が区切り。用語の正答率は用語の単位。差は（a − b）で、ポイント。
95% 信頼区間が 0 をまたがないときだけ differs = 1。文や語は出力に入れない。
使い方: python pairs_step2.py <正解文の JSON> <採点の per_utterance.csv> <出力フォルダ>  → quality_pairs.csv、hint_effect.csv
"""
import csv
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from score_judge import save
from step2_lib import MODELS, REPO, load_refs, load_runs, tsv

SEED, BOOT = 20261226, 10000


def diff(x, y):
    """x, y は [(分子, 分母)]。同じ並び。(差, 下, 上)"""
    x, y = np.array(x, float), np.array(y, float)
    p = np.random.default_rng(SEED).integers(0, len(x), (BOOT, len(x)))
    f = lambda v: 100 * v[..., 0].sum(-1) / v[..., 1].sum(-1)
    lo, hi = np.percentile(f(x[p]) - f(y[p]), [2.5, 97.5])
    return {"diff": round(float(f(x) - f(y)), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2), "differs": int(lo > 0 or hi < 0)}


def main():
    refs, out = load_refs(sys.argv[1]), Path(sys.argv[3])
    v = defaultdict(list)
    for r in csv.DictReader(open(sys.argv[2], encoding="utf-8")):
        s = {"b": "B", "c": "C"}.get(r["id"][0], "A")
        v[r["hint"], r["metric"], s, r["model"]].append((r["id"], int(r["errors"]), int(r["chars"])))
    data = {k: [x[1:] for x in sorted(q)] for k, q in v.items()}
    assert all(len(q) == len(refs[k[2]]) for k, q in data.items())
    term = {r["utt_id"]: r["term"] for r in tsv(REPO / "public/terms/sentences_b.tsv")}
    forms = {r["term"]: [r["term"]] + [x for x in re.split("・", r["allowed_spellings"]) if x] for r in tsv(REPO / "public/terms/terms50.tsv")}
    given = {r["word"] for r in tsv(REPO / "public/results/hint_list.tsv") if r["kind"] == "用語"}
    for h in ("none", "hint"):
        runs, _ = load_runs(h)
        for m in MODELS:
            ok = defaultdict(list)
            for k, t in term.items():
                ok[t].append(any(f in re.sub(r"\s", "", runs[m][k] or "") for f in forms[t]))
            data[h, "terms", "B", m] = [(sum(ok[t]), len(ok[t])) for t in sorted(ok)]
            data[h, "terms_given", "B", m] = [(sum(ok[t]), len(ok[t])) for t in sorted(ok) if t in given]
            data[h, "terms_left_out", "B", m] = [(sum(ok[t]), len(ok[t])) for t in sorted(ok) if t not in given]
    keys = sorted({k[1:3] for k in data if k[0] == "none"} - {("terms_given", "B"), ("terms_left_out", "B")})
    save(out / "quality_pairs.csv", [{"metric": x, "set": s, "a": a, "b": b} | diff(data["none", x, s, a], data["none", x, s, b]) for x, s in keys for a, b in combinations(MODELS, 2)])
    keys = sorted({k[1:3] for k in data if k[0] == "hint"})
    save(out / "hint_effect.csv", [{"metric": x, "set": s, "model": m} | diff(data["hint", x, s, m], data["none", x, s, m]) for x, s in keys for m in MODELS])


if __name__ == "__main__":
    main()
