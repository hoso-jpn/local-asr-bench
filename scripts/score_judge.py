#!/usr/bin/env python3
"""ブラインド判定の CSV を対応表とつなぎ、モデル別の件数だけを出す。文や語は出力に入れない。

- 1 件 = 1 つのモデルの出力の 1 か所。同じ所の同じ違いを出した、すべてのモデルに数える
- B と C を分ける。保留は別に数え、「意味が変わる」に含めない
- 95% 信頼区間：ブートストラップ 10,000 回、種 20261226。B は用語（50 語、2 文ずつ）、C は区切り（30）を引き直す。違いが無かった文も 0 件として入れる
- 2 モデルの差：同じ引き直しで件数の差を出し、95% 信頼区間が 0 をまたがないときだけ「差がある」とする（多重比較の補正はしない）
使い方: python score_judge.py <判定の CSV> <対応表の JSON> <名前> <出力フォルダ>  → judge_<名前>.csv、judge_<名前>_pairs.csv
"""
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

SEED, BOOT = 20261226, 10000
MODELS = ["whisper", "cohere", "nano", "haas", "qwen3"]
KINDS = {"change": "意味が変わる", "hold": "保留", "spelling": "表記だけ"}
REPO = Path(__file__).resolve().parents[2]


def save(p, rows):
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    src, key_path, name, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig", newline="")))
    k = json.loads(key_path.read_text(encoding="utf-8"))
    key = k["key"]
    assert all(r["sheet"] and k["sheet"].startswith(r["sheet"]) for r in rows), "シートと対応表が合わない"
    assert len({(r["id"], r["place"], r["output"]) for r in rows}) == len(rows) and {r["judge"] for r in rows} <= set(KINDS)
    assert all(sorted(v.values()) == sorted(MODELS) for v in key.values())
    term = {r["utt_id"]: r["term"] for r in csv.DictReader(open(REPO / "public/terms/sentences_b.tsv", encoding="utf-8", newline=""), delimiter="\t")}
    n = Counter((key[r["id"]][r["output"]], r["id"], r["judge"]) for r in rows)
    table, pairs = [], []
    for s in "BC":
        ids = [i for i in key if i[0] == s.lower()]
        unit = {i: term[i] if s == "B" else i for i in ids}
        units = sorted(set(unit.values()))
        assert (len(ids), len(units)) == ((100, 50) if s == "B" else (30, 30))
        pick = np.random.default_rng(SEED).integers(0, len(units), (BOOT, len(units)))
        boot = {}
        for m in MODELS:
            row = {"set": s, "model": m, "items": len(ids)}
            for j in KINDS:
                by = np.array([sum(n[m, i, j] for i in ids if unit[i] == u) for u in units])
                b = by[pick].sum(1)
                lo, hi = np.percentile(b, [2.5, 97.5])
                row |= {j: int(by.sum()), j + "_lo": round(float(lo), 1), j + "_hi": round(float(hi), 1)}
                if j == "change":
                    boot[m] = (int(by.sum()), b)
            table.append(row)
        for a, b in combinations(MODELS, 2):
            lo, hi = np.percentile(boot[a][1] - boot[b][1], [2.5, 97.5])
            pairs.append({"set": s, "a": a, "b": b, "a_minus_b": boot[a][0] - boot[b][0], "lo": round(float(lo), 1), "hi": round(float(hi), 1), "differs": int(lo > 0 or hi < 0)})
    assert sum(r[j] for r in table for j in KINDS) == len(rows)
    save(out / f"judge_{name}.csv", table)
    save(out / f"judge_{name}_pairs.csv", pairs)
    print(name, "行", len(rows), "所", len({(r["id"], r["place"]) for r in rows}))


if __name__ == "__main__":
    main()
