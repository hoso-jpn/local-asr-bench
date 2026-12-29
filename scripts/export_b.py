#!/usr/bin/env python3
"""B の正解文、5 モデルの出力、判定を public/results に書き出す（B の公開は 2026-12-29 に決めた）。C は、どの形でも出さない。

- b_refs.tsv：見直し後の正解文（原稿は terms/sentences_b.tsv）
- outputs_b.tsv：5 モデルの出力。hint は none（ヒントなし）と hint（ヒントあり）
- judge_b.csv：判定。1 行 = 1 つのモデルの出力の 1 か所。first・redo・final は、最初・やり直し・最終
使い方: python export_b.py <private> <出力フォルダ>
"""
import csv
import json
import re
import sys
from pathlib import Path

IDS = [f"b{i:03}" for i in range(1, 101)]
MODELS = ["whisper", "cohere", "nano", "haas", "qwen3"]
JUDGE = {"first": "judge_20261229_2007.csv", "redo": "judge_20261229_2028.csv", "final": "judge_final.csv"}


def b_only(rows):
    """B の行だけを返す。B でも C でもない番号があれば止める"""
    for r in rows:
        if r["id"] not in IDS and not re.fullmatch(r"c\d{3}", r["id"]):
            raise ValueError(f"知らない番号: {r['id']!r}")
    return [r for r in rows if r["id"] in IDS]


def join_judges(sheets, key):
    """{名前: 判定の行} と対応表から、B だけの、モデル名を付けた行を作る"""
    b = {n: {(r["id"], int(r["place"]), key[r["id"]][r["output"]]): r for r in b_only(rows)} for n, rows in sheets.items()}
    first = next(iter(b.values()))
    out = []
    for k in sorted(first, key=lambda k: (k[0], k[1], MODELS.index(k[2]))):
        assert len({(v[k]["ref"], v[k]["out"]) for v in b.values()}) == 1, k
        out.append({"id": k[0], "place": k[1], "model": k[2], "ref": first[k]["ref"], "out": first[k]["out"], **{n: v[k]["judge"] for n, v in b.items()}})
    assert all(v.keys() == first.keys() for v in b.values())
    return out


def write(path, rows, sep):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys(), delimiter=sep, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    from step2_lib import load_runs

    priv, out = Path(sys.argv[1]), Path(sys.argv[2])
    refs = b_only(json.loads((priv / "ref_final_reviewed.json").read_text(encoding="utf-8"))["refs"])
    assert [r["id"] for r in refs] == IDS
    write(out / "b_refs.tsv", [{"id": r["id"], "ref": r["text"]} for r in refs], "\t")
    runs = {h: load_runs(h)[0] for h in ("none", "hint")}
    write(out / "outputs_b.tsv", [{"hint": h, "id": i, **{m: " ".join(runs[h][m][i].split("\n")).strip() for m in MODELS}} for h in runs for i in IDS], "\t")
    key = json.loads((priv / "step2/blind_key.json").read_text(encoding="utf-8"))["key"]
    sheets = {n: list(csv.DictReader(open(priv / f, encoding="utf-8-sig", newline=""))) for n, f in JUDGE.items()}
    write(out / "judge_b.csv", join_judges(sheets, key), ",")


if __name__ == "__main__":
    main()
