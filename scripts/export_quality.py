#!/usr/bin/env python3
"""private/step2 の採点から、公開してよい形（集計の値と、A・E の出力）だけを public/results に書き出す。

- B と C は集計の値だけ。文、語、発話ごとの値は出さない
- quality_cer.csv（見直しの前・後の CER）、quality_terms.csv、quality_space.csv、quality_silent.csv、quality_dummies.csv
- outputs_a.tsv（FLEURS の全出力）、outputs_e.tsv（無音・雑音の全出力）
使い方: python export_quality.py <private/step2> <出力フォルダ>
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

from score_judge import save
from step2_lib import MODELS, load_refs, load_runs

GROUP = {"定食": "似た音・元の用語が一覧に無い", "暖流": "似た音・元の用語が一覧に無い", "点滴": "似た音・元の用語が一覧にある",
         "投宿": "似た音・元の用語が一覧にある", "腐食": "似た音・元の用語が一覧にある"}


def read(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    save(out / "quality_cer.csv", [{"reference": n, **r} for n, d in (("見直し後", "scores_after"), ("見直し前", "scores_before")) for r in read(src / d / "cer.csv")])
    save(out / "quality_terms.csv", read(src / "scores_after/terms.csv"))
    save(out / "quality_space.csv", read(src / "scores_after/space_rate.csv"))
    e = defaultdict(lambda: [0, 0, 0, 0])
    for r in read(src / "scores_after/silent.csv"):
        for kind in (r["id"].split("_")[1], "all"):
            v = e[r["model"], kind]
            v[0] += 1
            v[1] += int(r["chars"]) > 0
            v[2] += int(r["chars"])
            v[3] += r["note_only"] == "True"
    save(out / "quality_silent.csv", [{"model": m, "kind": k, "files": a, "with_text": b, "chars": c, "note_only": d} for (m, k), (a, b, c, d) in e.items()])
    d = defaultdict(int)
    for r in read(src / "scores_after/dummies.csv"):
        d[r["hint"], r["model"], r["set"], GROUP.get(r["word"], "無関係")] += int(r["count"])
    save(out / "quality_dummies.csv", [{"hint": h, "model": m, "set": s, "group": g, "count": n} for (h, m, s, g), n in d.items()])
    refs, (runs, _) = load_refs(), load_runs("none")
    for s in "AE":
        with open(out / f"outputs_{s.lower()}.tsv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            w.writerow(["id", *MODELS])
            w.writerows([k, *(" ".join((runs[m][k] or "").splitlines()).strip() for m in MODELS)] for k in refs[s])


if __name__ == "__main__":
    main()
