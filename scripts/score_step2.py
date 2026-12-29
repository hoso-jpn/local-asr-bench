#!/usr/bin/env python3
"""質の計測（ファイル名の step2）の採点。結果はモデル別に private/ へ書き、画面にはモデル別の数を出さない（ブラインド判定の前のため）。

- CER：フィラーを除き「まぁ」をそろえてから、jacer の strict・flex・kana と、単純な CER
- 用語の正答率：B の 100 回のうち、正解の表記か許容表記で書けた割合。空白は除いて照合する
- E：文字が出た本数と文字数。注釈だけの出力は別に数える
- ヒントあり：用語の正答率（B 全体・渡した語・外した語・「定植」「団粒」）と、ダミーが出た件数
- 95% 信頼区間：ブートストラップ 10,000 回、種 20261226（A は発話、B の CER は発話、B の用語は用語、C は区切りの単位）
使い方: python score_step2.py <正解文の JSON> <出力フォルダ>
"""
import csv
import json
import re
import sys
from pathlib import Path

import jacer
import numpy as np
from rapidfuzz.distance import Levenshtein
from simple_cer import norm
from step2_lib import MODELS, REPO, load_refs, load_runs, tsv
from fillers import clean, strip_fillers
from space_rate import GAP

SEED, BOOT = 20261226, 10000
NOTE = re.compile(r"[\[（(【♪][^\])）】♪]*[\])）】♪]|♪")  # [音楽]（拍手）など
flat = lambda t: re.sub(r"\s", "", t)


def loops(t):
    return bool(re.search(r"(.{6,}?)\1+", re.sub(r"[\s、。,.]", "", t)))


def ci(err, n):
    """誤り数 ÷ 文字数の 95% 信頼区間（%）"""
    err, n = np.array(err, float), np.array(n, float)
    pick = np.random.default_rng(SEED).integers(0, len(n), (BOOT, len(n)))
    v = 100 * err[pick].sum(1) / n[pick].sum(1)
    return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def main():
    refs, out = load_refs(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    term_of = {r["utt_id"]: r["term"] for r in tsv(REPO / "public/terms/sentences_b.tsv")}
    forms = {r["term"]: [r["term"]] + [x for x in re.split("・", r["allowed_spellings"]) if x] for r in tsv(REPO / "public/terms/terms50.tsv")}
    hints = tsv(REPO / "public/results/hint_list.tsv")
    given = {r["word"] for r in hints if r["kind"] == "用語"}
    dummies = [r["word"] for r in hints if r["kind"] == "ダミー"]
    cer, utt, term, space, silent, dummy, fillers = [], [], [], [], [], [], []
    count = {"流した本数": 0, "エラー": 0, "空（A〜C）": 0, "繰り返し（A〜C）": 0}
    for kind in ("none", "hint"):
        runs, _ = load_runs(kind)
        for m in MODELS:
            count["流した本数"] += len(runs[m])
            count["エラー"] += sum(t is None for t in runs[m].values())
            for s in "ABC" if kind == "none" else "BC":
                keys = list(refs[s])
                raw = [runs[m][k] or "" for k in keys]
                r, h = [clean(refs[s][k]) for k in keys], [clean(t) for t in raw]
                count["空（A〜C）"] += sum(not t.strip() for t in raw)
                count["繰り返し（A〜C）"] += sum(loops(a) and not loops(b) for a, b in zip(h, r))
                row = {"hint": kind, "model": m, "set": s, "n": len(keys)}
                for x in [*jacer.METRICS, "simple"]:
                    if x == "simple":
                        e = [Levenshtein.distance(norm(a), norm(b)) for a, b in zip(r, h)]
                        n = [len(norm(a)) for a in r]
                    else:
                        c = [jacer.error_counts(a, b, x) for a, b in zip(r, h)]
                        e, n = [q.errors for q in c], [q.reference_chars for q in c]
                    row[x], (row[x + "_lo"], row[x + "_hi"]) = round(100 * sum(e) / sum(n), 3), ci(e, n)
                    row[x + "_errors"], row[x + "_chars"] = sum(e), sum(n)
                    utt += [{"hint": kind, "model": m, "id": k, "metric": x, "errors": a, "chars": b} for k, a, b in zip(keys, e, n)]
                cer.append(row)
                g = [len(GAP.findall(t)) for t in raw]
                space.append({"hint": kind, "model": m, "set": s, "n": len(g), "with_space": sum(q > 0 for q in g), "rate_pct": round(100 * sum(q > 0 for q in g) / len(g), 1)})
                fillers += [{"hint": kind, "model": m, "id": k, "filler": a, "written": b, "around": c} for k, t in zip(keys, raw) for a, b, c in strip_fillers(t)[1]]
                if s != "A":
                    dummy += [{"hint": kind, "model": m, "set": s, "word": d, "count": sum(flat(t).count(d) for t in raw)} for d in dummies]
                if s == "B":
                    ok = {k: any(f in flat(runs[m][k] or "") for f in forms[term_of[k]]) for k in keys}
                    groups = {"全体": set(forms), "渡した語": given, "外した語": set(forms) - given, "定植": {"定植"}, "団粒": {"団粒"}}
                    for name, words in groups.items():
                        by = [[ok[k] for k in keys if term_of[k] == w] for w in sorted(words)]
                        lo, hi = ci([sum(b) for b in by], [len(b) for b in by])
                        term.append({"hint": kind, "model": m, "group": name, "correct": sum(map(sum, by)), "n": sum(map(len, by)),
                                     "rate_pct": round(100 * sum(map(sum, by)) / sum(map(len, by)), 1), "lo": lo, "hi": hi})
            if kind == "none":
                for k in refs["E"]:
                    t = flat(runs[m][k] or "")
                    rest = re.sub(r"[、。.,!?！？…・]", "", NOTE.sub("", t))
                    silent.append({"model": m, "id": k, "chars": len(rest), "note_only": bool(t) and not rest, "text": runs[m][k]})
    fillers += [{"hint": "", "model": "正解文", "id": k, "filler": a, "written": b, "around": c} for s in "ABC" for k, t in refs[s].items() for a, b, c in strip_fillers(t)[1]]
    for name, rows in (("cer", cer), ("per_utterance", utt), ("terms", term), ("space_rate", space), ("silent", silent), ("dummies", dummy), ("fillers", fillers)):
        with open(out / f"{name}.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(count, ensure_ascii=False))


if __name__ == "__main__":
    main()
