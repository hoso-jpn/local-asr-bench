#!/usr/bin/env python3
"""README の表が集計の CSV と合うか、集計の CSV が置いてある出力・判定から数え直した値と合うかを確かめる。違いが 1 つでもあれば終了コード 1。

- 数え直すもの：A と B の CER（B は見直し後）、用語の正答率、ダミーの件数、E、空白の割合、B の判定。信頼区間も含む
- 数え直せないもの：C と、見直し前の B の CER（README と CSV が合うかだけを見る）
使い方: jacer の環境の python check_readme.py
"""
import csv
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import jacer
import numpy as np
from rapidfuzz.distance import Levenshtein

from fillers import clean
from simple_cer import norm
from space_rate import GAP

PUB = Path(__file__).resolve().parents[1]
R = PUB / "results"
MODELS = ["whisper", "cohere", "nano", "haas", "qwen3"]
NAME = dict(zip(["whisper-large-v3-turbo", "Cohere 2.0", "Cohere 2.0 nano", "Haas-ja-v1.5", "Qwen3-ASR-1.7B"], MODELS))
SEED, BOOT = 20261226, 10000
bad, seen = [], Counter()


def rd(p, sep=","):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=sep))


def same(group, what, got, want, tol=0.0):
    seen[group] += 1
    if abs(float(got) - float(want)) > tol + 1e-9:
        bad.append(f"{group} {what}: {got} と {want}")


# ---- 1. README の表と CSV ----
def cells():
    """[(見出しの行, モデル, [セル])] と、表の直前の見出し"""
    out, head, title = [], None, ""
    for line in (PUB / "README.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            head = None
            title = line if line.strip() else title
            continue
        c = [x.strip() for x in line.strip("|").split("|")]
        if head is None:
            head = c
        elif c[0] in NAME:
            out.append((title, tuple(head), NAME[c[0]], c[1:]))
    return out


def numbers(cell):
    return re.findall(r"(?<![\d.])[+-]?\d+(?:\.\d+)?", cell)


def compare(group, m, cell, want):
    got = numbers(cell)
    if len(got) != len(want):
        bad.append(f"{group} {m}: 数の個数が違う {cell!r}")
        return
    for g, w in zip(got, want):
        same("README の表", f"{group} {m}", g, w, 0.5 * 10 ** -(len(g.split(".")[1]) if "." in g else 0))


def readme():
    J = {(n, r["set"], r["model"]): r for n in ("final", "first") for r in rd(R / f"judge_{n}.csv")}
    T = {(r["hint"], r["model"], r["group"]): r for r in rd(R / "quality_terms.csv")}
    C = {(r["reference"], r["hint"], r["set"], r["model"]): r for r in rd(R / "quality_cer.csv")}
    S = {(r["device"], r["model"]): r for r in rd(R / "speed_summary.csv")}
    P = {(r["set"], r["model"]): r for r in rd(R / "quality_space.csv") if r["hint"] == "none"}
    E = {r["model"]: r for r in rd(R / "quality_silent.csv") if r["kind"] == "all"}
    D = {(r["hint"], r["model"], r["group"]): r["count"] for r in rd(R / "quality_dummies.csv") if r["set"] == "B"}
    H = {(r["metric"], r["set"], r["model"]): r for r in rd(R / "hint_effect.csv")}
    ci = lambda r, k: [r[k], r[k + "_lo"], r[k + "_hi"]]
    kinds = Counter()
    for title, head, m, c in cells():
        g, s = S["gpu", m], S["cpu", m]
        if head[1].startswith("意味が変わる取り違え B"):
            kinds["まとめ"] += 1
            want = [[J["final", "B", m]["change"]], [J["final", "C", m]["change"]], [T["none", m, "全体"]["rate_pct"]], [C["見直し後", "none", "A", m]["cer_strict"]], [E[m]["with_text"], E[m]["files"]]]
        elif head[1].startswith("GPU：実時間の何倍"):
            kinds["速さ"] += 1
            want = [[g["times_realtime"]], [s["times_realtime"]], [g["gpu_wh_per_h"], g["cpu_wh_per_h"]], [s["cpu_wh_per_h"]], [float(g["vram_mib"]) / 1024], [float(s["ram_mib"]) / 1024]]
        elif head[1] == "B 最終":
            kinds["判定"] += 1
            want = [x for q in "BC" for x in (ci(J["final", q, m], "change"), [J["final", q, m]["hold"]], ci(J["first", q, m], "change"))]
        elif head[1] == "strict":
            q = re.match(r"\*\*([ABC])", title).group(1)
            kinds["CER " + q] += 1
            want = [ci(C["見直し後", "none", q, m], k) for k in ("cer_strict", "cer_flex", "cer_kana", "simple")]
        elif head[1] == "B 前":
            kinds["見直し"] += 1
            want = [[C[f, "none", q, m]["cer_strict"]] for q in "BC" for f in ("見直し前", "見直し後")]
        elif head[1] == "A":
            kinds["空白"] += 1
            want = [[P[q, m]["rate_pct"]] for q in "ABC"]
        elif head[1].startswith("用語 B"):
            kinds["ヒント"] += 1
            keys = (("全体", "terms"), ("渡した語", "terms_given"), ("外した語", "terms_left_out"))
            want = [[T["none", m, a]["correct"], T["hint", m, a]["correct"]] for a, _ in keys] + [[H["cer_strict", q, m]["diff"]] for q in "BC"]
            for x, r in zip(c, [H[k, "B", m] for _, k in keys] + [H["cer_strict", q, m] for q in "BC"]):
                same("README の表", f"ヒントの印 {m} {x}", int(x.endswith("*")), r["differs"])
        elif head[1].startswith("定食"):
            kinds["ダミー"] += 1
            want = [[D[h, m, a] for h in ("none", "hint")] for a in ("似た音・元の用語が一覧に無い", "似た音・元の用語が一覧にある", "無関係")] + [[T["none", m, w]["correct"], 2, T["hint", m, w]["correct"], 2] for w in ("定植", "団粒")]
        else:
            bad.append(f"知らない表: {head}")
            continue
        if len(c) != len(want):
            bad.append(f"{head[1]} {m}: 列の数が違う")
        for h, x, w in zip(head[1:], c, want):
            compare(h, m, x, w)
    if kinds != Counter({k: 5 for k in ("まとめ", "速さ", "判定", "CER A", "CER B", "CER C", "見直し", "空白", "ヒント", "ダミー")}):
        bad.append(f"見つかった表が違う: {dict(kinds)}")
    return J, T, C, P, D, H


# ---- 2. 置いてある出力・判定から数え直す ----
def pick(n):
    return np.random.default_rng(SEED).integers(0, n, (BOOT, n))


def ratio(e, n):
    e, n = np.array(e, float), np.array(n, float)
    p = pick(len(n))
    return 100 * e.sum() / n.sum(), 100 * e[p].sum(1) / n[p].sum(1)


def recount(J, T, C, P, D, H):
    ref = {"A": {Path(r["file"]).stem: r["ref"] for r in rd(R / "fleurs_manifest.tsv", "\t")}, "B": {r["id"]: r["ref"] for r in rd(R / "b_refs.tsv", "\t")}}
    out = {("none", "A"): {r["id"]: r for r in rd(R / "outputs_a.tsv", "\t")}}
    for h in ("none", "hint"):
        out[h, "B"] = {r["id"]: r for r in rd(R / "outputs_b.tsv", "\t") if r["hint"] == h}
    boot = {}
    for (h, s), o in out.items():
        assert list(o) == list(ref[s])
        for m in MODELS:
            pairs = [(clean(ref[s][k]), clean(o[k][m])) for k in o]
            for x in ("cer_strict", "cer_flex", "cer_kana", "simple"):
                if x == "simple":
                    e, n = [Levenshtein.distance(norm(a), norm(b)) for a, b in pairs], [len(norm(a)) for a, _ in pairs]
                else:
                    c = [jacer.error_counts(a, b, x) for a, b in pairs]
                    e, n = [q.errors for q in c], [q.reference_chars for q in c]
                v, b = ratio(e, n)
                r = C["見直し後", h, s, m]
                for q, w in zip((v, *np.percentile(b, [2.5, 97.5])), (r[x], r[x + "_lo"], r[x + "_hi"])):
                    same("数え直し CER", f"{h} {s} {m} {x}", q, w, 0.0005)
                boot[h, x, s, m] = (v, b)
            if h == "none":
                same("数え直し 空白", f"{s} {m}", 100 * sum(bool(GAP.search(o[k][m])) for k in o) / len(o), P[s, m]["rate_pct"], 0.05)
    term = {r["utt_id"]: r["term"] for r in rd(PUB / "terms/sentences_b.tsv", "\t")}
    forms = {r["term"]: [r["term"], *filter(None, r["allowed_spellings"].split("・"))] for r in rd(PUB / "terms/terms50.tsv", "\t")}
    hints = rd(R / "hint_list.tsv", "\t")
    given = {r["word"] for r in hints if r["kind"] == "用語"}
    flat = lambda t: re.sub(r"\s", "", t)
    for h in ("none", "hint"):
        for m in MODELS:
            t = {k: flat(r[m]) for k, r in out[h, "B"].items()}
            for g, words in (("全体", set(forms)), ("渡した語", given), ("外した語", set(forms) - given), ("定植", {"定植"}), ("団粒", {"団粒"})):
                ok = [[any(f in t[k] for f in forms[w]) for k in t if term[k] == w] for w in sorted(words)]
                v, b = ratio([sum(x) for x in ok], [len(x) for x in ok])
                r = T[h, m, g]
                same("数え直し 用語", f"{h} {m} {g}", sum(map(sum, ok)), r["correct"])
                for q, w in zip((v, *np.percentile(b, [2.5, 97.5])), (r["rate_pct"], r["lo"], r["hi"])):
                    same("数え直し 用語", f"{h} {m} {g} 割合", q, w, 0.05)
                boot[h, {"全体": "terms"}.get(g, g), "B", m] = (v, b)
            for g, words in (("似た音・元の用語が一覧に無い", ("定食", "暖流")), ("似た音・元の用語が一覧にある", ("点滴", "投宿", "腐食"))):
                same("数え直し ダミー", f"{h} {m} {g}", sum(x.count(w) for x in t.values() for w in words), D[h, m, g])
    for r in rd(R / "quality_pairs.csv"):
        if r["set"] != "C":
            a, b = boot["none", r["metric"], r["set"], r["a"]], boot["none", r["metric"], r["set"], r["b"]]
            lo, hi = np.percentile(a[1] - b[1], [2.5, 97.5])
            for q, w in ((a[0] - b[0], r["diff"]), (lo, r["lo"]), (hi, r["hi"])):
                same("数え直し 2 モデルの差", str(r), q, w, 0.005)
            same("数え直し 2 モデルの差", str(r), int(lo > 0 or hi < 0), r["differs"])
    judge = rd(R / "judge_b.csv")
    p, units = pick(50), sorted(set(term.values()))
    for name in ("first", "final"):
        n = Counter((r["model"], term[r["id"]], r[name]) for r in judge)
        b = {m: {} for m in MODELS}
        for m in MODELS:
            for k in ("change", "hold", "spelling"):
                by = np.array([n[m, u, k] for u in units])
                b[m][k] = (by.sum(), by[p].sum(1))
                for q, w in zip((by.sum(), *np.percentile(b[m][k][1], [2.5, 97.5])), (J[name, "B", m][k + x] for x in ("", "_lo", "_hi"))):
                    same("数え直し 判定 B", f"{name} {m} {k}", q, w, 0.05)
        for r, (x, y) in zip([r for r in rd(R / f"judge_{name}_pairs.csv") if r["set"] == "B"], combinations(MODELS, 2)):
            lo, hi = np.percentile(b[x]["change"][1] - b[y]["change"][1], [2.5, 97.5])
            assert (r["a"], r["b"]) == (x, y)
            same("数え直し 判定 B", f"{name} {x} {y}", int(lo > 0 or hi < 0), r["differs"])
            same("数え直し 判定 B", f"{name} {x} {y}", b[x]["change"][0] - b[y]["change"][0], r["a_minus_b"])
    note = Counter()
    for r in rd(R / "outputs_e.tsv", "\t"):
        for m in MODELS:
            note[m] += bool(flat(r[m]))
    for r in rd(R / "quality_silent.csv"):
        if r["kind"] == "all":
            same("数え直し E", r["model"], note[r["model"]], r["with_text"])


if __name__ == "__main__":
    recount(*readme())
    for k, v in seen.items():
        print(f"{k}: {v} 個を比べた")
    print(f"NG: {len(bad)} 件" if bad else "OK: すべて一致")
    for b in bad[:20]:
        print(" ", b)
    sys.exit(bool(bad))
