#!/usr/bin/env python3
"""Haas のヒントの強さを、1 度だけ選び直す（pick_haas_boost.py のやり直し）。A・B・C と録音は使わない。

前回（pick_haas_boost.py）は、ヒントなしでも 98/101 回正しく、強さの差を見分けられなかった。
今回は、Haas がヒントなしで書き間違えた語を対象にする。決まりは、モデルを動かす前に固定した。

対象語（44 語）
- FLEURS train の全件を、ヒントなしの Haas に流す
- 語の条件は前回と同じ：SudachiPy（分割 C）の普通名詞、漢字だけの 2〜5 字、1〜3 種類の文に出る。
  用語 50 語とダミー 10 語、それらを含む語・含まれる語は除く。選んだ語どうしも含み合わない
- 「書き間違えた」：空白を除いた出力で、語の出た回数が正解文より少ない発話が 1 本でもある
  （別の表記で書いた場合も含む。用語の正答率と同じ数え方）
- 種 20261226 で並べ替えて先頭から 44 語。足りなければ、正しく書けた語で埋める
出ない 10 語（決め方は前回と同じ）
- train の書き起こしの同じ条件の名詞から。対象語と同じ読みの語を 5 語まで、残りは無関係
- dev にも、正答率を見る train の発話にも出ないもの
測る所
- 正答率：対象語が正解文に出る train の発話すべて
- CER の悪化：dev の全件（前回と同じ）
- 誤出力：上の両方で、出ない 10 語が出た回数
合格：CER の悪化 0.1 ポイント以内、誤出力 0。正答率が最高のもの。同点なら弱いほう。
（CER の上限だけは、結果を見る前に 0.3 から 0.1 に変えた。ほかは前回と同じ）
合格が無ければ既定の 2。結果がどうなっても、これで固定する。

使い方: haas_boost_retry.py words|score <作業フォルダ>
  words：対象語と出ない語、正答率を見る発話の一覧を作る（先に train のヒントなしの出力 runs/haas_retry/train_none_*.jsonl が要る）
  score：runs/haas_retry/{dev,tgt}_{none,1,1.5,2,3,4,5}.jsonl を採点して強さを決める
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

SEED, N_WORDS, N_ABSENT = 20261226, 44, 10
BOOSTS, MAX_WORSE, DEFAULT = ["1", "1.5", "2", "3", "4", "5"], 0.1, "2"
REPO = Path(__file__).resolve().parents[2]
RES = REPO / "public/results"
mode, work = sys.argv[1], Path(sys.argv[2])
runs, fl = work / "runs/haas_retry", work / "data/fleurs"
strip = lambda s: re.sub(r"\s", "", s)  # noqa: E731


def tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def tsv_out(p, header, rows):
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def hyps(*paths):
    out = {}
    for p in paths:
        for d in map(json.loads, open(p, encoding="utf-8")):
            if d["type"] == "utt":
                assert d["text"] is not None and d["file"] not in out
                out[d["file"]] = strip(d["text"])
    return out


def clash(w, others):
    return any(w in o or o in w for o in others)


ref = {s: {r["file"]: r["ref"] for r in tsv(fl / f"{s}_list.tsv")} for s in ("dev", "train")}

if mode == "words":
    from sudachipy import dictionary, tokenizer

    tok = dictionary.Dictionary().create()
    fixed = [r["term"] for f in ("terms50", "dummies") for r in tsv(REPO / f"public/terms/{f}.tsv")]
    texts = sorted(set(ref["train"].values()))
    noun = {}
    for t in texts:
        for m in tok.tokenize(t, tokenizer.Tokenizer.SplitMode.C):
            s, p = m.surface(), m.part_of_speech()
            if p[0] == "名詞" and p[1] == "普通名詞" and p[2] != "助数詞可能" and re.fullmatch(r"[一-龥々]{2,5}", s):
                noun.setdefault(s, m.reading_form())
    hyp = hyps(*sorted(runs.glob("train_none_*.jsonl")))
    assert set(hyp) == set(ref["train"]), (len(hyp), len(ref["train"]))
    cand = sorted(w for w in noun if sum(w in t for t in texts) <= 3 and not clash(w, fixed))
    r = {k: strip(v) for k, v in ref["train"].items()}
    missed = {w for w in cand if any(r[k].count(w) > hyp[k].count(w) for k in r)}
    rng = random.Random(SEED)
    first, rest = [w for w in cand if w in missed], [w for w in cand if w not in missed]
    rng.shuffle(first)
    rng.shuffle(rest)
    target = []
    for w in first + rest:
        if len(target) < N_WORDS and not clash(w, target):
            target.append(w)
    utts = [k for k in r if any(w in r[k] for w in target)]
    seen = "\n".join([strip(x) for x in ref["dev"].values()] + [r[k] for k in utts])
    reading = {noun[w]: w for w in target}
    absent = sorted(w for w in noun if w not in seen and not clash(w, fixed + target))
    rng.shuffle(absent)
    homo, other, used = [], [], set()
    for w in absent:
        y = noun[w]
        if y in reading and y not in used and len(homo) < 5 and not clash(w, homo + other):
            homo.append(w)
            used.add(y)
        elif y not in reading and len(other) < N_ABSENT and not clash(w, homo + other):
            other.append(w)
    other = other[:N_ABSENT - len(homo)]
    rows = [(w, "出る語（書き間違えた）" if w in missed else "出る語（正しく書けた）") for w in target]
    rows += [(w, "出ない語（同じ読み）") for w in homo] + [(w, "出ない語（無関係）") for w in other]
    assert len(target) == N_WORDS and len(homo + other) == N_ABSENT
    random.Random(SEED).shuffle(rows)
    tsv_out(RES / "haas_boost_retry_hints.tsv", ["order", "word", "kind"], [(i, *x) for i, x in enumerate(rows, 1)])
    tsv_out(fl / "tgt_list.tsv", ["file", "ref"], [(k, ref["train"][k]) for k in sorted(utts)])
    print(f"候補 {len(cand)} 語、書き間違えた語 {len(missed)} 語、対象語のうち書き間違えた語 {sum(w in missed for w in target)}、"
          f"正答率を見る発話 {len(utts)} 本、同じ読み {[(w, reading[noun[w]]) for w in homo]}")
    print("、".join(f"{w}" for w, _ in rows))
    sys.exit()

import jacer  # noqa: E402

hints = tsv(RES / "haas_boost_retry_hints.tsv")
target = [h["word"] for h in hints if h["kind"].startswith("出る語")]
absent = [h["word"] for h in hints if h["kind"].startswith("出ない語")]
tgt = {r["file"]: r["ref"] for r in tsv(fl / "tgt_list.tsv")}
joined = ",".join(h["word"] for h in hints)


def load(which, b, want):
    p = runs / f"{which}_{b}.jsonl"
    meta = json.loads(open(p, encoding="utf-8").readline())
    assert meta["extra_fields"] == ([] if b == "none" else [f"hotwords={joined}", f"hotwords_boost={b}"]), p
    h = hyps(p)
    assert set(h) == set(want), p
    return h


rows, per = [], {}
for b in ["none", *BOOSTS]:
    dev, tr = load("dev", b, ref["dev"]), load("tgt", b, tgt)
    c = jacer.error_counts([ref["dev"][k] for k in ref["dev"]], [dev[k] for k in ref["dev"]], "cer_strict")
    ct = jacer.error_counts([tgt[k] for k in tgt], [tr[k] for k in tgt], "cer_strict")
    per[b] = {w: (sum(min(strip(tgt[k]).count(w), tr[k].count(w)) for k in tgt), sum(strip(tgt[k]).count(w) for k in tgt)) for w in target}
    false = {w: sum(x.count(w) for x in [*dev.values(), *tr.values()]) for w in absent}
    rows.append({"boost": b, "dev_cer_strict": round(100 * c.cer, 3), "target_utts_cer_strict": round(100 * ct.cer, 3),
                 "words_ok": sum(x[0] for x in per[b].values()), "words_total": sum(x[1] for x in per[b].values()),
                 "false_hits": sum(false.values()), "false_words": "・".join(f"{w}×{n}" for w, n in false.items() if n)})
for r in rows:
    r["dev_cer_diff"] = round(r["dev_cer_strict"] - rows[0]["dev_cer_strict"], 3)
    r["pass"] = "" if r is rows[0] else int(r["dev_cer_diff"] <= MAX_WORSE and r["false_hits"] == 0)
ok = [r for r in rows[1:] if r["pass"]]
pick = min(ok, key=lambda r: (-r["words_ok"], float(r["boost"])))["boost"] if ok else DEFAULT
for r in rows:
    r["picked"] = int(r["boost"] == pick)
    print(r)
with open(RES / "haas_boost_retry.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
tsv_out(RES / "haas_boost_retry_words.tsv", ["word", "occurrences", *[f"ok_{b}" for b in per]],
        [(w, per["none"][w][1], *[per[b][w][0] for b in per]) for w in target])
print("採用する強さ:", pick, "" if ok else "（合格なし。既定）")
