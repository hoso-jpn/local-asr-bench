#!/usr/bin/env python3
"""ヒントの一覧を作る。並び順も種で固定し、全モデルに同じ順で渡す。

  python make_hint_lists.py hint <作業フォルダ>
    本番用 → public/results/hint_list.tsv
    用語 50 語を種 20261226 で並べ替え、ダミー 10 語を含めた一覧が whisper の上限（223 トークン）に
    収まるまで、並べ替えた先頭から 1 語ずつ外す。トークン数は CrispASR 自身の数え方で数える
  python make_hint_lists.py dev <作業フォルダ>
    Haas の強さを決める用 → public/results/haas_boost_hints.tsv
    対象語の数は、上で残った用語の数に合わせる

dev の語の決まり（モデルを動かす前に固定）
- SudachiPy（分割 C）の普通名詞で、漢字だけの 2〜5 字。dev の 1〜3 種類の文に出るもの
- 用語 50 語とダミー 10 語、およびそれらを含む語・含まれる語は除く。選んだ語どうしも含み合わない
- 出ない 10 語は train の書き起こしから選ぶ。対象語のどれかと同じ読みの語を 5 語まで、残りは無関係
"""
import csv
import ctypes
import random
import re
import sys
from pathlib import Path

SEED = 20261226
LIMIT = 223  # whisper：n_text_ctx/2 から、前の文脈の印 1 つを引いた数
REPO = Path(__file__).resolve().parents[2]


def tsv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


terms = [r["term"] for r in tsv(REPO / "public/terms/terms50.tsv")]
dummies = [r["term"] for r in tsv(REPO / "public/terms/dummies.tsv")]


work = Path(sys.argv[2])


def tsv_out(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def mixed(rows):
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    return rows


if sys.argv[1] == "hint":
    lib = ctypes.CDLL(str(work / "build-cpu/src/libcrispasr.so"))
    lib.whisper_context_default_params_by_ref.restype = ctypes.c_void_p
    lib.whisper_init_from_file_with_params_no_state_by_ref.restype = ctypes.c_void_p
    lib.whisper_init_from_file_with_params_no_state_by_ref.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    lib.whisper_token_count.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    ctx = lib.whisper_init_from_file_with_params_no_state_by_ref(
        str(work / "models/ggml-large-v3-turbo.bin").encode(), lib.whisper_context_default_params_by_ref())
    order, dropped = mixed(terms), []
    while True:
        rows = mixed([(t, "用語") for t in order] + [(d, "ダミー") for d in dummies])
        n = lib.whisper_token_count(ctx, "、".join(r[0] for r in rows).encode())
        print(f"用語 {len(order)} + ダミー {len(dummies)}：{n} トークン")
        if n <= LIMIT:
            break
        dropped.append(order.pop(0))
    tsv_out(REPO / "public/results/hint_list.tsv", ["order", "word", "kind"],
            [(i, *r) for i, r in enumerate(rows, 1)] + [("", d, "外した用語") for d in dropped])
    print("外した用語", "、".join(dropped), "\n一覧", "、".join(r[0] for r in rows))
    sys.exit()

from sudachipy import dictionary, tokenizer  # noqa: E402

n_words = sum(r["kind"] == "用語" for r in tsv(REPO / "public/results/hint_list.tsv"))
tok = dictionary.Dictionary().create()


def sentences(split):
    return sorted({line.split("\t")[2] for line in (work / f"data/fleurs/{split}.tsv").read_text(encoding="utf-8").splitlines()})


def nouns(texts):
    """語 → (読み, 出てくる文の番号の集合)"""
    d = {}
    for i, t in enumerate(texts):
        for m in tok.tokenize(t, tokenizer.Tokenizer.SplitMode.C):
            s, p = m.surface(), m.part_of_speech()
            if p[0] == "名詞" and p[1] == "普通名詞" and p[2] != "助数詞可能" and re.fullmatch(r"[一-龥々]{2,5}", s):
                d.setdefault(s, (m.reading_form(), set()))[1].add(i)
    return d


def clash(w, others):
    return any(w in o or o in w for o in others)


rng = random.Random(SEED)
dev, train = sentences("dev"), sentences("train")
joined = "\n".join(dev)
fixed = terms + dummies
dn, tn = nouns(dev), nouns(train)
cand = sorted(w for w, (_, s) in dn.items() if sum(w in t for t in dev) <= 3 and not clash(w, fixed))
rng.shuffle(cand)
present = []
for w in cand:
    if len(present) < n_words and not clash(w, present):
        present.append(w)
read = {dn[w][0]: w for w in present}
absent = sorted(w for w in tn if w not in joined and not clash(w, fixed + present))
rng.shuffle(absent)
homo, other, used = [], [], set()
for w in absent:
    r = tn[w][0]
    if r in read and r not in used and len(homo) < 5 and not clash(w, homo + other):
        homo.append(w)
        used.add(r)
    elif r not in read and len(other) < 10 and not clash(w, homo + other):
        other.append(w)
print(f"dev の文 {len(dev)} 種類、候補 {len(cand)} 語、同じ読みの組 {[(w, read[tn[w][0]]) for w in homo]}")
other = other[:10 - len(homo)]
assert len(present) == n_words and len(homo + other) == 10
rows = mixed([(w, "出る語") for w in present] + [(w, "出ない語（同じ読み）") for w in homo] + [(w, "出ない語（無関係）") for w in other])
tsv_out(REPO / "public/results/haas_boost_hints.tsv", ["order", "word", "kind"], [(i, *r) for i, r in enumerate(rows, 1)])
print(len(rows), "、".join(r[0] for r in rows))
