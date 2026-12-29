"""用語・文・ダミーが、先に決めた形（下の「確かめること」）に合うかを確かめる。

  python public/scripts/check_terms.py

確かめること
- terms50.tsv が 50 語で、用語が重複していないか
- 文が 100 文で、1 用語につき 2 文ずつか
- 各文に、その文の用語がちょうど 1 回だけ出るか
- 各文に、ほかの用語が混ざっていないか（原則 1 文 1 用語）
- 各文が 40〜60 字か
- ダミー 10 語（似た音 5・無関係 5）が、B の 100 文と C の話題メモに出ていないか
  （話題メモは使わなかった案で、公開していない。無いときは、そのことを NG として 1 件出す）
"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TERMS = ROOT / "public/terms"
MIN_LEN, MAX_LEN, PER_TERM = 40, 60, 2


def read_tsv(name):
    with (TERMS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main() -> int:
    terms = read_tsv("terms50.tsv")
    dummies = read_tsv("dummies.tsv")
    sentences = read_tsv("sentences_b.tsv")
    bad = []

    # 用語
    names = [t["term"] for t in terms]
    if len(names) != 50:
        bad.append(f"用語が {len(names)} 語（50 語でない）")
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        bad.append(f"用語の重複: {'、'.join(sorted(dup))}")
    fields = {}
    for t in terms:
        fields[t["field"]] = fields.get(t["field"], 0) + 1

    # ダミー
    kinds = {}
    for d in dummies:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    if len(dummies) != 10:
        bad.append(f"ダミーが {len(dummies)} 語（10 語でない）")
    if kinds.get("似た音") != 5 or kinds.get("無関係") != 5:
        bad.append(f"ダミーの内訳が 5・5 でない: {kinds}")
    overlap = sorted(set(d["term"] for d in dummies) & set(names))
    if overlap:
        bad.append(f"ダミーが用語と重なっている: {'、'.join(overlap)}")

    # 文
    if len(sentences) != 100:
        bad.append(f"文が {len(sentences)} 文（100 文でない）")
    count = {}
    for s in sentences:
        count[s["term"]] = count.get(s["term"], 0) + 1
    for n in names:
        if count.get(n, 0) != PER_TERM:
            bad.append(f"{n}: 文が {count.get(n, 0)} 文（{PER_TERM} 文でない）")
    for extra in sorted(set(count) - set(names)):
        bad.append(f"用語の表にない語の文がある: {extra}")

    for s in sentences:
        sid, term, text = s["utt_id"], s["term"], s["text"]
        n = len(re.sub(r"\s", "", text))
        if not MIN_LEN <= n <= MAX_LEN:
            bad.append(f"{sid}: {n} 字（{MIN_LEN}〜{MAX_LEN} 字の外）")
        hits = text.count(term)
        if hits != 1:
            bad.append(f"{sid}: 用語「{term}」が {hits} 回")
        others = [o for o in names if o != term and o in text]
        if others:
            bad.append(f"{sid}: ほかの用語が混ざっている: {'、'.join(others)}")
        in_sentence = [d["term"] for d in dummies if d["term"] in text]
        if in_sentence:
            bad.append(f"{sid}: ダミーが出ている: {'、'.join(in_sentence)}")

    # C の話題メモ
    memo_path = TERMS / "topic_memo_c.md"
    if memo_path.exists():
        memo = memo_path.read_text(encoding="utf-8")
        hit = [d["term"] for d in dummies if d["term"] in memo]
        if hit:
            bad.append(f"C の話題メモにダミーが出ている: {'、'.join(hit)}")
    else:
        bad.append("topic_memo_c.md が無い")

    lens = [len(re.sub(r"\s", "", s["text"])) for s in sentences]
    print(f"用語 {len(names)} 語、分野の内訳 {fields}")
    print(f"ダミー {len(dummies)} 語、内訳 {kinds}")
    if lens:
        print(f"文 {len(sentences)} 文、字数 最小 {min(lens)} / 中央 {sorted(lens)[len(lens)//2]} / 最大 {max(lens)}")
    print(f"同音の別の語を持つ用語: {sum(1 for t in terms if t['homophones'])} 語")

    if bad:
        print(f"\n問題 {len(bad)} 件")
        for b in bad:
            print(f"  - {b}")
        return 1
    print("\n問題なし")
    return 0


if __name__ == "__main__":
    sys.exit(main())
