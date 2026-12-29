#!/usr/bin/env python3
"""ブラインド判定シートを、1 つの HTML ファイルで作る。画面（端末）には、文もモデル別の数も出さない。

- ヒントなしの B と C。1 問は、B なら 1 文、C なら 1 区切り。正解文は、見直しのあとのもの
- フィラーを除き「まぁ」を「まあ」にそろえ、jacer の strict の正規化をかけて比べる。
  フィラー・空白・句読点・送り仮名・数字の書き方だけの違いは出さない。画面の文は、句読点を残した読みやすい形で見せる
- 続いている違いを 1 か所と数える。同じ問題の中で、同じ所の同じ違いは、まとめて 1 回だけ判定する
- モデル名は M1〜M5。割り当ては 1 問ごとに、その場で作る乱数で入れ替える。対応は、別のファイル（--key）だけに書く
- 違いが無い出力は「違いなし」とだけ数え、問題にしない
使い方: python make_judge_sheet.py <正解文の JSON> <出力 HTML> <対応表の JSON>
"""
import hashlib
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

import jacer
from fillers import clean
from rapidfuzz.distance import Levenshtein
from review_targets import raw_span
from step2_lib import MODELS, PRIV, load_refs, load_runs


FLAC = """
import base64, io, json, sys, soundfile as sf
out = {}
for k, p in json.load(sys.stdin).items():
    x, sr = sf.read(p, dtype="int16")
    b = io.BytesIO()
    sf.write(b, x, sr, format="FLAC", subtype="PCM_16")
    out[k] = base64.b64encode(b.getvalue()).decode()
json.dump(out, sys.stdout)
"""


def to_flac(paths):
    """音声の変換だけは tools の環境で行う（jacer の環境は固定したまま、何も足さない）"""
    py = Path.home() / "asr-bench-work/venvs/tools/bin/python"
    return json.loads(subprocess.run([str(py), "-c", FLAC], input=json.dumps(paths), capture_output=True, text=True, check=True).stdout)


# jacer は出力の数字を正解の書き方に直す。元の文での位置を探すときは、数字と漢数字を同じ文字とみなす
DIGIT = str.maketrans("一二三四五六七八九〇零０１２３４５６７８９", "12345678900" + "0123456789")
squash = lambda t: re.sub(r"\s+", "", clean(t))


def raw_at(raw, norm, a, b):
    return trim(raw, *raw_span(raw.lower().translate(DIGIT), norm.lower().translate(DIGIT), a, b))


def trim(text, lo, hi):
    """印の両端の句読点と空白を外す"""
    while lo < hi and text[lo] in "、。 　,.！？!?":
        lo += 1
    while lo < hi and text[hi - 1] in "、。 　,.！？!?":
        hi -= 1
    return lo, hi


def spans(ref, hyp):
    """続いている違い [(正解の始まり, 終わり, 出力の始まり, 終わり)]"""
    out = []
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag == "equal":
            continue
        if out and out[-1][1] == op.src_start and out[-1][3] == op.dest_start:
            out[-1][1], out[-1][3] = op.src_end, op.dest_end
        else:
            out.append([op.src_start, op.src_end, op.dest_start, op.dest_end])
    return [tuple(x) for x in out]


def main():
    ref_path, out, key_path = map(Path, sys.argv[1:4])
    assert not key_path.exists(), "対応表がもうある（作り直すと、前の判定と合わなくなる）"
    refs, (runs, _) = load_refs(ref_path), load_runs("none")
    src = {r["id"]: r["audio"] for r in json.loads(ref_path.read_text(encoding="utf-8"))["refs"]}
    items, audio, key = [], {}, {}
    rng = secrets.SystemRandom()
    for k, raw in [*refs["B"].items(), *refs["C"].items()]:
        order = rng.sample(MODELS, len(MODELS))
        r = squash(raw)
        groups, marks = {}, {}
        for n, m in enumerate(order, 1):
            h = squash(runs[m][k] or "")
            a, b = jacer.normalize_pair(r, h, "cer_strict")
            if a == b:
                continue
            g = groups.setdefault(b, {"who": [], "text": h, "at": []})
            g["who"].append(f"M{n}")
            if len(g["who"]) > 1:
                continue
            for s, e, p, q in spans(a, b):
                lo, hi = raw_at(r, a, s, e)
                x, y = raw_at(h, b, p, q)
                d = marks.setdefault((s, e, b[p:q]), {"start": lo, "end": hi, "ref": r[lo:hi], "out": h[x:y], "ctx": [r[max(0, lo - 8):lo], r[hi:hi + 8]]})
                g["at"].append([x, y, d])
        key[k] = {f"M{n}": m for n, m in enumerate(order, 1)}
        if not groups:
            continue
        ds = sorted(marks.values(), key=lambda d: (d["start"], d["end"], d["out"]))
        for n, d in enumerate(ds, 1):
            d["n"] = n
        outs = [{"who": g["who"], "text": g["text"], "at": [[x, y, d["n"]] for x, y, d in g["at"]]} for g in sorted(groups.values(), key=lambda g: g["who"][0])]
        diffs = [{"n": d["n"], "start": d["start"], "end": d["end"], "ref": d["ref"], "out": d["out"], "ctx": d["ctx"],
                  "who": sorted(w for o in outs if any(z[2] == d["n"] for z in o["at"]) for w in o["who"])} for d in ds]
        audio[k] = str(PRIV / src[k])
        items.append({"id": k, "ref": r, "outs": outs, "diffs": diffs})
    audio = to_flac(audio)
    dump = lambda o: json.dumps(o, ensure_ascii=False).replace("<", "\\u003c")
    sheet = hashlib.sha256(dump(items).encode()).hexdigest()
    html = Path(__file__).with_name("judge_page.html").read_text(encoding="utf-8")
    for mark, value in (("/*ITEMS*/[]", items), ('/*SHEET*/""', sheet), ("/*AUDIO*/{}", audio)):
        assert html.count(mark) == 1, mark
        html = html.replace(mark, dump(value))
    out.write_text(html, encoding="utf-8")
    key_path.write_text(json.dumps({"sheet": sheet, "ref_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(), "key": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out}: 問題 {len(items)}（B {sum(i['id'][0] == 'b' for i in items)}、C {sum(i['id'][0] == 'c' for i in items)}）、"
          f"判定する所 {sum(len(i['diffs']) for i in items)}、{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    assert spans("畑を耕す朝", "畑を起こす夜") == [(2, 3, 2, 4), (4, 5, 5, 6)]
    main()
