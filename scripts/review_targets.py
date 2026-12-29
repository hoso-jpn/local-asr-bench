#!/usr/bin/env python3
"""正解文の見直しの対象を取り出す。モデル別の数や、出力の文は画面に出さない。

- ヒントなしの B と C。フィラーを除き「まぁ」をそろえ、jacer の strict の正規化をかけて比べる
- 5 モデルとも正解文と合っている文字を境目にし、その間のひと続きの部分を「所」とする
- 5 モデルの出力がその部分で全部同じで、正解文と違う所を、すべて対象にする
使い方: python review_targets.py <正解文の JSON> <対象の JSON>  /  --test
"""
import json
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein


def matches(ref, hyp):
    """合っている文字の対応 {正解の位置: 出力の位置}"""
    out = {}
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag == "equal":
            out.update(zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end)))
    return out


def places(ref, hyps):
    """[(正解の始まり, 終わり, 5 モデルに共通の出力)]。始まり = 終わりのときは、文字の間に足されている"""
    ms = [matches(ref, h) for h in hyps]
    anchors = [-1] + [i for i in range(len(ref)) if all(i in m for m in ms)] + [len(ref)]
    pos = [{-1: -1, len(ref): len(h), **m} for h, m in zip(hyps, ms)]
    out = []
    for a, b in zip(anchors, anchors[1:]):
        parts = {h[p[a] + 1:p[b]] for h, p in zip(hyps, pos)}
        if len(parts) == 1 and (part := parts.pop()) != ref[a + 1:b]:
            out.append((a + 1, b, part))
    return out


def raw_span(raw, norm, a, b):
    """正規化した文での範囲を、元の正解文での範囲に直す（画面で印を付けるため）"""
    m = {j: i for i, j in matches(raw, norm).items()}
    lo = max((m[j] + 1 for j in range(a) if j in m), default=0)
    hi = min((m[j] for j in range(b, len(norm)) if j in m), default=len(raw))
    return (lo, max(lo, hi))


def test():
    same = lambda h, n=5: [h] * n
    assert places("畑を耕す", same("畑を耕す")) == []
    assert places("畑を耕す", same("畑を起こす")) == [(2, 3, "起こ")]
    assert places("畑を耕す", same("畑を起こす", 4) + ["畑を耕す"]) == []  # 1 モデルでも違えば対象にしない
    assert places("畑を耕す", same("畑を耕すよ")) == [(4, 4, "よ")]
    assert places("朝に水をやる", ["朝に水やる"] * 4 + ["昼に水やる"]) == [(3, 4, "")]  # ほかの所の違いは影響しない
    assert raw_span("畑を、 耕す。", "畑を耕す", 2, 3) == (2, 5)
    print("テスト通過")


def main():
    import jacer
    from step2_lib import MODELS, load_refs, load_runs, squeeze
    refs, (runs, _) = load_refs(sys.argv[1]), load_runs("none")
    src = {r["id"]: r for r in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["refs"]}
    out, uneven = [], 0
    for s in "BC":
        for k, raw in refs[s].items():
            pairs = [jacer.normalize_pair(squeeze(raw), squeeze(runs[m][k] or ""), "cer_strict") for m in MODELS]
            if len({p[0] for p in pairs}) != 1:
                uneven += 1  # 相手によって正解側の形が変わった
                continue
            ref = pairs[0][0]
            for a, b, hyp in places(ref, [p[1] for p in pairs]):
                lo, hi = raw_span(raw, ref, a, b)
                out.append({"id": k, "set": s, "audio": src[k]["audio"], "text": raw, "start": lo, "end": hi,
                            "ref_norm": ref[a:b], "around": [ref[max(0, a - 10):a], ref[b:b + 10]], "output": hyp})
    Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"見直しの対象 {len(out)} か所（{len({o['id'] for o in out})} 本）。正解側の形がそろわず調べられなかった文 {uneven} 本")


if __name__ == "__main__":
    test() if sys.argv[1] == "--test" else main()
