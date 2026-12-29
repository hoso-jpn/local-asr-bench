#!/usr/bin/env python3
"""正解文を確かめる作業ページを、1 つの HTML ファイルで作る。モデルは使わない。音声も中に入れる（FLAC、劣化なし）。

- 切り出しのフォルダ（segments.tsv と wav）を順に並べる。text があれば入力欄に入れ、無ければ空にする（C）
- 耳で確かめる所は --checks の JSON で渡す（private/ に置く）
    [{"id": "b047", "question": "...", "extra": [["切る前", "b_2/check/b047_uncut.wav"]],
      "options": [{"key": "ok", "label": "...", "audio": "b_2/b047.wav", "need_memo": false}]}]
  音声の場所は JSON のあるフォルダから。audio を書いた選択肢を選ぶと、その音声を正解文の対象にする
  "audio" と "title" を確認そのものに書くと、文の入力欄が無い、聞くだけのカードになる（E）
- --manuscript c_1.wav=原稿.txt を渡すと、その録音の区切りの横に原稿を表示する。入力欄は空のまま。
  おおよその位置は、話した時間の割合と、利用者が原稿から足した文の位置だけで決める。モデルの出力は使わない
- 入力はブラウザに自動保存し、JSON でも書き出し・読み込みできる
使い方: python make_ref_page.py private/ref_check.html private/b_1 private/b_2 ... [--checks private/ref_checks.json] [--manuscript ...]
"""
import argparse
import base64
import csv
import io
import json
import re
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
TERMS = REPO / "public/terms"


def tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--checks", type=Path)
    ap.add_argument("--manuscript", action="append", default=[])
    a = ap.parse_args()
    reading = {r["term"]: r["reading"] for r in tsv(TERMS / "terms50.tsv")}
    term = {r["utt_id"]: r["term"] for r in tsv(TERMS / "sentences_b.tsv")}
    checks = {c["id"]: c for c in json.loads(a.checks.read_text(encoding="utf-8"))} if a.checks else {}
    audio = {}

    def add(path):
        key = path.resolve().relative_to(a.out.resolve().parent).as_posix()
        if key not in audio:
            x, sr = sf.read(path, dtype="int16")
            buf = io.BytesIO()
            sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
            audio[key] = base64.b64encode(buf.getvalue()).decode()
        return key

    def check_of(c):
        base = a.checks.parent
        return {"question": c["question"], "extra": [[n, add(base / p)] for n, p in c.get("extra", [])],
                "options": [{**o, **({"audio": add(base / o["audio"])} if "audio" in o else {})} for o in c["options"]]}

    scripts = {}
    for spec in a.manuscript:
        src, path = spec.split("=", 1)
        paras = [q for q in Path(path).read_text(encoding="utf-8").splitlines() if q.strip()]
        scripts[src] = [{"t": s, "first": i == 0} for q in paras for i, s in enumerate(re.findall(r"[^。]+。?", q.strip()))]

    items = []
    for d in a.dirs:
        rows = tsv(d / "segments.tsv")
        done, total = 0.0, sum(float(r.get("speech_s") or 0) for r in rows)
        for r in rows:
            uid = Path(r["file"]).stem
            it = {"id": uid, "audio": add(d / r["file"]), "source": r["source"], "start": float(r["start"]), "end": float(r["end"]), "text": r.get("text", "")}
            if uid in term:
                it["term"], it["reading"] = term[uid], reading[term[uid]]
            if r["source"] in scripts:
                it["from"], done = done / total, done + float(r["speech_s"])
                it["to"] = done / total
            if uid in checks:
                it["check"] = check_of(checks.pop(uid))
            items.append(it)
    for uid in [k for k, c in checks.items() if "audio" in c]:
        c = checks.pop(uid)
        items.append({"id": uid, "audio": add(a.checks.parent / c["audio"]), "title": c["title"], "text": "", "listen": True, "check": check_of(c)})
    assert not checks, f"対象のない確認: {list(checks)}"
    assert len({i["id"] for i in items}) == len(items), "番号が重なっている"
    dump = lambda o: json.dumps(o, ensure_ascii=False).replace("<", "\\u003c")
    html = (Path(__file__).with_name("ref_page.html")).read_text(encoding="utf-8")
    a.out.write_text(html.replace("/*ITEMS*/[]", dump(items)).replace("/*SCRIPTS*/{}", dump(scripts)).replace("/*AUDIO*/{}", dump(audio)), encoding="utf-8")
    print(f"{a.out}: {len(items)} 件、確認 {sum('check' in i for i in items)} 件、音声 {len(audio)} 本、{a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
