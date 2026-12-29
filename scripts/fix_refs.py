#!/usr/bin/env python3
"""確認ページの JSON から、確定した正解文と、モデルに渡す音声の一覧を作る（private/ に置く。文は画面に出さない）。

使い方: python fix_refs.py <確認ページの JSON> <その sha256> private/ref_final.json
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PRIV = REPO / "private"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


src, want, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
assert sha(src) == want, "ハッシュが違う"
items = json.loads(src.read_text(encoding="utf-8"))["items"]
sent = {r["utt_id"]: r for r in tsv(REPO / "public/terms/sentences_b.tsv")}
dummies = [r["term"] for r in tsv(REPO / "public/terms/dummies.tsv")]
assert len(items) == 135 and all(i["checked"] is True for i in items) and not any(i["cut"] for i in items)
assert next(i for i in items if i["id"] == "b065")["audio"] == "b065_re/b065.wav"
rows = []
for i in items:
    s = i["id"][0].upper()
    if s == "E":
        continue
    text = i["text"].strip()
    flat = "".join(text.split())
    assert text and not [d for d in dummies if d in flat], i["id"]
    assert s != "B" or sent[i["id"]]["term"] in flat, i["id"]
    rows.append({"id": i["id"], "set": s, "audio": i["audio"], "audio_sha256": sha(PRIV / i["audio"]), "text": text})
assert [sum(r["set"] == s for r in rows) for s in "BC"] == [100, 30]
silent = [{"id": Path(r["file"]).stem, "set": "E", "audio": f"e/{r['file']}", "audio_sha256": sha(PRIV / "e" / r["file"]), "kind": r["kind"]}
          for r in tsv(PRIV / "e/segments.tsv")]
assert len(silent) == 20
out.write_text(json.dumps({"source": src.name, "source_sha256": want, "refs": rows, "silent": silent}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"B {sum(r['set'] == 'B' for r in rows)}、C {sum(r['set'] == 'C' for r in rows)}、E {len(silent)}\n{out.name} sha256 {sha(out)}")
