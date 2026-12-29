#!/usr/bin/env python3
"""正解文の見直しの決定を反映し、直したあとの正解文を別のファイルに書く。直す前のファイルは変えない。文は画面に出さない。

使い方: python apply_review.py <見直しの JSON> <その sha256> <対象の JSON> private/ref_final.json private/ref_final_reviewed.json
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


review, want, targets, before, after = Path(sys.argv[1]), sys.argv[2], *map(Path, sys.argv[3:6])
assert sha(review) == want, "見直しのハッシュが違う"
r = json.loads(review.read_text(encoding="utf-8"))
t = json.loads(targets.read_text(encoding="utf-8"))
assert r["targets_sha256"] == sha(targets) and len(r["items"]) == len(t), "対象が違う"
assert not after.exists(), "もう反映してある（見直しは 1 回だけ）"
d = json.loads(before.read_text(encoding="utf-8"))
text = {x["id"]: x["text"] for x in d["refs"]}
fixed = set()
for i in r["items"]:
    assert i["choice"] in ("keep", "unsure", "fix") and i["before"] == text[i["id"]], i["key"]
    if i["choice"] == "fix":
        assert i["text"].strip() and i["text"] != text[i["id"]], i["key"]
        text[i["id"]] = i["text"]
        fixed.add(i["id"])
term = {x["utt_id"]: x["term"] for x in tsv(REPO / "public/terms/sentences_b.tsv")}
dummies = [x["term"] for x in tsv(REPO / "public/terms/dummies.tsv")]
for k, v in text.items():
    flat = "".join(v.split())
    assert k not in term or term[k] in flat, f"用語が無い: {k}"
    assert not [w for w in dummies if w in flat], f"ダミーが出ている: {k}"
for x in d["refs"]:
    x["text"] = text[x["id"]]
n = Counter(i["choice"] for i in r["items"])
d["review"] = {"file": review.name, "sha256": want, "before_sha256": sha(before), "counts": dict(n), "fixed_ids": sorted(fixed)}
after.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"対象 {len(t)}：正解文のまま {n['keep']}、直す {n['fix']}（{len(fixed)} 文：B {sum(k[0] == 'b' for k in fixed)}、C {sum(k[0] == 'c' for k in fixed)}）、判断できない {n['unsure']}")
print(f"{before.name} {sha(before)}\n{after.name} {sha(after)}")
