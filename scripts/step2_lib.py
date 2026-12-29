"""質の計測（ファイル名の step2）の出力と正解文を読み、同じ正規化をかける。score_step2.py と review_targets.py が使う。"""
import csv
import json
import os
from pathlib import Path

from fillers import clean
from space_rate import GAP

REPO = Path(__file__).resolve().parents[2]
PRIV = REPO / "private"
MODELS = ["whisper", "cohere", "nano", "haas", "qwen3"]


def tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_refs(path=None):
    """{集合: {番号: 正解文}}。E は空文字"""
    d = json.loads(Path(path or PRIV / "ref_final.json").read_text(encoding="utf-8"))
    r = {"A": {Path(x["file"]).stem: x["ref"] for x in tsv(REPO / "public/results/fleurs_manifest.tsv")}, "B": {}, "C": {}}
    for x in d["refs"]:
        r[x["set"]][x["id"]] = x["text"]
    r["E"] = {x["id"]: "" for x in d["silent"]}
    return r


def load_runs(kind):
    """{モデル: {番号: 出力の文（失敗は None）}}, [meta と summary]"""
    out, info = {}, []
    for m in MODELS:
        out[m] = {}
        for p in sorted(Path(os.environ.get("STEP2_RUNS", PRIV / "step2/runs")).glob(f"{kind}_{m}_*.jsonl")):
            for d in map(json.loads, open(p, encoding="utf-8")):
                if d["type"] == "utt":
                    k = Path(d["file"]).stem
                    assert k not in out[m], (p.name, k)
                    out[m][k] = d["text"]
                else:
                    info.append({"run": p.stem, **d})
    return out, info


def squeeze(t):
    return GAP.sub("", clean(t))
