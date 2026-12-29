#!/usr/bin/env python3
"""正解文の見直しの画面を、1 つの HTML ファイルで作る。文は画面（端末）に出さない。

- 見せるのは、場所、正解文、音声だけ。5 モデルの出力は、その所を確定するまで出さない（ファイルの中でも読めない形にしておく）
- 1 か所ずつ順に決める。確定したら変えられない
使い方: python make_review_page.py <review_targets.py の JSON> <出力 HTML>
"""
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import soundfile as sf

src, out = Path(sys.argv[1]), Path(sys.argv[2])
targets = json.loads(src.read_text(encoding="utf-8"))
audio, items = {}, []
for n, t in enumerate(targets, 1):
    if t["audio"] not in audio:
        x, sr = sf.read(Path(__file__).resolve().parents[2] / "private" / t["audio"], dtype="int16")
        buf = io.BytesIO()
        sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
        audio[t["audio"]] = base64.b64encode(buf.getvalue()).decode()
    assert 0 <= t["start"] <= t["end"] <= len(t["text"])
    hidden = base64.b64encode(json.dumps({"ref": t["ref_norm"], "out": t["output"]}, ensure_ascii=False).encode()).decode()
    items.append({"key": f"{t['id']}#{n}", "id": t["id"], "audio": t["audio"], "text": t["text"], "start": t["start"], "end": t["end"], "hidden": hidden})
dump = lambda o: json.dumps(o, ensure_ascii=False).replace("<", "\\u003c")
html = Path(__file__).with_name("review_page.html").read_text(encoding="utf-8")
for mark, value in (("/*ITEMS*/[]", items), ("/*SOURCE*/\"\"", hashlib.sha256(src.read_bytes()).hexdigest()), ("/*AUDIO*/{}", audio)):
    assert html.count(mark) == 1
    html = html.replace(mark, dump(value))
out.write_text(html, encoding="utf-8")
print(f"{out}: {len(items)} か所、音声 {len(audio)} 本、{out.stat().st_size / 1e6:.1f} MB")
