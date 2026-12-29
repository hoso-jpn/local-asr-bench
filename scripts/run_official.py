#!/usr/bin/env python3
"""公式実装で同じ音声を 1 本ずつ流す。モデルごとに別の仮想環境で動かす。

使い方: python run_official.py {whisper|cohere|nano|haas|qwen3} {auto|fp32} <作業フォルダ> <一覧 TSV> <出力 JSONL>
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

# 外部のコンパイル済みカーネル（kernels-community など）を取りに行かせない。通信もしない
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"

import soundfile as sf
import torch

name, prec, work, lst, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
D = {"whisper": "whisper-large-v3-turbo", "cohere": "cohere-transcribe-2.0", "nano": "cohere-transcribe-2.0-nano",
     "haas": "Haas-ja-v1.5", "qwen3": "Qwen3-ASR-1.7B"}
path = str(work / "official" / D[name])
torch.manual_seed(20261226)

if name == "whisper":
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    dtype = torch.float32 if prec == "fp32" else torch.float16  # モデルカードの使い方は GPU で float16
    proc = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path, dtype=dtype).to("cuda").eval()

    def run(x):
        i = proc(x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to("cuda", dtype)
        g = model.generate(i.input_features, attention_mask=i.attention_mask, language="ja", task="transcribe",
                           do_sample=False, num_beams=1)
        return proc.batch_decode(g, skip_special_tokens=True)[0]
elif name in ("cohere", "nano"):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    kw = {"dtype": torch.float32} if prec == "fp32" else {}
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, device_map="cuda", **kw).eval()
    dtype = model.dtype

    def run(x):
        i = proc.apply_transcription_request(x, language="ja", transcript_mode="verbatim").to("cuda", dtype=dtype)
        g = model.generate(**i, do_sample=False, num_beams=1, max_new_tokens=512)
        r = proc.batch_decode(g, skip_special_tokens=True)
        return r[0] if isinstance(r, list) else r
elif name == "qwen3":
    from qwen_asr import Qwen3ASRModel
    dtype = torch.float32 if prec == "fp32" else torch.bfloat16  # モデルカードの使い方は bfloat16
    model = Qwen3ASRModel.from_pretrained(path, dtype=dtype, device_map="cuda:0", max_new_tokens=512)

    def run(x):
        return model.transcribe(audio=(x, 16000), language="Japanese")[0].text
else:
    import haas_asr
    model = haas_asr.load_model(str(next(Path(path).glob("*.nemo"))), device="cuda",
                                **({"dtype": torch.float32} if prec == "fp32" else {}))  # 既定は GPU で bfloat16
    dtype = next(model.parameters()).dtype

    def run(x):
        r = haas_asr.transcribe(model, [x], mode="verbatim")[0]
        return r if isinstance(r, str) else r.text

out.parent.mkdir(parents=True, exist_ok=True)
with open(lst, encoding="utf-8", newline="") as fh:
    files = [r["file"] for r in csv.DictReader(fh, delimiter="\t")]
t0 = time.time()
with open(out, "w", encoding="utf-8") as fh, torch.inference_mode():
    fh.write(json.dumps({"type": "meta", "model": name, "impl": "official", "dtype": str(dtype), "torch": torch.__version__}) + "\n")
    for f in files:
        x, sr = sf.read(work / "data/fleurs/wav16" / f, dtype="float32")
        assert sr == 16000
        fh.write(json.dumps({"type": "utt", "file": f, "round": 0, "text": run(x).strip()}, ensure_ascii=False) + "\n")
print(name, prec, dtype, len(files), "utt", round(time.time() - t0, 1), "s")
