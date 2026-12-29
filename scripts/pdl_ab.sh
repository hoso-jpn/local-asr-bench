#!/bin/bash
# GGML_CUDA_PDL の有無で、速さと出力の再現性を比べる（100 発話、交互に 3 回ずつ）
# 使い方: pdl_ab.sh <作業フォルダ> <モデル> [...]
W=$1; shift
P=$(cd "$(dirname "$0")/.." && pwd)
for m in "$@"; do for r in 1 2 3; do for v in 1 0; do
  GGML_CUDA_PDL=$v python3 "$P/scripts/run_crispasr.py" --work "$W" --device gpu --model "$m" \
    --list "$P/results/sample100.tsv" --audio-dir "$W/data/fleurs/wav16" --out "$W/runs/pdl/${m}_pdl${v}_r$r.jsonl" >/dev/null
done; done; done
