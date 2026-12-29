#!/usr/bin/env bash
# Cold（起動から最初の文字まで）：5 モデル × GPU・CPU × 重みのキャッシュなし・あり を 1 回ずつ、3 周する。
#   run_cold.sh <作業フォルダ> <出力 JSONL>
set -euo pipefail
[ ! -e "$2" ] || { echo "前の結果がある: $2" >&2; exit 1; }
bench=("$1/venvs/tools/bin/python" "$(dirname "$0")/bench_speed.py")
for r in 1 2 3; do for m in whisper cohere nano haas qwen3; do
  t=16; [ $m = qwen3 ] && t=8
  for c in 0 1; do
    "${bench[@]}" cold "$1" "$2" gpu $m 16 $c
    "${bench[@]}" cold "$1" "$2" cpu $m $t $c
  done
done; done
