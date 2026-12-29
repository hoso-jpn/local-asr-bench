#!/usr/bin/env bash
# 速さの本計測（ファイル名の step3）。待機 → GPU（D 全体 × 3 回）→ CPU（先頭約 10 分 × 3 回）→ 待機。
# 5 モデルを 1 回ずつ順に流し、それを 3 周する（時間の経過による偏りを 1 つのモデルに集めない）。
# CPU の電力（RAPL）が読めないと、1 本目で止まる。結果は <作業フォルダ>/runs/speed/ に 1 回 1 行。
#   run_step3.sh <作業フォルダ>
set -euo pipefail
work=$1
here=$(cd "$(dirname "$0")" && pwd)
bench=("$work/venvs/tools/bin/python" "$here/bench_speed.py")
out=$work/runs/speed
head -c1 /sys/class/powercap/intel-rapl:0/energy_uj > /dev/null
for f in main idle; do [ ! -e "$out/$f.jsonl" ] || { echo "前の結果がある: $out/$f.jsonl" >&2; exit 1; }; done
threads() { [ "$1" = qwen3 ] && echo 8 || echo 16; }  # 事前探索の結果（explore.jsonl）
"${bench[@]}" idle "$work" "$out/idle.jsonl"
for r in 1 2 3; do for m in whisper cohere nano haas qwen3; do
  "${bench[@]}" warm "$work" "$out/main.jsonl" gpu $m 16 0 "gpu$r" --settle --need-rapl
done; done
for r in 1 2 3; do for m in whisper cohere nano haas qwen3; do
  "${bench[@]}" warm "$work" "$out/main.jsonl" cpu $m "$(threads $m)" 600 "cpu$r" --settle --need-rapl
done; done
"${bench[@]}" idle "$work" "$out/idle.jsonl"
