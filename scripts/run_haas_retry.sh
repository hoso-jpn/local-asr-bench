#!/bin/bash
# haas_boost_retry.py が使う出力を作る。質だけを見るので、2 つのサーバーを同時に動かしてよい（速さは測らない）
# 使い方: run_haas_retry.sh <作業フォルダ> none|hints
set -e
W=$1; P=$(cd "$(dirname "$0")/.." && pwd); O=$W/runs/haas_retry; F=$W/data/fleurs; mkdir -p "$O"
run() { # 出力名 一覧 音声フォルダ ポート [追加]
  local o=$1 l=$2 a=$3 p=$4; shift 4
  python3 "$P/scripts/run_crispasr.py" --work "$W" --model haas --device gpu --port "$p" --list "$l" --audio-dir "$a" --out "$O/$o.jsonl" "$@" >/dev/null
}
if [ "$2" = none ]; then
  for i in 1 2 3; do run "train_none_$i" "$F/train_part$i.tsv" "$F/wav16_train" $((18100 + i)) & J="$J $!"; done
  for j in $J; do wait "$j"; done
else
  H=$(tail -n +2 "$P/results/haas_boost_retry_hints.tsv" | cut -f2 | paste -sd,)
  one() { local b=$1 port=$2; local x=(); [ "$b" = none ] || x=(--field "hotwords=$H" --field "hotwords_boost=$b")
    run "tgt_$b" "$F/tgt_list.tsv" "$F/wav16_train" "$port" "${x[@]}"; run "dev_$b" "$F/dev_list.tsv" "$F/wav16_dev" "$port" "${x[@]}"; }
  (for b in none 1.5 3 5; do one $b 18111 || exit 1; done) & A=$!
  (for b in 1 2 4; do one $b 18112 || exit 1; done) & B=$!
  wait $A; wait $B
fi
