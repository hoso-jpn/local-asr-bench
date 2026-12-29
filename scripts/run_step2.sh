#!/bin/bash
# 質の計測（ファイル名の step2）：5 モデルに A・B・C・E を流し、続けてヒントありで B・C を流す（GPU、PDL なし、文だけの応答）
# 質だけを見るので、モデルどうしは同時に動かす（速さは測らない）。どの音声も、モデルごとに 1 本ずつ順に処理する
# 使い方: run_step2.sh <作業フォルダ> none|hint
set -u
W=$1; P=$(cd "$(dirname "$0")/../.." && pwd); O=$P/private/step2/runs; mkdir -p "$O"
PY=$W/venvs/tools/bin/python; R=$P/private/ref_final.json
audio() { "$PY" -c "import json,sys;d=json.load(open('$R'));print(*['$P/private/'+r['audio'] for r in d['refs']+d['silent'] if r['set'] in sys.argv[1]],sep='\n')" "$1"; }
run() { # 出力名 モデル ポート [追加]
  local o=$1 m=$2 p=$3; shift 3
  python3 "$P/public/scripts/run_crispasr.py" --work "$W" --model "$m" --device gpu --port "$p" --out "$O/$o.jsonl" --field response_format=json "$@" >"$O/$o.log" 2>&1 || echo "失敗: 終了コード $?"
}
if [ "$2" = none ]; then
  mapfile -t A < <(tail -n +2 "$P/public/results/fleurs_manifest.tsv" | cut -f2 | sed "s|^|$W/data/fleurs/wav16/|")
  mapfile -t X < <(audio BCE)
  [ ${#A[@]} = 650 ] && [ ${#X[@]} = 150 ] || { echo "本数が違う ${#A[@]} ${#X[@]}"; exit 1; }
  i=0; for m in whisper cohere nano haas; do i=$((i + 1)); (run "none_${m}_1" $m $((18200 + i)) "${A[@]}" "${X[@]}") & done
  run none_qwen3_1 qwen3 18205 "${A[@]:0:325}" & run none_qwen3_2 qwen3 18206 "${A[@]:325}" "${X[@]}" &
else
  mapfile -t X < <(audio BC); [ ${#X[@]} = 130 ] || exit 1
  H=$(awk -F'\t' 'NR>1 && $1!=""{print $2}' "$P/public/results/hint_list.tsv")
  C=$(paste -sd, <<<"$H"); J=$("$PY" -c "import sys;print('、'.join(sys.argv[1].split()))" "$H")
  run hint_whisper_1 whisper 18201 --field "prompt=$J" "${X[@]}" &
  i=1; for m in cohere nano haas qwen3; do i=$((i + 1)); (run "hint_${m}_1" $m $((18200 + i)) --field "hotwords=$C" --field hotwords_boost=2 "${X[@]}") & done
fi
wait
