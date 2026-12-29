# 出典とライセンス（Attribution）

## FLEURS

A（と、A の発話をつないだ D）は FLEURS の日本語（`ja_jp`）を使った。公開する中身のうち、FLEURS の正解文と、
それに対するモデルの出力・採点結果は FLEURS に由来する。音声そのものは含まない。

- データセット：`google/fleurs`（config `ja_jp`、split `test`、revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`）
- ライセンス：CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）
- 文献：Conneau, A. et al. (2022). FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. arXiv:2205.12446
- 変更：採点のため音声を 16 kHz・モノラル・16 bit に変換した。D は発話を 1 秒の無音をはさんでつないだ。正解文は変更していない

FLEURS is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).

## モデル

各モデルのライセンスとリビジョンは `scripts/sources.json` にある。
