#!/usr/bin/env bash
# Run with the pinned FunASR, Jev and original Tiny directories from README.md.
set -euo pipefail
: "${FUNASR_SOURCE:?Path to the FunASR checkout}"
: "${JEV_SOURCE:?Path to the Qwen-Audio-Jev checkout}"
: "${JEV_CHECKPOINT:?Path to the complete original Tiny checkpoint}"
: "${WORK:?New directory for this study}"
study="$(cd "$(dirname "$0")" && pwd)"
mkdir "$WORK"
work="$(cd "$WORK" && pwd)"
recipe="$FUNASR_SOURCE/examples/qwen_audio_jev/finetune"
export PYTHONPATH="$JEV_SOURCE/src:$FUNASR_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
cp "$study/fetch.py" "$study/prepare.py" "$study/evaluate.py" "$study/verify_metrics.py" "$work/"
cd "$work"
python fetch.py
python prepare.py
for split in train validation test; do
  python "$recipe/prepare_parquet.py" --jev-source "$JEV_SOURCE" \
    --parquet "$split.parquet" --id-column path --target-column intent_class \
    --request request.json --split "$split" --output "$split.jsonl"
done
train=(python "$recipe/train.py" --jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT"
       --train train.jsonl --validation validation.jsonl --seq-length 2048)
"${train[@]}" --check-inputs
"${train[@]}" --output run --trainable heads --epochs 3 --learning-rate 0.0001 --seed 42
python "$recipe/export.py" --run run --weights model.pt.best --decision-head --output head
predict=(python "$JEV_SOURCE/benchmark/run.py" --data test.jsonl --checkpoint "$JEV_CHECKPOINT" --gpus 1 --seq-length 2048)
"${predict[@]}" --output original.jsonl
"${predict[@]}" --decision-head head/decision-head.json --output adapted.jsonl
python evaluate.py
python verify_metrics.py
