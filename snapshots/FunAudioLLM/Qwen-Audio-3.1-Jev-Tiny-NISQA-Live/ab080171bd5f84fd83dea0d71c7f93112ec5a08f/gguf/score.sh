#!/bin/sh
set -eu
case "$#" in
    2) model=$1; set -- --audio "$2" ;;
    4)
        if [ "$2" != "--batch" ]; then exit 2; fi
        model=$1; set -- --batch-audio-dir "$3" --batch-manifest-out "$4" ;;
    *) echo "Usage: sh score.sh MODEL.gguf RECORDING.wav | MODEL.gguf --batch AUDIO_DIR MANIFEST.json" >&2; exit 2 ;;
esac
exec "${AUDIOCPP_CLI:-audiocpp_cli}" \
    --task cls --family qwen_audio_jev --backend cpu --threads 4 \
    --model "$model" "$@" \
    --text 'Rate the overall perceptual speech quality from 1 to 5.' \
    --request-option 'question_id=quality' \
    --request-option 'decision_type=score' \
    --request-option 'criteria=["Very poor (1)","Poor (2)","Fair (3)","Good (4)","Excellent (5)"]' \
    --request-option 'score_values=[1,2,3,4,5]'
