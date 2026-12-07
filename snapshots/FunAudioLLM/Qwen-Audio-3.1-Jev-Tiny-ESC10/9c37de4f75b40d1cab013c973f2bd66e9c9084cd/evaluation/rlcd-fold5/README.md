# Reproduce the post-SFT calibration run

The three JSONL files contain the exact audio questions, targets and recording order used in this run. They refer to source WAVs under `audio/`. Set `ESC50_ROOT` to the extracted ESC-50 directory containing `audio/`. The original release is by Karol J. Piczak and the Freesound contributors. [Source audio at the evaluated revision](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) · [Recording credits and licenses](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-ESC10-CrossValidation/blob/f01da53c53ad9356be08de63a11f75a340a633f3/predictions.csv)

Use the Linux BF16 GPU environment in the [FunASR recipe](https://github.com/modelscope/FunASR/blob/d7379ad0beb1cbfb848a084b04a27337ac3a943c/examples/qwen_audio_jev/finetune/README.md). Set `JEV_SOURCE` to the Jev SDK checkout and `RECIPE` to the FunASR example directory. Run these commands in Bash from a fresh work directory.

```bash
set -euo pipefail
export JEV_SOURCE=/path/to/Qwen-Audio-Jev
export RECIPE=/path/to/FunASR/examples/qwen_audio_jev/finetune
export ESC50_ROOT=/path/to/ESC-50
export WORK="$(pwd)"
gpus="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${gpus%%,*}"
git -C "$JEV_SOURCE" checkout 2379a53f6a5fdb6923d1a557ffa0df808fd963b3
git -C "$RECIPE" fetch --depth 1 origin d7379ad0beb1cbfb848a084b04a27337ac3a943c
git -C "$RECIPE" checkout d7379ad0beb1cbfb848a084b04a27337ac3a943c
ln -s "$ESC50_ROOT/audio" "$WORK/audio"

python - <<'PY'
from pathlib import Path
from hashlib import sha256
from huggingface_hub import hf_hub_download

model = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10"
expected = {
    "train.jsonl": "25a522fa20252caa14eab9f8bff8bbe9be37753fda27e37e7c95194bcc9d17b6",
    "validation.jsonl": "68f03f99981a4cc1c780d98c65fa1a031837487714dba0d05311c2ee7e7f191e",
    "test.jsonl": "014c6b9ece35fa4e1a96a62d7c8f28182aaaaeb4ce024807a32ca33462984a5d"
}
for name, digest in expected.items():
    data = Path(hf_hub_download(model, f"evaluation/rlcd-fold5/{name}")).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Manifest differs from this experiment: {name}")
    Path(name).write_bytes(data)
PY
SFT=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10", revision="423dc90c3ba1e25ebb6e5ce194a8277653ecd052"))')
args=(--jev-source "$JEV_SOURCE" --checkpoint "$SFT" --objective rlcd
      --train "$WORK/train.jsonl" --validation "$WORK/validation.jsonl"
      --trainable heads --learning-rate 0.00005 --seed 42 --output "$WORK/run")
python "$RECIPE/train.py" "${args[@]}" --epochs 1
python "$RECIPE/train.py" "${args[@]}" --epochs 2 --resume
python "$RECIPE/export.py" --run "$WORK/run" --weights model.pt.best --output "$WORK/export"
for stage in sft rlcd; do
  ckpt="$SFT"
  if [[ "$stage" == rlcd ]]; then ckpt="$WORK/export"; fi
  PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/run.py" \
    --gpus 1 --data "$WORK/test.jsonl" --checkpoint "$ckpt" --output "$WORK/$stage.jsonl"
  PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/evaluate.py" --choice-calibration \
    --data "$WORK/test.jsonl" --predictions "$WORK/$stage.jsonl" --output "$WORK/$stage.metrics.json"
done
```

The run selected epoch 1 by validation Brier. Its held-out Brier was 0.07273, compared with 0.07137 for SFT. `choice.safetensors` contains the selected run’s two changed Choice tensors for inspection. The complete export can be reproduced by training. See `run.json` for checkpoint hashes, split IDs and validation values, and `predictions.csv` for the two probability vectors for every test recording.
