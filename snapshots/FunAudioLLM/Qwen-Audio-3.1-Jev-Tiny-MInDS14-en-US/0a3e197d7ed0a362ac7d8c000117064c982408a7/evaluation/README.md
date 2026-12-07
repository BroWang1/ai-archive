# Reproduce the three-locale evaluation

To check the reported metrics from the published probabilities, run the following command in this directory. Python's standard library is sufficient.

```bash
python verify_metrics.py
```

## Train and compare both heads

The original study used one BF16-capable NVIDIA L20Z. Start in a fresh Python environment with compatible CUDA builds of PyTorch and TorchAudio and FFmpeg on the path. The commands below fetch the training recipe from FunASR and the inference code from Qwen-Audio-Jev. [FunASR environment setup](https://github.com/modelscope/FunASR/blob/29096a3ed28277d1b3f98a3cb74abe18c219f957/examples/qwen_audio_jev/finetune/README.md)

```bash
study="$PWD"
git clone https://github.com/modelscope/FunASR.git
git -C FunASR fetch origin 29096a3ed28277d1b3f98a3cb74abe18c219f957
git -C FunASR checkout --detach 29096a3ed28277d1b3f98a3cb74abe18c219f957
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git
git -C Qwen-Audio-Jev checkout --detach 6dfc5d75b87f6128a3ad528db5fdb7e3d7a234bb
export FUNASR_SOURCE="$study/FunASR" JEV_SOURCE="$study/Qwen-Audio-Jev"
python -m pip install -e "$FUNASR_SOURCE[train]" -r "$JEV_SOURCE/requirements/hf.txt" openai-whisper pyarrow==24.0.0 soundfile
export JEV_CHECKPOINT="$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d"))')"
export WORK="$study/new-run"
bash reproduce.sh
```

The script verifies the three original Parquet hashes, resolves the published class labels, and splits en-US by a deterministic hash within each class. It holds back approximately 15% per class for validation and 15% for testing. All en-GB and en-AU recordings are reserved for the test. The [split index](split-index.csv) records every source ID and a SHA-256 digest of its decoded signed 16-bit waveform. To avoid passing the class-bearing filenames to the model, the importer writes the original 8 kHz audio files under content hashes. The model receives the same 14-option request for every clip.

FunASR selects the checkpoint with the lowest validation loss. The last commands produce aligned per-recording probabilities, three locale-level reports, and per-intent recall and F1. GPU kernels and library versions can affect individual probabilities. [Frozen protocol](protocol.json) · [Reference scores](paired.jsonl) · [MInDS-14 source at the evaluated revision](https://huggingface.co/datasets/PolyAI/minds14/tree/40ce77cb32a384e4d50a568e1ec39ac804019d33)
