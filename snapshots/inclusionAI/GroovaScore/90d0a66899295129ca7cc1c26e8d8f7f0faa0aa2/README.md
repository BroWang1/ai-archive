---
license: other
license_name: groovascore-academic-research-license
license_link: https://huggingface.co/inclusionAI/GroovaScore/blob/main/LICENSE.txt
library_name: pytorch
tags:
  - audio
  - music
  - music-information-retrieval
  - music-aesthetic-evaluation
  - audio-regression
  - arxiv:2612.11348
---

# 🎧 GroovaScore

[📄 Paper](https://arxiv.org/abs/2612.11348) · [💻 Code & test prompts](https://github.com/inclusionAI/GroovaScore) · [📦 Model files](https://huggingface.co/inclusionAI/GroovaScore/tree/main) · [⚖️ License](https://huggingface.co/inclusionAI/GroovaScore/blob/main/LICENSE.txt)

**GroovaScore** predicts how listeners would rate the aesthetic quality of a music recording. This repository provides four PyTorch checkpoints covering human-created and AI-generated music, with separate models for vocal and instrumental tracks.

## 📊 Scoring dimensions

Each model predicts a continuous score from **1 to 5** for each dimension. Higher scores indicate higher perceived quality.

| Input | Scoring dimensions |
| --- | --- |
| 🎤 **Vocal music** | Melody, Arrangement, Singing, Mixing, Overall |
| 🎹 **Instrumental music** | Melody, Arrangement, Mixing, Overall |

> 📝 **Lyrics** are evaluated separately in the six-dimensional GroovaScore benchmark. The audio checkpoints do not score lyrics. See [Appendix C](https://arxiv.org/pdf/2612.11348v2#page=19) for the text-based evaluation prompt.

## 🧭 Choose a checkpoint

Set the music source (`-s`) and form (`-f`) to select the matching checkpoint. The evaluator does not detect whether a track was AI-generated.

| Music type | Arguments | Checkpoint |
| --- | --- | --- |
| Human-created vocal | `-s human -f vocal` | [`human_vocal.safetensors`](https://huggingface.co/inclusionAI/GroovaScore/blob/main/human_vocal.safetensors) |
| Human-created instrumental | `-s human -f instrument` | [`human_instrument.safetensors`](https://huggingface.co/inclusionAI/GroovaScore/blob/main/human_instrument.safetensors) |
| AI-generated vocal | `-s ai -f vocal` | [`ai_vocal.safetensors`](https://huggingface.co/inclusionAI/GroovaScore/blob/main/ai_vocal.safetensors) |
| AI-generated instrumental | `-s ai -f instrument` | [`ai_instrument.safetensors`](https://huggingface.co/inclusionAI/GroovaScore/blob/main/ai_instrument.safetensors) |

## 🚀 Quick start

### Install the toolkit and download the weights

```bash
git clone https://github.com/inclusionAI/GroovaScore.git
cd GroovaScore
python -m pip install -r requirements.txt huggingface_hub safetensors einops tqdm

# Download all four checkpoints
hf download inclusionAI/GroovaScore --include "*.safetensors" --local-dir ./ckpt
```

To download **one checkpoint**, replace `--include "*.safetensors"` with its filename, such as `human_vocal.safetensors`. The evaluator looks in `./ckpt` by default. Use `--ckpt_dir` to specify another directory.

> 💡 **First run** · The evaluator loads [OpenMuQ/MuQ-large-msd-iter](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter) separately for audio feature extraction. You’ll need internet access unless MuQ is already cached.

### Evaluate one or more tracks

```bash
# Single track — human-created vocal music
python eval.py -i /path/to/song.wav -o ./results/human_vocal -s human -f vocal

# Batch — AI-generated instrumental music
python eval.py -i /path/to/tracks -o ./results/ai_instrument -s ai -f instrument
```

- **Input** — Pass an audio file, a directory, or a text file with one audio path per line. Supported formats are `.wav`, `.mp3`, and `.flac`.
- **Batch evaluation** — Group tracks by source and form. Make sure filenames are unique even after removing their extensions.

### Output files

The evaluator saves results in the directory specified by `-o`.

| File | Contents |
| --- | --- |
| `result_groovascore.json` | Scores for each track, keyed by filename without the extension |
| `result_vocal_average.json` | Mean scores for vocal tracks |
| `result_ins_average.json` | Mean scores for instrumental tracks |

Each run replaces the per-track file and appends one entry to the corresponding averages file.

## ⚖️ License

Copyright (c) 2026 Ant Group. All rights reserved.

The [GroovaScore Academic Research License](https://huggingface.co/inclusionAI/GroovaScore/blob/main/LICENSE.txt) permits **non-commercial academic research only**. Commercial use and production deployment are prohibited.

Redistribution requires the copyright notice and a complete copy of the license. Third-party components, including the separately downloaded MuQ weights, retain their own licenses.

## 📚 Citation

```bibtex
@misc{wu2026groovascore,
  title         = {{GroovaScore}: A Benchmark for Music Aesthetic Evaluation of Human-Created and {AI}-Generated Vocal and Instrumental Music},
  author        = {Xinda Wu and Haoyu Wang and Fangqing Teng and Zhiyu Cui and Chenyang Yang and Yiyuan Peng and Lifang Wang and Guobin Ma and Guochen Yu and Yuan Zhou and Jinjie Gu and Huan Wang and Pengcheng Zhu},
  year          = {2026},
  eprint        = {2612.11348},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  doi           = {10.48550/arXiv.2612.11348},
  url           = {https://arxiv.org/abs/2612.11348}
}
```
