---
license: cc-by-nc-sa-4.0
language:
- en
- de
base_model: FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny
base_model_relation: finetune
tags:
- audio
- speech-quality
- mean-opinion-score
- funasr
- qwen-audio-jev
---

# Rate telephone speech quality with a fine-tuned Jev-Tiny Score head

Given one recording, this **20,692-byte Score head** returns probabilities for five ordered ratings, from very poor (1) to excellent (5), and their weighted mean. FunASR fitted the rating head on 1,020 English audiobook clips played through real phone and Skype calls. Inference reuses the [original Tiny weights](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d). [Project and SDK](https://github.com/QwenAudio/Qwen-Audio-Jev) · [Training and scoring recipe](study/README.md)

## How close are the ratings to listeners?

The held-out NISQA live-talk test set contains **232 German speech recordings** covering 200 call recordings and 32 reference-condition clips. Each reference is the mean of 24 human votes on the same 1–5 scale. Using identical audio, question and candidate order on one NVIDIA L20Z in BF16, the original Tiny had mean absolute error **1.748** rating points. The tuned head had mean absolute error **0.438**. Tuning moved 213 predictions closer to the listener mean, 19 further away and left 0 at the same distance.

| Method | Mean absolute error ↓ | RMSE ↓ | Mean prediction minus listener score | Recording Spearman ↑ | Condition Spearman ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Tiny | 1.748 | 1.916 | 1.723 | 0.328 | 0.561 |
| Training MOS median | 0.891 | 1.093 | -0.559 | undefined (constant) | undefined (constant) |
| Affine calibration of original Tiny | 0.659 | 0.862 | -0.295 | 0.328 | 0.561 |
| FunASR Score head | 0.438 | 0.564 | -0.063 | 0.782 | 0.864 |

The median and affine controls were fitted on the same 1,020 training recordings. The affine control uses the original model’s rating as its sole input and clips its output to 1–5. The tuned head had lower mean absolute error than the training-fitted affine baseline on this test set. Each of the 58 test conditions contributes four recordings. For other languages, microphones, applications or rating questions, measure performance on a representative holdout. [Every test prediction](study/by-file.csv) · [Five probabilities per head and recording](study/paired.jsonl) · [Origin of the recordings and votes](https://huggingface.co/datasets/FunAudioLLM/Jev-NISQA-LIVETALK-Evaluation)

The 200 phone and VoIP clips had mean absolute errors of 1.772 (original) and 0.418 (tuned). The 32 reference-condition clips had errors of 1.597 and 0.568. The test set contains eight speakers in total. [Results by recording type](study/strata.json)

## Hear the original and fine-tuned predictions

Listen to the [noise-impaired reference clip](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=nisqa-live-score) or the [clean reference clip](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=nisqa-live-reference) in the official Space. Run the comparison to see both mapped 1–5 estimates alongside the listener mean for that recording. You can also upload your own recording to compare the two heads.

## Run the C++ model on CPU

The [single-file Q8 model](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/resolve/main/gguf/qwen-audio-3.1-jev-tiny-nisqa-live-q8_0.gguf?download=true) runs locally with audio.cpp. Download the GGUF (1.26 GB), the question script and a WAV, then run the example without Python. On the 232 held-out recordings, the original Tiny Q8 and the trained Q8 had mean absolute errors of 1.767 and 0.431 rating points on an Apple M4. The same trained GGUF had mean absolute error 0.430 on Linux x86-64. [C++ example, results and rebuild instructions](gguf/README.md)

## Score a recording on CPU

Start in a Python 3.12 environment and install matching PyTorch and TorchAudio builds for your hardware. The shell commands download the original Tiny checkpoint (approximately 1.73 GiB), this head, its question and an example recording. The example is `c02_f3.wav`, a noise-impaired reference clip from NISQA. Its listener mean is **1.375**. The original and tuned BF16 runs returned 4.884 and 3.274 respectively. CPU FP32 scores can differ.

```sh
python -m pip install 'torch==2.10.0' 'torchaudio==2.10.0'
python -m pip install 'qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.4.3/qwen_audio_jev-0.4.3-py3-none-any.whl#sha256=521877abb021641cac13bf81a6e20321911dc457c6b9df810142a167e9985dc9'
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir jev-tiny
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live decision-head.json score.safetensors request.json example.wav --local-dir nisqa-head
python -m qwen_audio_jev --backend hf --checkpoint jev-tiny --gpus 0 --input nisqa-head/request.json --decision-head nisqa-head/decision-head.json
```

Look up `answers.quality.mapped_score` for the rating in 1–5. To try your audio, replace the single `audio` path in `request.json` and keep the question, five level descriptions and `score_values` together. For the original model’s result, run the same command with the `--decision-head` option and its argument omitted. For the portable comparison interface, [download the ready-to-upload head ZIP](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/resolve/main/nisqa-live-score.zip?download=true). [Run the same SDK question with the community INT8 graphs](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/30d29739297447b296665f1e62e609c4c075ee41/docs/tiny-onnx.md#use-a-fine-tuned-decision-head)

## Training and credit

The training target was the publisher’s mean opinion score minus one, which converts the listener’s 1–5 values to the trainer’s 0–4 level indices. Training updated the Score weight and bias only. FunASR chose epoch 1 of three by validation loss on 200 separate English recordings. The training and validation files represent 486 and 102 distinct source reader IDs, with no shared reader IDs between them. Exact decoded waveforms are disjoint across all three partitions. Speech used in the original Tiny pretraining is unknown. The output describes perceived audio quality for this question. A mapped score such as 2.7 is a weighted mean over the rating levels. [Split manifest](study/split-index.csv) · [Selection and training parameters](study/protocol.json)

Gabriel Mittag, Babak Naderi, Assmaa Chehadi and Sebastian Möller created the NISQA corpus. The English live training and validation recordings use LibriVox material from the DNS Challenge. The bundled German live-talk example is provided under CC BY 4.0. The derived head carries the original Tiny weight license, CC BY-NC-SA 4.0. [NISQA paper](https://arxiv.org/abs/2104.09494) · [Publisher’s corpus, attributions and terms](https://zenodo.org/records/4728081) · [Bundled audio license](LICENSE_AUDIO.txt) · [Head license](LICENSE)
