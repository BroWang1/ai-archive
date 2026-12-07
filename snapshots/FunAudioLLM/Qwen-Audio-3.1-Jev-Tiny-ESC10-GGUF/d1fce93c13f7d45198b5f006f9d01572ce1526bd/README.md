---
pipeline_tag: audio-classification
license: cc-by-nc-sa-4.0
base_model: FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10
base_model_relation: quantized
tags:
- gguf
- audio
- audio-cpp
- esc-10
- environmental-sound-classification
---

# Qwen-Audio-3.1-Jev-Tiny-ESC10 GGUF

Classify a five-second recording into one of ten environmental sound categories on an Apple Silicon CPU. This single-file Q8_0 package contains the fine-tuned Jev-Tiny, its tokenizer, model configuration, and license notices. It runs with the Jev implementation in audio.cpp. [Original BF16 checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10) · [audio.cpp by 0xShug0 and contributors](https://github.com/0xShug0/audio.cpp/tree/6f2aa494b0a129401d0b853b51b318d697c8e9b3)

## Run a WAV file on CPU

Start in an empty working directory with Git, CMake 3.20 or later, Ninja, a C++ compiler, curl and the Hugging Face `hf` CLI. These commands build the CPU runtime from the revision used for the evaluation.

```sh
git init -q audio.cpp
git -C audio.cpp fetch --depth 1 https://github.com/0xShug0/audio.cpp.git 6f2aa494b0a129401d0b853b51b318d697c8e9b3
git -C audio.cpp checkout -q --detach FETCH_HEAD
cmake -S audio.cpp -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=qwen_audio_jev \
  -DAUDIOCPP_DEPLOYMENT_BUILD=ON -DENGINE_ENABLE_CUDA=OFF \
  -DENGINE_ENABLE_METAL=OFF -DENGINE_ENABLE_ANE=OFF -DENGINE_ENABLE_OPENMP=OFF
cmake --build build --target audiocpp_cli --parallel 4
```

Download the weights and a held-out example. Set `--audio` to your own WAV path to classify another clip. Keep the question and ten options in this order.

```sh
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10-GGUF \
  qwen-audio-3.1-jev-tiny-esc10-q8_0.gguf --local-dir .
curl -fL --retry 2 -o example.wav \
  https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/5-200461-A-11.wav
build/bin/audiocpp_cli --task cls --family qwen_audio_jev --backend cpu --threads 4 \
  --model qwen-audio-3.1-jev-tiny-esc10-q8_0.gguf --audio example.wav \
  --text 'Which sound is most prominent in audio_0?' \
  --request-option question_id=q1 --request-option decision_type=choice \
  --request-option 'criteria=["chainsaw","clock tick","crackling fire","crying baby","dog","helicopter","rain","rooster","sea waves","sneezing"]'
```

The `custom_schema_output` line contains the selected class and all ten probabilities under `data.answers.q1`. The example returned `sea waves` with probability `0.9302` on an Apple M4. [Example recording credit](https://freesound.org/s/200461/)

## Evaluation

All four models used the same question and option order on ESC-10 fold 5, with eight clips per class. The specialist trained on folds 1–3 and used fold 4 for validation. The table covers this single split. [Training notebook](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/esc10.ipynb) · [BF16 training and evaluation details](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10/tree/2f7b32b132efecbac6a2f4921f2dbf13c490080c)

| Model | Runtime | Correct / 80 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| Original Tiny BF16 | Jev, NVIDIA L20Z | 59 | 73.75% | 0.7006 |
| Original Tiny Q8_0 | audio.cpp, Apple M4 CPU | 60 | 75.00% | 0.7104 |
| ESC-10 specialist BF16 | Jev, NVIDIA L20Z | 76 | 95.00% | 0.9488 |
| ESC-10 specialist Q8_0 | audio.cpp, Apple M4 CPU | 76 | 95.00% | 0.9488 |

The specialist Q8_0 and specialist BF16 selected the same class on all 80 clips. The CPU evaluation used four threads in one loaded session per model. The original Q8_0 reference comes from the audio.cpp community. [Base Q8_0 checkpoint and revision](https://huggingface.co/audio-cpp/Audio-Decision/tree/0912796a3ac31e46cea04c4ac5ebbfeb3003a9fb/qwen-audio-jev)

Two passes on a 16 GB Apple M4 processed the 400 seconds of test audio in 50.2 and 59.6 seconds including model loading (6.7–8.0× real time). The median request time per five-second clip was 0.60–0.69 seconds. These timings used the specialist Q8_0 in batches of 80 files with four CPU threads.

## Rebuild the GGUF

Run these commands in the same shell and directory used to build the runtime. Use the displayed input directory name to reproduce the GGUF metadata. The converter embeds that directory name in `general.name`.

```sh
cmake --build build --target audiocpp_gguf --parallel 4
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10 \
  --revision 2f7b32b132efecbac6a2f4921f2dbf13c490080c \
  --local-dir Qwen-Audio-3.1-Jev-Tiny-ESC10
python3 audio.cpp/tools/gguf/qwen_audio_jev_convert.py \
  --source Qwen-Audio-3.1-Jev-Tiny-ESC10 --converter build/bin/audiocpp_gguf \
  --type q8_0 --output rebuilt.gguf
shasum -a 256 rebuilt.gguf
```

Two independent conversions of the pinned source using the Apple Silicon build produced SHA-256 `3fd3cbc6836f38b188f19438cb19f7b55bbbd88c3c335d71244d6c2c9c38db76` (1,259,913,952 bytes). [Pinned converter source](https://github.com/0xShug0/audio.cpp/blob/6f2aa494b0a129401d0b853b51b318d697c8e9b3/tools/gguf/qwen_audio_jev_convert.py)

## Attribution and license

The Qwen-Audio-Jev weights from FunAudioLLM and this quantization carry the CC BY-NC-SA 4.0 license. The upstream implementation and tokenizer assets retain their original notices, embedded in the GGUF. [Weight license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10-GGUF/blob/main/LICENSE) · [Upstream notices](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10/blob/2f7b32b132efecbac6a2f4921f2dbf13c490080c/THIRD_PARTY_NOTICES.md)

Karol J. Piczak compiled ESC-50 from recordings by Freesound contributors. The ESC-10 subset used for training and evaluation is distributed under CC BY. [Dataset and individual recording credits](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) · [Piczak, ACM Multimedia 2015](https://doi.org/10.1145/2733373.2806390)
