---
license: apache-2.0
model_name: WeMM-Embedding-Omni-35B-A3B-GGUF
pipeline_tag: feature-extraction
tags:
- gguf
- llama.cpp
- multimodal
- embedding
- quantized
- multimodal-embedding
- audio-embedding
base_model: tencent/WeMM-Embedding-Omni-35B-A3B
---

# WeMM-Embedding-Omni-35B-A3B-GGUF

[![Hugging Face model collection](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow)](https://huggingface.co/collections/tencent/wemm-embedding) [![Technical Report](https://img.shields.io/badge/%F0%9F%93%84-Technical%20Report-red)](https://arxiv.org/abs/2612.15097) [![WeMM-Embedding on GitHub](https://img.shields.io/badge/GitHub-WeMM--Embedding-black?logo=github)](https://github.com/Tencent/WeMM-Embedding)

[**WeMM-Embedding-Omni**](https://github.com/Tencent/WeMM-Embedding) is a family of universal omnimodal embedding models developed by the WeChat Vision Team at Tencent. Each model maps text, images, visual documents, audio, and video into a shared vector space. It can encode a video together with its soundtrack and process inputs that interleave multiple modalities.

This repository provides **quantized weights in GGUF format for WeMM-Embedding-Omni-35B-A3B**. Other versions: [BF16](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B) · [FP8](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-FP8).

| Language backbone | Full embedding | Supported Matryoshka dimensions |
| --- | ---: | --- |
| Mixture of experts with about 3B active parameters per token | 2048 | 64, 128, 256, 512, 1024, 2048 |

The model derives each input embedding from the L2-normalized final-layer hidden state of a dedicated `<embedding>` token. By default, this token is placed at the end of the input sequence. Choose one dimension for both the query and the index, then rank candidates by cosine similarity.

## Download

The default language tier is **Q6_K**. To download that tier and its companion files, run the following with the Hugging Face CLI. Change `Q6_K` to `Q4_K_M` or `Q8_0` for another tier.

```bash
export MODEL_DIR="$PWD/WeMM-Embedding-Omni-35B-A3B-GGUF"
hf download tencent/WeMM-Embedding-Omni-35B-A3B-GGUF --local-dir "$MODEL_DIR" \
  --include "language-Q6_K.gguf" "mmproj.gguf" "audio.gguf" "frontend.safetensors" "*.json" "*.jinja" \
    "*modeling_whisper.py" "*modeling_bert.py" "LICENSE"
```

The Python hybrid runtime loads the Whisper audio encoder and its Q-Former from the downloaded Python files. Transformers supplies the MoE vision encoder.

The Python hybrid entry point needs the WeMM GGUF runtime (`runtime.gguf.infer`) and its `wemm-gguf-embed` worker. Audio and joint audio-video inference through the native C++ entry point uses the WeMM `wemm-native-embed` runner. Install FFmpeg for media decoding.

## Evaluation

![MMEB-v3 scores by active parameter count and comparisons on public and in-house benchmarks.](assets/omni-performance-overview.png)

The figure shows results for the BF16 checkpoints.

### MMEB-v3

All results in this table were obtained using BF16 checkpoints. The overall MMEB-v3 score is the average across all 190 tasks. Please refer to our [technical report](https://arxiv.org/abs/2612.15097) for results on more benchmarks and details of the evaluation protocols.

| BF16 checkpoint | Overall | Image (37) | Video (18) | Visual document (24) | Audio (11) | Text (53) | Agent (47) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9B | 58.1 | 73.0 | 66.5 | 78.5 | 49.9 | 45.6 | 48.8 |
| 3B | 61.8 | 78.2 | 70.8 | 80.8 | 54.3 | 49.2 | 51.7 |
| 5B | 63.8 | 79.4 | 72.8 | 82.2 | 56.6 | 52.5 | 52.9 |
| 9B | 64.7 | 81.1 | 74.5 | 82.9 | 57.0 | 52.9 | 54.1 |
| **35B-A3B** | **65.4** | **80.8** | **75.1** | **82.7** | **54.1** | **54.8** | **55.2** |

For the base checkpoint’s MMEB-v3 and MVEB benchmark scores, see the [35B-A3B BF16 model card](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B#evaluation).

## Files

| Format | Language file | Language size |
| --- | --- | ---: |
| Q4_K_M | [language-Q4_K_M.gguf](language-Q4_K_M.gguf) | 21.65 GiB |
| Q6_K | [language-Q6_K.gguf](language-Q6_K.gguf) | 28.12 GiB |
| Q8_0 | [language-Q8_0.gguf](language-Q8_0.gguf) | 35.42 GiB |

The default format is **Q6_K**. The three language files share one BF16 `frontend.safetensors` for vision and audio. Keep it and the supplied tokenizer and processor files in the same directory as the selected language file. All three tiers quantize routed and shared expert feed-forward weights and omit the independent vocabulary output projection (`lm_head.weight` in Safetensors and `output.weight` in GGUF). The BF16 input token embedding table is retained.

## Python hybrid inference

Keep `MODEL_DIR` set to the absolute path above. Clone the WeMM runtime and the pinned llama.cpp source. On Linux, install Git, CMake, a C++17 compiler, FFmpeg (including ffprobe and its shared libraries), and matching PyTorch, TorchVision and TorchAudio builds.

```bash
git clone https://github.com/Tencent/WeMM-Embedding.git
cd WeMM-Embedding
export LLAMA_CPP_SOURCE="$PWD/build/llama-src"
git init -q "$LLAMA_CPP_SOURCE"
git -C "$LLAMA_CPP_SOURCE" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$(cat runtime/gguf/llama.cpp.rev)"
git -C "$LLAMA_CPP_SOURCE" checkout --detach FETCH_HEAD
python -m pip install -r runtime/gguf/requirements.txt
cmake -S runtime/gguf -B build/gguf -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \
  -DLLAMA_CPP_SOURCE="$LLAMA_CPP_SOURCE"
cmake --build build/gguf --target wemm-gguf-embed -j
python -m runtime.gguf.infer --model "$MODEL_DIR" \
  --runner "$PWD/build/gguf/bin/wemm-gguf-embed" --device cpu --context 8192 \
  --text 'A dog runs on the grass.' --dim 256 --output embedding.json
```

Switch tiers with `--format Q4_K_M` or `--format Q8_0`. Pass `--image`, `--audio` or `--video` for media. Use `--video` with `--use-audio-in-video` for embedded audio. The Python frontend handles tokenization, media embeddings and MRoPE, and the llama.cpp worker consumes the prepared input. A compatible CUDA PyTorch environment can place the media frontend on GPU using `--device cuda`.

## Native audio and video inference

Use the WeMM release build of `wemm-native-embed` with `mmproj.gguf` for
vision and `audio.gguf` for audio. All three language files include the
native tokenizer. The Python hybrid loader uses the same language files
with `frontend.safetensors`.

Build the runner from the same release checkout and pinned llama.cpp source
used above. Install FFmpeg and FFprobe for media decoding.

Save this example as `requests.json`. Run the example from the WeMM repository root to use its bundled media.

```json
{
  "embedding_token_id": 248077,
  "image_token_id": 248056,
  "video_token_id": 248057,
  "audio_token_id": 248076,
  "mrl_dimensions": [256, 1024],
  "contiguous_embeddings": true,
  "cases": [
    {
      "name": "audio",
      "audio": "assets/bunny.wav",
      "prompt": "\n<|im_start|>user\n<__audio__><|im_end|>\n<embedding>"
    },
    {
      "name": "av",
      "video": "assets/bunny.mp4",
      "use_audio_in_video": true,
      "prompt": "\n<|im_start|>user\n<|vision_start|><__media__><|vision_end|><|im_end|>\n<embedding>"
    }
  ]
}
```

```bash
cmake --build build/gguf --target wemm-native-embed -j
RESULT_DIR="$(mktemp -d)"
build/gguf/bin/wemm-native-embed --model "$MODEL_DIR/language-Q6_K.gguf" \
  --mmproj "$MODEL_DIR/mmproj.gguf" --input requests.json --output "$RESULT_DIR/vectors.json" \
  --audio-gguf "$MODEL_DIR/audio.gguf"
```

## Citation

```bibtex
@techreport{wemm-embedding-omni,
  title = {WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales},
  author = {Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Qijie Wei and Guanyou He and Jinjing Huang and Chen Ling and Rihong Qiu and Feng Lin and Fengyun Rao and Jing Lyu},
  institution = {WeChat Vision, Tencent},
  year = {2026},
  eprint = {2612.15097},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.15097}
}

@article{wemm-embedding,
  title = {WeMM-Embedding: WeChat Multi-Modal Embedding Technical Report},
  author = {Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Fengyun Rao and Jing Lyu},
  year = {2026},
  eprint = {2608.24053},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2608.24053}
}
```

## License

Tencent releases the WeMM-Embedding-Omni model weights under [Apache License 2.0](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-GGUF/blob/main/LICENSE). Third-party components listed in that file retain their original licenses.

Tencent-authored code is covered by the Apache License 2.0.
