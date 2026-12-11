---
library_name: gguf
license: other
license_name: apache-2.0
license_link: LICENSE
base_model: tencent/WeMM-Embedding-2B
pipeline_tag: feature-extraction
tags:
- sentence-transformers
- multimodal-embedding
- text-embedding
- image-embedding
- video-embedding
- mrl
- gguf
language:
  - zh
  - en
---

# WeMM-Embedding-2B-GGUF

[![Hugging Face](https://img.shields.io/badge/🤗-Hugging%20Face-yellow)](https://huggingface.co/collections/tencent/wemm-embedding)
[![Technical Report](https://img.shields.io/badge/📄-Technical%20Report-red)](https://arxiv.org/abs/2608.24053)
[![GitHub](https://img.shields.io/badge/GitHub-WeMM--Embedding-black?logo=github)](https://github.com/Tencent/WeMM-Embedding)

WeMM-Embedding-2B-GGUF is a Qwen3.5-based encoder for text, images, videos, and visual documents rendered as images. It accepts individual modalities or interleaved inputs and returns a 2,048-dimensional L2-normalized embedding. It derives from Tencent's official WeMM-Embedding-2B BF16 checkpoint. [BF16 source revision](https://huggingface.co/tencent/WeMM-Embedding-2B/tree/bbd6cd4bf52cfc6716f752a2df80b2706720bd95)

## Installation

The inference source and dependency list are included in [`runtime/`](runtime/). Run the commands from the downloaded model directory with Python 3.10 or newer, CMake, and a C++17 compiler. The runtime uses the original Hugging Face processor and BF16 visual encoder, then runs the quantized language layers through a llama.cpp worker.

```bash
python -m pip install -r runtime/requirements.txt
cmake -S runtime -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8 --target wemm-gguf-embed
export PYTHONPATH="$(cat build/gguf-pythonpath.txt)${PYTHONPATH:+:$PYTHONPATH}"
export FORCE_QWENVL_VIDEO_READER=decord
```

CMake downloads and verifies the upstream llama.cpp archive pinned in `runtime/CMakeLists.txt`. To use a local copy of that revision, pass `-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/llama.cpp` when configuring. For CUDA, use a CUDA-enabled PyTorch, configure with `-DGGML_CUDA=ON`, select the visual device with `--device cuda:0`, and set `--gpu-layers` for language-layer offload.

## Files

| File | Use |
| --- | --- |
| `language-Q4_K_M.gguf` | Smallest language GGUF in this package |
| `language-Q6_K.gguf` | Default language GGUF |
| `language-Q8_0.gguf` | Language GGUF with Q8_0 FFN weights |
| `vision.safetensors` | BF16 visual tower shared by the three variants and used by the Python frontend |
| `mmproj-F16.gguf` | F16 visual projector for the native C++ runner |
| `runtime/` | Python and native C++ inference source and build requirements |

The recipe quantizes the language FFN, keeps attention, GDN projections, and the token table in BF16, and omits the generative output head. Each language GGUF includes the BPE vocabulary and LAST pooling metadata.

## Inference

### Native llama.cpp

The native C++ runner uses the language GGUF and the F16 visual projector. It builds without
Python dependencies. For local video files, install [FFmpeg](https://ffmpeg.org/download.html)
and make `ffmpeg` and `ffprobe` available on `PATH`. The input JSON takes a single user's
ordered text, image, and video items.

```bash
cmake -S runtime -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8 --target wemm-native-embed
build/bin/wemm-native-embed --model . --format Q6_K --dim 256 <<'JSON'
{"content":[{"type":"image","image":"/path/to/image.jpg"},{"type":"text","text":"Describe this image."}]}
JSON
```

For video, use an item with `"type": "video"` and a `"video"` path. The runner also accepts a
JSON array of requests and returns results in input order. The output contains the embedding,
its dimension, and the token count. Use `-DGGML_CUDA=ON` at build time and `--gpu-layers` at
inference time for CUDA offload.

### Command line

Pass any combination of `--image`, `--video`, and `--text`. The command prints a JSON object containing the embedding, its dimension, and the number of input tokens.

```bash
python runtime/encode.py --model . \
  --runner build/bin/wemm-gguf-embed \
  --format Q6_K --image /path/to/image.jpg --text "Describe the image."
```

### Python

Use the chat message format to control the order of image, video, and text items.

```python
from pathlib import Path

from runtime.encode import Frontend, Worker, normalize, prepare, processor_for

bundle = Path(".")
language_gguf = bundle / "language-Q6_K.gguf"
messages = [{"role": "user", "content": [
    {"type": "image", "image": "/path/to/image.jpg"},
    {"type": "video", "video": "/path/to/video.mp4"},
    {"type": "text", "text": "Summarize the visual content."},
]}]
inputs = prepare(processor_for(bundle), messages)
rows, positions = Frontend(bundle, language_gguf, device="cpu").prepare(inputs)
with Worker("build/bin/wemm-gguf-embed", language_gguf,
            threads=8, context=8192, batch=512, gpu_layers=0) as worker:
    last_hidden = worker.run(rows, positions)
embedding = normalize(last_hidden)
```

## Matryoshka Embeddings

The runtime takes the hidden state of the final `<embedding>` token and applies BF16 L2 normalization. For Matryoshka Representation Learning (MRL), it takes a prefix of the normalized embedding and normalizes that prefix again. Supported dimensions are 64, 128, 256, 512, 1024, 2048.

Use `--dim 256` with the command-line example or pass the dimension in Python.

```python
embedding_256 = normalize(last_hidden, dimension=256)
```

## Evaluation

### GGUF alignment with HF BF16

The paired evaluation used 6 fixed text, image, and video inputs. Token IDs and multimodal RoPE positions matched the HF reference for 6/6 inputs. The HF reference ran on `cuda:0`. The GGUF run used `cuda:0` for the visual frontend and a llama.cpp GPU layer limit of 99. The table compares each output with the corresponding HF `embedding()` output.

| Variant | Language GGUF size | Mean full cosine | Minimum full cosine | Minimum cosine across MRL |
| --- | ---: | ---: | ---: | ---: |
| BF16 | Control | 0.999939 | 0.999906 | 0.999906 |
| Q4_K_M | 2.51 GB | 0.993846 | 0.987888 | 0.987888 |
| Q6_K | 2.71 GB | 0.999331 | 0.998611 | 0.998611 |
| Q8_0 | 2.93 GB | 0.999811 | 0.999651 | 0.999651 |

### Native C++ alignment

The 2B Q6_K native runner matched HF BF16 token IDs and multimodal RoPE positions on all six text, image, and video inputs on CPU. The minimum full-vector cosine against the same-source CPU HF BF16 reference was 0.987476.

### Upstream retrieval benchmarks

Tencent's MMEB-v2 and MMEB-v3 retrieval results cover the original BF16 models. The GGUF table above measures embedding alignment on the fixed inputs. [BF16 evaluation](https://huggingface.co/tencent/WeMM-Embedding-2B/blob/bbd6cd4bf52cfc6716f752a2df80b2706720bd95/README.md#evaluation)

## Citation

```bibtex
@article{wemm-embedding,
  title={WeMM-Embedding: WeChat Multi-Modal Embedding Technical Report},
  author={Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Fengyun Rao and Jing Lyu},
  year={2026},
  eprint={2608.24053},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2608.24053},
}
```

## License

WeMM-Embedding-2B, including the code, model parameters, and weights made publicly
available by Tencent, is licensed under the [Apache License 2.0](LICENSE).
Third-party components remain subject to their respective original licenses.
