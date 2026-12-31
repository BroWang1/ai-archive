---
pipeline_tag: image-to-video
license: other
license_name: minimax-h3-community
license_link: LICENSE
base_model: MiniMaxAI/MiniMax-H3
language:
- en
- zh
tags:
- image-to-video
- audio-conditioned
- talking-head
- lip-sync
---

<p align="center"><a href="https://joi.qq.com/"><img src="./joi-avatar.webp" width="100%" alt="Joi C1-Avatar — digital human and voice waveform"></a></p>
<h1 align="center">Joi C1-Avatar: Real-Time Streaming Avatars on a Single Consumer GPU</h1>
<p align="center">
  <a href="https://joi.qq.com/">Project page</a> ·
  <a href="https://joi.qq.com/#demos">Video gallery</a> ·
  <a href="https://github.com/Tencent/Joi-C1-Avatar">Inference code</a> ·
  <a href="https://arxiv.org/abs/2612.35768">arXiv:2612.35768</a> ·
  <a href="./manifest.json">SHA-256 manifest</a> ·
  <a href="./LICENSE">License</a>
</p>

This repository hosts the **Joi C1-Avatar Turbo** inference weights for consumer GPUs (**RTX 4090 24 GB** and **RTX 50-series ≥ 16 GB VRAM**). The release provides the Turbo 44-layer H3 LipSync backbone (`weights/turbo/avatar.pt`, W4A8; automatically converted on-the-fly to NVFP4 on RTX 50-series ≤ 16 GB GPUs and on RTX 5090 / 5090 D `recavsr720`), Joi's H3-fine-tuned TAEH3 lightweight video decoder (`weights/taeh3.safetensors`), and optional RTX 5090 / 5090 D 720p ReCaVSR-5B fine-tuned super-resolution weights (`weights/recavsr_720p/`, Apache License 2.0). Powered by MiniMax H3, it supports real-time lip-synced streaming and long-horizon live sessions from a single portrait, speech, and optional motion prompts.

- **⚡ Single-GPU Real-Time Streaming** — Runs real-time streaming on a single consumer GPU with low-latency startup and live speech/prompt updates.
- **♾️ Long-Horizon Stability Without Drift** — Causal KV-cache anchoring with periodic clean-KV refresh keeps identity, gaze, lighting, and clothing coherent across minutes-long continuous streams.
- **🎬 Expressive Lip-Sync & Multi-Style Fidelity** — Tight lip sync for speech and singing, natural gestures and micro-expressions across photorealistic portraits, 3D/anime avatars, and stylized pets.

## Real-time inference performance

| Model | GPU configuration | Resolution | Generation speed | Availability |
| --- | --- | --- | --- | --- |
| **Joi C1-Avatar Turbo** | 1 × RTX 4090 / 50-series (≥ 16 GB) | **360p → 540p** | Real-time (**29 fps**) | Open-source (this repo) |
| **Joi C1-Avatar** (Standard) | 1 × H800 / H100 / H200 | **360p → 720p** (requires Joi-Refiner) | Real-time (**25 fps**) | Coming soon |
| **Joi C1-Avatar Pro** | Cloud service | High-definition | Real-time | Coming soon |

<p align="center"><strong>▶ Project clips</strong>　<a href="https://joi.qq.com/assets/demos/joi_se151_stage_w4a8_1080p.mp4">Stage performance</a> · <a href="https://joi.qq.com/assets/demos/joi_avatar1_q_w4a8_v2.mp4">3D character</a> · <a href="https://joi.qq.com/assets/demos/joi_se149_museum_w4a8_1080p.mp4">Museum guide</a> · <a href="https://joi.qq.com/assets/demos/joi_se150_anime_w4a8_1080p.mp4">Anime workshop</a></p>

## Repositories and weights

**This repository provides Joi C1-Avatar Turbo for RTX 4090 (24 GB) and RTX 50-series GPUs (≥ 16 GB VRAM).**

This repository hosts `weights/turbo/avatar.pt`, Joi's H3-fine-tuned `weights/taeh3.safetensors`, and optional Apache-2.0 720p super-resolution weights under `weights/recavsr_720p/`.

| Source | What you need |
| --- | --- |
| [Tencent/Joi-C1-Avatar](https://github.com/Tencent/Joi-C1-Avatar) | Inference CLI, local studio, streaming API and setup skill |
| [tencent/Joi-C1-Avatar](https://huggingface.co/tencent/Joi-C1-Avatar) | Turbo 44-layer H3 backbone (`weights/turbo/avatar.pt`), Joi H3-fine-tuned TAEH3 decoder (`weights/taeh3.safetensors`, derived from [madebyollin/taehv](https://github.com/madebyollin/taehv)), and optional RTX 5090 / 5090 D 720p ReCaVSR-5B super-resolution weights (`weights/recavsr_720p/`, Apache-2.0, derived from [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) & [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)) |
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | Video and audio VAEs, processor files and text shard 14 for the vision tower |
| [Unsloth Qwen3-VL-32B](https://huggingface.co/unsloth/Qwen3-VL-32B-Instruct-GGUF/blob/b9262a359f54dead8e2609f6146e2fc3398fd0d9/Qwen3-VL-32B-Instruct-Q4_K_M.gguf) | Q4_K_M GGUF, converted to a local layer cache on first use |
| [Qualcomm AIMET Model Zoo](https://github.com/quic/aimet-model-zoo) | `QuickSRNet_Small 1.5x` (BSD 3-Clause, downloaded directly from upstream and converted locally; not redistributed here) |

## Generate a clip

Start in the [code checkout](https://github.com/Tencent/Joi-C1-Avatar) with CPython 3.11 on Windows x64 or Linux x86_64 and an NVIDIA driver compatible with CUDA 12.8.

```bash
python skills/setup-joi-avatar-turbo/scripts/bootstrap.py install --scope upload
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Run `hf auth login` beforehand only if authentication is required. The installer downloads missing files from the sources above and verifies their SHA-256 digests.

```bash
python run.py assets prepare --scope upload
python run.py infer --image portrait.png --audio speech.wav --out outputs/turbo
python run.py serve --open

# For RTX 5090 / 5090 D (32 GB) real-time 720p (--profile recavsr720; 5090 D auto-selects 5090d schedule + nvenc):
python run.py assets prepare --scope upload --profile recavsr720
python run.py infer --profile recavsr720 --image portrait.png --audio speech.wav --out outputs/turbo
python run.py serve --profile recavsr720 --open
```

Select **Upload Media** in the [studio](http://127.0.0.1:8834/), choose a portrait and a voice recording, then click **Generate Video**. For a live session, open [the local player](http://127.0.0.1:8834/live).

For manual installation, keep these paths relative to `JOI_MODEL_ROOT` (default `../joi-avatar-models` from the checkout). The [manifest](./manifest.json) lists the exact sizes and checksums.

- `weights/recavsr_720p/flashdecoder.safetensors`
- `weights/recavsr_720p/flashdecoder_config.json`
- `weights/recavsr_720p/model_config.json`
- `weights/recavsr_720p/prompt.safetensors`
- `weights/recavsr_720p/transformer.safetensors`
- `weights/recavsr_720p/vae_config.json`
- `weights/taeh3.safetensors`
- `weights/turbo/avatar.pt`

## TODO

- [ ] **Joi C1-Avatar (Standard)** — Release the Standard edition code and weights (`1 × H800 / H100 / H200`, `360p → 720p`, 25 fps, with **Joi-Refiner**).
- [ ] **Joi-Refiner** — Release the Joi-Refiner real-time video super-resolution & refinement code and weights.
- [ ] **Lower-VRAM GPU support** — Support consumer GPUs with lower VRAM (< 16 GB).

<!-- Community QR temporarily hidden
## Community

Scan the QR code below to join the **Joi-C1-Avatar** WeChat community group for discussions, deployment help, and updates.

<p align="center">
  <img src="./wechat_group_qr.jpg" width="260" alt="Joi-C1-Avatar WeChat Group QR Code">
</p>
-->

## Citation

If you find **Joi C1-Avatar** helpful in your research or projects, please consider citing our paper ([arXiv:2612.35768](https://arxiv.org/abs/2612.35768)):

```bibtex
@misc{li2026joic1realtimecausal,
  title         = {Joi C1: Real-Time Causal Streaming Avatar Generation and Full-Duplex Interactive Intelligence},
  author        = {Zhengjia Li and Mingjun Zhao and Xiaopeng Sun and Siqi Chen and Jie Yang and Haolan Chen and Yanyifan Wang and Zhehao Fan and Jia He and Xiangheng He and Junjie Zhang and Wenbin Liu and Jinbo Huang and Wenqi Wang and Peng Cao and Jian Tang and Jiang Bian and Zang Li and Yu Xu},
  year          = {2026},
  eprint        = {2612.35768},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.35768}
}
```

## License and responsible use

- **MiniMax H3-derived Turbo backbone (`weights/turbo/avatar.pt`)**: Licensed under the **MiniMax H3 Community License Agreement** (see [`LICENSE`](./LICENSE), [`LICENSE-Model.txt`](./LICENSE-Model.txt), and [`NOTICE`](./NOTICE); Tencent Modifications: Copyright © 2026 Tencent). The H3 agreement excludes the EU, UK, Republic of Korea and US from its applicable territory. Review its commercial, attribution and redistribution requirements before use.
- **Joi H3-fine-tuned TAEH3 decoder (`weights/taeh3.safetensors`)**: Fine-tuned by Joi on H3 latents from [madebyollin/taehv](https://github.com/madebyollin/taehv) (Copyright (c) 2025 Ollin Boer Bohan, MIT License).
- **Joi fine-tuned ReCaVSR-5B 720p super-resolution weights (`weights/recavsr_720p/`)**: Derived from Apache-2.0 [kopper/ReCaVSR](https://huggingface.co/kopper/ReCaVSR) and [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (Copyright 2025 The Wan Team and The HuggingFace Team), distributed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (see `weights/recavsr_720p/LICENSE`).
- **Accompanying code**: The Joi team distributes its independently developed CLI, studio frontend, deployment tools and 720p SR runtime integration under the Apache License 2.0 (see [`LICENSE_Code.txt`](./LICENSE_Code.txt)) in the [code repository](https://github.com/Tencent/Joi-C1-Avatar). The Apache code license does not cover H3-derived weights.

Use portraits and speech with permission and clearly label generated media.
