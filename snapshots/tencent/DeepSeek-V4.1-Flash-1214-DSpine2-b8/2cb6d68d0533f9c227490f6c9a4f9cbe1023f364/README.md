---
license: apache-2.0
pipeline_tag: text-generation
inference: false
tags:
  - dspine
  - dspine2
  - speculative-decoding
  - draft-model
  - sglang
  - deepseek-v4
---

<p align="center">
  <img src="assets/logo.svg" alt="DSpine" width="142" height="45">
</p>

<h2 align="center">DSpine2 for DeepSeek-V4.1-Flash-1214</h2>

<p align="center">
  <a href="https://raw.githubusercontent.com/Tencent/DSpine/main/asset/dspine2.pdf"><img src="https://img.shields.io/badge/%F0%9F%93%84%20Technical%20Report-DSpine2-b31b1b.svg" alt="DSpine2 Technical Report"></a>
  <a href="https://dspine-project.github.io"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="https://github.com/Tencent/DSpine"><img src="https://img.shields.io/badge/GitHub-DSpine-black" alt="GitHub"></a>
  <a href="https://huggingface.co/collections/tencent/dspine"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-yellow" alt="Hugging Face Collection"></a>
  <img src="https://img.shields.io/badge/License-Apache%202.0-green" alt="License: Apache 2.0">
</p>

<p align="center">
  <img src="assets/architecture.png" alt="DSpine2 Architecture" width="95%">
</p>

## Highlights

This repository contains the **DSpine2** parallel speculative draft model (`B = 8` draft tokens) for **DeepSeek-V4.1-Flash-1214**.

- **In-Place Sparse MLA Memory.** Reads the target model's sparse MLA attention cache directly in place together with a compact local sliding window, retaining long-range context retrieval across 128K tokens without a growing draft KV cache.
- **Token Spine.** Passes sparse token expectations in the target's native embedding space before the upper MoE feed-forward stages, allowing downstream draft positions to condition on earlier lexical choices within a single parallel pass.
- **Fused Readout.** Reuses the target's frozen token embeddings and LM head for parallel candidate shortlisting and lightweight one-hop predecessor refinement inside one static CUDA Graph.
- **Performance.** Outperforms official `DSpark` across every text and multimodal domain on `SpecDiag` at matched `B = 5`, and scales cleanly to `B = 8` to reach **4.42** Workflow-Weighted mean accepted length (**+24%–29%** on text over native `DSpark`) while sustaining **82.3%** conditional acceptance at slot 8.

## Quick Start

Install the [DSpine](https://github.com/Tencent/DSpine) plugin on SGLang `1.0.0`:

```bash
git clone https://github.com/Tencent/DSpine.git
cd DSpine
python -m pip install -e .
```

Start the SGLang server:

```bash
sglang serve \
  --model-path /path/to/DeepSeek-V4.1-Flash-1214 \
  --speculative-algorithm DSPINE \
  --speculative-draft-model-path tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8 \
  --speculative-num-draft-tokens 9 \
  --tp-size 8 \
  --ep-size 8 \
  --mem-fraction-static 0.85 \
  --context-length 131072 \
  --max-running-requests 32 \
  --cuda-graph-max-bs-decode 32 \
  --trust-remote-code
```

## Results

### Cross-Domain & Multimodal Acceptance (`SpecDiag`)

<p align="center">
  <img src="assets/specdiag_dsv41.png" alt="SpecDiag Evaluation on DeepSeek-V4.1-Flash-1214" width="95%">
</p>

Mean accepted length across text and multimodal tasks (`T = 0.6, top_p = 0.95, top_k = 20`, where `B` denotes proposed draft tokens per step excluding the anchor):

| Drafter | `B` | Code & SWE | Agent & Struct. | Math & STEM | RAG & Chat | Multimodal VL | Balanced | Weighted |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official DSpark | 5 | 3.64 | 3.51 | 3.05 | 3.22 | 3.49 | 3.33 | 3.44 |
| DSpine2 | 5 | 3.85 | 3.89 | 3.41 | 3.69 | 3.71 | 3.69 | 3.88 |
| **DSpine2** | **8** | **4.37** | **4.42** | **3.72** | **4.13** | **4.15** | **4.13** | **4.42** |

### Slot-Level Acceptance & Multi-Slot Survival

<p align="center">
  <img src="assets/slot_acceptance.png" alt="Slot-Level Conditional Acceptance and Cumulative Survival on DeepSeek-V4.1-Flash" width="95%">
</p>

## Checkpoint

| Property | Value |
| --- | --- |
| Target Model | `DeepSeek-V4.1-Flash-1214` |
| Architecture | `DeepseekV4DSpine2DraftModel` (3 MoE layers) |
| Draft Block Size | `B = 8` draft tokens (`--speculative-num-draft-tokens 9` in SGLang) |
| Shared Weights | Target token embeddings and LM head |
