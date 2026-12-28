---
license: apache-2.0
base_model:
  - Qwen/Qwen3.5-0.8B
  - occ-ai/Qwen3.5-0.8B-Unloop
  - apodex/Apodex-1.0-0.8B-SFT
  - qvac/BotPsy-0.8B
  - rahul7star/Qwen3.5-0.8B-Coder-Calude-Full
  - rilixai/Qwen3.5-0.8B-Beaker-math-all-fixes
  - qvac/VisionPsy2-850M
  - Hcompany/Holo-3.1-0.8B
  - ATH-MaaS/OvisOCR3
  - internlm/Sage-Decision-1.5-0.8B
  - OmniJev/OneJev1.6-0.8B
  - kurakurai/Luth-2-0.8B
  - qvac/TranslatePsy-AfriSLM-0.8B
  - OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct
  - typhoon-ai/typhoon-ocr2-0.8b
  - tencent/WeMM-Ecom-0.8B
  - THUSI-Lab/GameScaling-0.8B-S3
base_model_relation: merge
library_name: transformers
pipeline_tag: image-text-to-text
language:
  - en
  - zh
  - fr
  - th
  - multilingual
tags:
  - arxiv:2612.38977
  - merge
  - model-merging
  - uni-merge
  - unimerge
  - modulefit
  - multimodal
  - qwen3_5
  - 0.8b
  - domain-mix-16in1
  - llm
  - mllm
  - vlm
  - ocr
  - gui
  - coding
  - math
  - reasoning
  - medical
  - ecommerce
  - embodied
  - multilingual
---

# Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1

[🌐 Project Page](https://www.inclusion-ai.org/Uni-merge/) · [🧰 GitHub Toolkit](https://github.com/inclusionAI/Uni-merge) · [📄 Paper (arXiv:2612.38977)](https://arxiv.org/abs/2612.38977) · [PDF](https://arxiv.org/pdf/2612.38977) · [🤗 Collection](https://huggingface.co/collections/inclusionAI/uni-merge) · [Base: Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [9B](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-DomainMix-16in1) · [4B](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-4B-DomainMix-16in1) · [2B](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-2B-DomainMix-16in1) · **0.8B** · [General-10in1](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-General-10in1) · [✉️ Contact](mailto:yanhong.sjtu@gmail.com)

[![Official GGUF Included](https://img.shields.io/badge/GGUF%E2%9A%A1%EF%B8%8F_INCLUDED-Q8__0_%7C_Q4__K__M_%7C_mmproj--F16_in_gguf%2F-059669?style=for-the-badge)](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1/tree/main/gguf)

> **🟢 <span style="color:#059669;">Official GGUF⚡️ Included</span> ([`gguf/`](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1/tree/main/gguf)):** Both full-precision **BF16** weights (root) and official **`imatrix` <span style="color:#059669;">GGUF⚡️</span>** builds (**`Q8_0`**, **`Q4_K_M`**, plus lossless **`mmproj-F16.gguf`**) are available in this repo — open **[`gguf/`](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1/tree/main/gguf)** to download directly for `llama.cpp`, Ollama, or LM Studio.

**Standing on the shoulders of giants**, **Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1** fuses **16 Apache-2.0 open-source specialists (10 General + 6 Vertical across LLM & MLLM)** built on [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) into a single `1.75 GB` `bfloat16` checkpoint via **ModuleFit (hierarchical FP64 activation fitting)** — zero retraining, zero inference overhead. Headline gains over Base: **MMLU** `3.9 → 52.8` (**+49.0**), **GSM8K** `0.0 → 49.0` (**+49.0**), **MATH-500 (16K)** `0.0 → 30.6` (**+30.6**), **ARC-Challenge** `43.4 → 66.3` (**+22.9**), **MMBench-EN** `62.7 → 80.2` (**+17.5**), **MMMU** `22.3 → 37.8` (**+15.5**), **EmbSpatial** `57.9 → 65.5` (**+7.6**), **AfriMMLU** `24.4 → 29.6` (**+5.2**), **ThaiOCRBench** `24.0 → 28.9` (**+4.9**).

## Highlights (Gains vs Base)

### General Benchmarks (Common-8)

| Benchmark | Base | UniMerge | Δ vs Base |
| :--- | ---: | ---: | ---: |
| ARC-Challenge | 43.43 | **66.30** | **+22.87** |
| MMBench-EN | 62.70 | **80.20** | **+17.50** |
| MMMU | 22.33 | **37.78** | **+15.45** |
| BBH | 31.26 | **38.37** | **+7.11** |
| IFEval | 52.50 | **57.30** | **+4.80** |
| C-Eval | 42.35 | **46.73** | **+4.38** |
| MMStar | 50.20 | **51.93** | **+1.73** |
| **Common-8 Improved Avg (7 benchmarks)** | **43.54** | **54.09** | **+10.55** |

### Specialist Benchmarks

| Specialist Category | Benchmark | Base | UniMerge | Δ vs Base |
| :--- | :--- | ---: | ---: | ---: |
| **LLM General** | GSM8K | 0.00 | **48.98** | **+48.98** |
|  | MMLU | 3.86 | **52.84** | **+48.98** |
| **LLM Vertical** | AfriMMLU | 24.40 | **29.60** | **+5.20** |
|  | MedQA | 38.65 | **41.95** | **+3.30** |
|  | MedMCQA | 38.30 | **40.20** | **+1.90** |
| **MLLM General** | Jev-Decisions | 35.00 | **37.20** | **+2.20** |
|  | ScreenSpot-Pro | 17.58 | **18.72** | **+1.14** |
| **MLLM Vertical** | EmbSpatial | 57.90 | **65.50** | **+7.60** |
|  | ThaiOCRBench | 24.03 | **28.90** | **+4.87** |
|  | Chinese-EcomQA | 67.05 | **69.36** | **+2.31** |
| **16K Thinking** | MATH-500 | 0.00 | **30.60** | **+30.60** |
|  | LiveCodeBench | 0.00 | **6.29** | **+6.29** |
|  | GPQA-Diamond | 0.00 | **4.04** | **+4.04** |
| **Specialist Improved Avg** | **13 benchmarks** | **23.60** | **36.48** | **+12.88** |

> *Note*: Under the unified default thinking protocol (same as 2B/4B/9B), `Qwen3.5-0.8B` Base loops without closing `</think>` on thinking benchmarks; merging restores normal `</think>` termination.

## Merged Experts (5+5 General + 3+3 Vertical)

All 16 participating specialists are fine-tuned from [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and released under **Apache-2.0**.

| Expert (HF Repo) | Base | Category | Modality | Domain | Evaluation Benchmarks |
| :--- | :--- | :---: | :---: | :--- | :--- |
| [occ-ai/Qwen3.5-0.8B-Unloop](https://huggingface.co/occ-ai/Qwen3.5-0.8B-Unloop) | Qwen3.5-0.8B | General | LLM | Instruction & Reasoning | GSM8K, MMLU |
| [apodex/Apodex-1.0-0.8B-SFT](https://huggingface.co/apodex/Apodex-1.0-0.8B-SFT) | Qwen3.5-0.8B | General | LLM | Agent & General SFT | ARC-Challenge, BBH |
| [qvac/BotPsy-0.8B](https://huggingface.co/qvac/BotPsy-0.8B) | Qwen3.5-0.8B | General | LLM | Tool Use & Instruction | IFEval |
| [rahul7star/Qwen3.5-0.8B-Coder-Calude-Full](https://huggingface.co/rahul7star/Qwen3.5-0.8B-Coder-Calude-Full) | Qwen3.5-0.8B | General | LLM | Code & General QA | ARC-Challenge, C-Eval, BBH, HumanEval+ |
| [rilixai/Qwen3.5-0.8B-Beaker-math-all-fixes](https://huggingface.co/rilixai/Qwen3.5-0.8B-Beaker-math-all-fixes) | Qwen3.5-0.8B | General | LLM | Math & Reasoning | GSM8K, MATH-500 (16K) |
| [qvac/VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M) | Qwen3.5-0.8B | General | MLLM | General Vision & OCR | MMMU, MMStar, HR-Bench-4K, vstar, olmOCR-Bench |
| [Hcompany/Holo-3.1-0.8B](https://huggingface.co/Hcompany/Holo-3.1-0.8B) | Qwen3.5-0.8B | General | MLLM | GUI Grounding & Spatial | ScreenSpot-Pro, ZoomBench |
| [ATH-MaaS/OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) | Qwen3.5-0.8B | General | MLLM | Document OCR | olmOCR-Bench |
| [internlm/Sage-Decision-1.5-0.8B](https://huggingface.co/internlm/Sage-Decision-1.5-0.8B) | Qwen3.5-0.8B | General | MLLM | Structured Visual Decision | Jev-Decisions |
| [OmniJev/OneJev1.6-0.8B](https://huggingface.co/OmniJev/OneJev1.6-0.8B) | Qwen3.5-0.8B | General | MLLM | Visual Reasoning & Decision | Jev-Decisions |
| [kurakurai/Luth-2-0.8B](https://huggingface.co/kurakurai/Luth-2-0.8B) | Qwen3.5-0.8B | Vertical | LLM | French Math & Instruction | FLORES-200, IFEval |
| [qvac/TranslatePsy-AfriSLM-0.8B](https://huggingface.co/qvac/TranslatePsy-AfriSLM-0.8B) | Qwen3.5-0.8B | Vertical | LLM | African Languages | AfriMMLU, FLORES-200 |
| [OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct](https://huggingface.co/OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct) | Qwen3.5-0.8B | Vertical | LLM | Medical & Clinical | MedQA, MedMCQA |
| [typhoon-ai/typhoon-ocr2-0.8b](https://huggingface.co/typhoon-ai/typhoon-ocr2-0.8b) | Qwen3.5-0.8B | Vertical | MLLM | Thai & Document OCR | ThaiOCRBench, olmOCR-Bench |
| [tencent/WeMM-Ecom-0.8B](https://huggingface.co/tencent/WeMM-Ecom-0.8B) | Qwen3.5-0.8B | Vertical | MLLM | E-Commerce Multimodal | Chinese-EcomQA, EmbSpatial |
| [THUSI-Lab/GameScaling-0.8B-S3](https://huggingface.co/THUSI-Lab/GameScaling-0.8B-S3) | Qwen3.5-0.8B | Vertical | MLLM | Embodied & Interactive World | EmbSpatial |

## Retention & Absorption Summary (by Category)

| Benchmark Group | Category | Score |
| :--- | :--- | ---: |
| **General Benchmarks** | Common-8 Retention | **123.81%** (`46.36 → 55.19`, `+8.83`) |
| **Specialist Benchmarks** | LLM General Absorption | **100.25%** |
|  | LLM Vertical Absorption | **89.85%** |
|  | MLLM General Absorption | **86.39%** |
|  | MLLM Vertical Absorption | **89.40%** |
|  | Overall Specialist Absorption | **91.73%** |

## Quick Start

### Inference with `transformers`

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)

messages = [
    {"role": "user", "content": [{"type": "text", "text": "Solve x^2 - 5x + 6 = 0 and explain each step."}]}
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
output_ids = model.generate(**inputs, max_new_tokens=2048)  # Increase up to 16384 for long thinking-mode reasoning
print(processor.batch_decode(output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

### Serving with `vLLM`

```bash
vllm serve inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1 --dtype bfloat16 --max-model-len 20480
```

## Acknowledgements & License

This checkpoint is built on [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and merges sixteen Apache-2.0 open-source community checkpoints listed above. We thank the Qwen team and all upstream model authors for making their weights openly available. Released under the **Apache License 2.0**.

<!-- gguf-section:start -->
## 🟢 Official <span style="color:#059669;"><strong>GGUF⚡️</strong></span> Quantizations (`gguf/`)

This repository holds **both** formats in one place:
- **Repository root (`/`)**: Original full-precision **BF16** Hugging Face Safetensors weights (works directly with `transformers`, `vLLM`, and `SGLang` out of the box).
- **[`gguf/`](gguf/)**: Official **`imatrix` + sensitive-layer-protected GGUF** quantizations (`Q8_0` + `Q4_K_M`) paired with the unquantized **`mmproj-F16.gguf`** vision tower and `SHA256SUMS`.

| File | Quant / Role | Size | Notes |
| :--- | :---: | ---: | :--- |
| [`gguf/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-Q8_0.gguf`](gguf/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-Q8_0.gguf) | `Q8_0` | 795.5 MiB | Virtually lossless 8-bit (`ssm_beta_alpha` kept BF16) |
| [`gguf/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-Q4_K_M.gguf`](gguf/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-Q4_K_M.gguf) | `imatrix Q4_K_M` | 581.5 MiB | **Recommended lightweight** (`imatrix` + GDN `ssm_beta_alpha` BF16 + `token_embd`/`output` Q8_0) |
| [`gguf/mmproj-F16.gguf`](gguf/mmproj-F16.gguf) | `F16 (Vision)` | 195.5 MiB | Unquantized FP16 vision encoder & projector (preserves OCR / GUI accuracy) |
| [`gguf/SHA256SUMS`](gguf/SHA256SUMS) | `Checksums` | 0.0 MiB | SHA-256 verification sums for all GGUF weights |

**Strictly Held-Out Perplexity Verification (`llama-perplexity`, 0% overlap with `imatrix` calibration, plus `llama-mtmd-cli` multimodal smoke pass):**

| Quantization | Held-Out PPL (↓) | Δ PPL vs BF16 | Relative Ratio |
| :--- | ---: | ---: | ---: |
| `BF16` (reference) | 25.2684 ± 1.3642 | +0.0000 | +0.00% |
| `Q8_0` | 25.3032 ± 1.3672 | +0.0348 | +0.14% |
| `Q4_K_M` | 26.1550 ± 1.4263 | +0.8866 | +3.51% |

### Quick Start with `llama.cpp`

Download only the `gguf/` folder (without pulling the BF16 safetensors):

```bash
hf download inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1 --include "gguf/*" --local-dir ./Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1
```

Launch a multimodal OpenAI-compatible server:

```bash
llama-server \
  -m ./Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1/gguf/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-Q4_K_M.gguf \
  --mmproj ./Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1/gguf/mmproj-F16.gguf \
  -ngl 99 -fa on -c 16384 --port 8080
```
<!-- gguf-section:end -->

## Citation

If you use this model or the Uni-merge toolkit, please cite:

```bibtex
@article{hong2026calibflow,
  title   = {{CalibFlow}: Self-Calibrated Spectral Flow for Training-Free Model Merging},
  author  = {Yan Hong and Ziheng Peng and Yujie Zhou and Zhihao Chen and Jun Lan and Huijia Zhu and Weiqiang Wang and Jianfu Zhang},
  journal = {arXiv preprint arXiv:2612.38977},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.38977}
}

@misc{unimerge2026,
  title = {{Uni-merge}: Unified Training-Free Model Merging Toolkit for {LLMs} and {MLLMs}},
  year  = {2026},
  url   = {https://github.com/inclusionAI/Uni-merge}
}
```

## Contact

For questions, feedback, or research collaboration, please open an issue on [GitHub](https://github.com/inclusionAI/Uni-merge/issues) or contact **Yan Hong** at [yanhong.sjtu@gmail.com](mailto:yanhong.sjtu@gmail.com).
