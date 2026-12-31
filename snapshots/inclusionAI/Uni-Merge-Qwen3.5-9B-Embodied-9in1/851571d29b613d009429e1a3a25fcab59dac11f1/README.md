---
license: apache-2.0
base_model:
- Qwen/Qwen3.5-9B
- Alibaba-DAMO-Academy/RynnBrain1.1-9B
- x-square-robot/Wall-Brain-9B-0930
- YuhongLiu/SpatialASM-Qwen3.5-9B
- NU-World-Model-Embodied-AI/phyjudge-9B
- OraRL/Video-ORA-9B
- inclusionAI/ZoomGain-9B
- hhj-ai/Evidence-RL-9B
- tencent/WeMM-Ecom-9B
- inclusionAI/VISTA-9B
base_model_relation: merge
library_name: transformers
pipeline_tag: image-text-to-text
language:
- en
- zh
- multilingual
tags:
- gguf
- arxiv:2612.38977
- merge
- model-merging
- uni-merge
- unimerge
- calibflow
- multimodal
- qwen3_5
- 9b
- embodied-9in1
- embodied-ai
- embodied-perception
- spatial-reasoning
- 3d-spatial
- affordance
- gui-agent
- mllm
- vlm
- llm
---

# Uni-Merge-Qwen3.5-9B-Embodied-9in1

[🌐 Project Page](https://www.inclusion-ai.org/Uni-merge/) · [🧰 GitHub Toolkit](https://github.com/inclusionAI/Uni-merge) · [📄 Paper (arXiv:2612.38977)](https://arxiv.org/abs/2612.38977) · [PDF](https://arxiv.org/pdf/2612.38977) · [🤗 Collection](https://huggingface.co/collections/inclusionAI/uni-merge) · [Base: Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [🟢 <span style="color:#059669;"><strong>GGUF⚡️</strong></span> (`gguf/`)](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1/tree/main/gguf) · [✉️ Contact](mailto:yelan.lj@antgroup.com,yanhong.sjtu@gmail.com)

[![Official GGUF Included](https://img.shields.io/badge/GGUF%E2%9A%A1%EF%B8%8F_INCLUDED-Q8__0_%7C_Q4__K__M_%7C_mmproj--F16_in_gguf%2F-059669?style=for-the-badge)](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1/tree/main/gguf)

> **🟢 <span style="color:#059669;">Official GGUF⚡️ Included</span> ([`gguf/`](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1/tree/main/gguf)):** Both full-precision **BF16** weights (root) and official **`imatrix` <span style="color:#059669;">GGUF⚡️</span>** builds (**`Q8_0`**, **`Q4_K_M`**, plus lossless **`mmproj-F16.gguf`**) are available in this repo — open **[`gguf/`](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1/tree/main/gguf)** to download directly for `llama.cpp`, Ollama, or LM Studio.

**Standing on the shoulders of open-source giants**, **Uni-Merge-Qwen3.5-9B-Embodied-9in1** fuses **9 screened open-source multimodal perception specialists (4 Core Embodied + 5 External Perception; 8 Full BF16 + 1 PEFT LoRA)** built on [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) into a single `bfloat16` model via **CalibFlow (`λ_gen=1.0`, `with-vision`, `exclude_text_only`)** — zero retraining, zero inference overhead. Across all 18 unified benchmarks, it lifts overall accuracy from `65.90% → 71.92%` (**+6.03 pp**) with **102.87%** general benchmark retention. Headline gains over Base: **RefSpatial-Bench** `47.3 → 66.4` (**+19.1**), **MMSI-Bench** `25.9 → 43.1` (**+17.2**), **RoboSpatial-Home** `53.8 → 66.1` (**+12.2**), **EmbSpatial** `70.5 → 81.3` (**+10.8**), **ScreenSpot-Pro** `41.4 → 49.7` (**+8.3**), **BLINK** `62.9 → 69.2` (**+6.3**).

![Embodied Perception Overview](assets/overview.png)

## Highlights (Gains vs Base)

### Embodied & Spatial Perception Benchmarks (with Anti-Shortcut `MM-Gain` = Full − Blind)

| Benchmark | Base | UniMerge | Δ vs Base | Visual Gain `MM-Gain` (Base → Merged) |
| :--- | ---: | ---: | ---: | :---: |
| CV-Bench (D1/D4 2D+3D) | 87.26 | **89.65** | **+2.39** | `+32.75 → +38.40` (**+5.65**) |
| BLINK (14-Task Visual) | 62.91 | **69.23** | **+6.32** | `+25.25 → +30.51` (**+5.26**) |
| RoboSpatial-Home (D3 Affordance) | 53.84 | **66.06** | **+12.22** | — |
| RefSpatial-Bench (D3 Referring) | 47.29 | **66.43** | **+19.14** | — |
| MMSI-Bench (D2 Multi-View) | 25.90 | **43.10** | **+17.20** | `-4.90 → +11.10` (**+16.00**) |
| EmbSpatial (D1 Egocentric 3D) | 70.50 | **81.30** | **+10.80** | — |
| **Embodied 6-Bench Avg** | **57.95** | **69.30** | **+11.35** | — |

*Note: `MM-Gain = Full − Blind` measures true visual gain by subtracting image-ablated (text-only) accuracy from full-image accuracy on full-coverage benchmarks, verifying that improvements stem from visual-spatial perception rather than language shortcuts.*

### Fine-Grained Visual, Grounding & Hallucination Benchmarks

| Category | Benchmark | Base | UniMerge | Δ vs Base |
| :--- | :--- | ---: | ---: | ---: |
| **2D Precision Grounding** | ScreenSpot-Pro | 41.43 | **49.72** | **+8.29** |
| **High-Res Fine Detail** | HR-Bench-4K | 72.12 | **78.62** | **+6.50** |
| **Active Zoom Perception** | ZoomBench | 48.46 | **52.84** | **+4.38** |
| **Visual Search** | vstar | 81.15 | **85.34** | **+4.19** |
| **Visual Hallucination** | HallusionBench | 74.24 | **76.34** | **+2.10** |
| **Fine-Grained 5-Bench Avg** | **5 benchmarks** | **63.48** | **68.57** | **+5.09** |

### General Anti-Forgetting Benchmarks

| Benchmark | Base | UniMerge | Δ vs Base |
| :--- | ---: | ---: | ---: |
| MMStar | 66.80 | **69.27** | +2.47 |
| MMBench-EN | 89.90 | **91.50** | +1.60 |
| MMMU | 58.11 | **61.11** | +3.00 |
| IFEval | 82.44 | **85.03** | +2.59 |
| C-Eval | 77.19 | **79.49** | +2.30 |
| ARC-Challenge | 94.20 | **94.80** | +0.60 |
| BBH | 52.44 | **54.81** | +2.37 |
| **General 7-Bench Avg (Retention)** | **74.44** | **76.57** | **+2.13 (102.87%)** |

## Merged Experts (4 Core Embodied + 5 External Perception = 9 Specialists)

All 9 participating specialists share the exact same base architecture ([Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)) and were selected via systematic D1–D6 single-expert screening prior to CalibFlow merging.

| Expert (HF Repo) | Group | Form | Embodied Perception Dimensions & Domain | Primary Gains |
| :--- | :---: | :---: | :--- | :--- |
| [Alibaba-DAMO-Academy/RynnBrain1.1-9B](https://huggingface.co/Alibaba-DAMO-Academy/RynnBrain1.1-9B) | Core Embodied | Full BF16 | 3D Spatial, Affordance & Embodied VQA (D1, D3) | RoboSpatial, RefSpatial, MMSI, EmbSpatial, vstar |
| [x-square-robot/Wall-Brain-9B-0930](https://huggingface.co/x-square-robot/Wall-Brain-9B-0930) | Core Embodied | Full BF16 | Multi-View Embodied Reasoning & Referring (D1–D4, D6) | CV-Bench, BLINK, RoboSpatial, RefSpatial, MMSI |
| [YuhongLiu/SpatialASM-Qwen3.5-9B](https://huggingface.co/YuhongLiu/SpatialASM-Qwen3.5-9B) | Core Embodied | Full BF16 | Egocentric & Perspective Spatial Alignment (D2) | BLINK, RefSpatial, EmbSpatial, ZoomBench |
| [NU-World-Model-Embodied-AI/phyjudge-9B](https://huggingface.co/NU-World-Model-Embodied-AI/phyjudge-9B) | Core Embodied | PEFT LoRA | Physical Laws & Embodied Plausibility (D4, D6) | BLINK, EmbSpatial, ZoomBench, HallusionBench |
| [OraRL/Video-ORA-9B](https://huggingface.co/OraRL/Video-ORA-9B) | External Perception | Full BF16 | Video Spatio-Temporal Tracking & Zoom (D1, D3, D5) | EmbSpatial, ZoomBench, MMSI, RoboSpatial |
| [inclusionAI/ZoomGain-9B](https://huggingface.co/inclusionAI/ZoomGain-9B) | External Perception | Full BF16 | Fine-Grained High-Res Visual Zoom (D3, D4) | HR-Bench-4K, ZoomBench, RoboSpatial |
| [hhj-ai/Evidence-RL-9B](https://huggingface.co/hhj-ai/Evidence-RL-9B) | External Perception | Full BF16 | Counterfactual Evidence & Grounded Verification (D4, D6) | BLINK, HR-Bench-4K, MMStar, vstar |
| [tencent/WeMM-Ecom-9B](https://huggingface.co/tencent/WeMM-Ecom-9B) | External Perception | Full BF16 | Real-World Object & Attribute Recognition (D3, D4) | BLINK, HR-Bench-4K, vstar, MMSI |
| [inclusionAI/VISTA-9B](https://huggingface.co/inclusionAI/VISTA-9B) | External Perception | Full BF16 | 2D Precision Grounding & Pointing (D3) | ScreenSpot-Pro, BLINK, HR-Bench-4K |

## Quick Start

### Inference with `transformers`

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)

image = Image.open("scene.jpg").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Which object is closer to the robot gripper, and where is a collision-free placement spot?"},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
output_ids = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

### Serving with `vLLM`

```bash
vllm serve inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1 --dtype bfloat16 --max-model-len 16384 --limit-mm-per-prompt '{"image": 16}'
```

<!-- gguf-section:start -->
## 🟢 Official <span style="color:#059669;"><strong>GGUF⚡️</strong></span> Quantizations (`gguf/`)

This repository holds **both** formats in one place:
- **Repository root (`/`)**: Original full-precision **BF16** Hugging Face Safetensors weights (works directly with `transformers`, `vLLM`, and `SGLang` out of the box).
- **[`gguf/`](gguf/)**: Official **`imatrix` + sensitive-layer-protected GGUF** quantizations (`Q8_0` + `Q4_K_M`) paired with the unquantized **`mmproj-F16.gguf`** vision tower and `SHA256SUMS`.

| File | Quant / Role | Size | Notes |
| :--- | :---: | ---: | :--- |
| [`gguf/Uni-Merge-Qwen3.5-9B-Embodied-9in1-Q8_0.gguf`](gguf/Uni-Merge-Qwen3.5-9B-Embodied-9in1-Q8_0.gguf) | `Q8_0` | 9.12 GiB | Virtually lossless 8-bit (`ssm_beta_alpha` kept BF16) |
| [`gguf/Uni-Merge-Qwen3.5-9B-Embodied-9in1-Q4_K_M.gguf`](gguf/Uni-Merge-Qwen3.5-9B-Embodied-9in1-Q4_K_M.gguf) | `imatrix Q4_K_M` | 6.14 GiB | **Recommended lightweight** (`imatrix` + GDN `ssm_beta_alpha` BF16 + `token_embd`/`output` Q8_0) |
| [`gguf/mmproj-F16.gguf`](gguf/mmproj-F16.gguf) | `F16 (Vision)` | 875.6 MiB | Unquantized FP16 vision encoder & projector (preserves spatial / grounding accuracy) |
| [`gguf/SHA256SUMS`](gguf/SHA256SUMS) | `Checksums` | 0.0 MiB | SHA-256 verification sums for all GGUF weights |

**Strictly Held-Out Perplexity Verification (`llama-perplexity`, 0% overlap with `imatrix` calibration, plus `llama-mtmd-cli` multimodal smoke pass):**

| Quantization | Held-Out PPL (↓) | Δ PPL vs BF16 | Relative Ratio |
| :--- | ---: | ---: | ---: |
| `BF16` (reference) | 11.3641 ± 0.5046 | +0.0000 | +0.00% |
| `Q8_0` | 11.3740 ± 0.5049 | +0.0099 | +0.09% |
| `Q4_K_M` | 11.4835 ± 0.5100 | +0.1194 | +1.05% |

### Quick Start with `llama.cpp`

Download only the `gguf/` folder (without pulling the BF16 safetensors):

```bash
hf download inclusionAI/Uni-Merge-Qwen3.5-9B-Embodied-9in1 --include "gguf/*" --local-dir ./Uni-Merge-Qwen3.5-9B-Embodied-9in1
```

Launch a multimodal OpenAI-compatible server:

```bash
llama-server \
  -m ./Uni-Merge-Qwen3.5-9B-Embodied-9in1/gguf/Uni-Merge-Qwen3.5-9B-Embodied-9in1-Q4_K_M.gguf \
  --mmproj ./Uni-Merge-Qwen3.5-9B-Embodied-9in1/gguf/mmproj-F16.gguf \
  -ngl 99 -fa on -c 16384 --port 8080
```
<!-- gguf-section:end -->

## Acknowledgements & License

This checkpoint is built on [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and merges 9 open-source community checkpoints listed above. We thank the Qwen team and all upstream model authors for making their weights openly available.

Released under the **Apache-2.0** license, subject to the respective upstream licenses of the merged community checkpoints. Note that `inclusionAI/ZoomGain-9B` does not declare an explicit checkpoint license tag upstream.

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

For questions, feedback, or research collaboration, please open an issue on [GitHub](https://github.com/inclusionAI/Uni-merge/issues) or contact **Jun Lan** ([yelan.lj@antgroup.com](mailto:yelan.lj@antgroup.com)) and **Yan Hong** ([yanhong.sjtu@gmail.com](mailto:yanhong.sjtu@gmail.com)).
