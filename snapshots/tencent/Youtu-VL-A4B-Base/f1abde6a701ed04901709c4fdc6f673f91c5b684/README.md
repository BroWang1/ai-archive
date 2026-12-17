---
library_name: transformers
license: other
license_name: youtu-vl
license_link: https://huggingface.co/tencent/Youtu-VL-A4B-Base/blob/main/LICENSE.txt
pipeline_tag: image-text-to-text
---

# Youtu-VL-A4B-Base

This repository releases **Youtu-VL2.0-32B-A4B-Base**, a new member of the Youtu-VL 2.0 family of native multimodal MoE models. It has 32B total parameters and about 4B activated parameters per token, and is pre-trained on 15.2T tokens with a context curriculum extending to 256K.

- This is a **base** model. It is evaluated and intended for raw text / few-shot continuation. `chat_template.jinja` is shipped for particular use.
- Custom modeling code is shipped in this repository and must be loaded with `trust_remote_code=True`.
- All architecture descriptions and the report-based evaluation numbers in [Evaluation Results](#evaluation-results) come from the [Youtu-VL 2.0 technical report](#citation). the BPBench figures are separately sourced.

## Model Summary

| Item | Value |
| --- | --- |
| Report name | `Youtu-VL2.0-32B-A4B-Base` |
| Architecture | `YoutuVLMoEForConditionalGeneration` |
| Total / activated parameters | 32B / ~4B per token |
| Decoder layers | 48 |
| Hidden size | 2,048 |
| Attention | 3 KDA : 1 gated DSA, four-stream Gated Residual |
| MoE | The first layer uses a dense FFN. Later layers route each token to 8 of 128 experts and select shared experts by modality. |
| Vision encoder | Pre-trained Qwen3-VL ViT + 2x2 patch merger |
| Parametric memory | Text-selective Engram, ~8B lookup values |
| Pre-training | 15.2T tokens, multi-stage curriculum |
| Context length | 262,144 (256K) |
| Vocabulary | 129,280 |
| dtype | bfloat16 |

- **MMoE** keeps the routed expert pool shared across modalities but partitions the always-active shared experts by modality.
- **Modality-aware Quantile Balancing** maintains separate text and vision bias states and histograms for load balancing, without auxiliary losses.
- **Text-selective Engram** adds hashed N-gram memory at text positions only, with roughly 8B lookup values, and zeros its lookup residual at visual positions.

## Evaluation Results

Tables 1 to 3 of the [technical report](#citation) compare pretrained base checkpoints under the same evaluation protocol.

### Text

| Benchmark | Shots | Qwen3.5 35B-A3B | MiMo-V2.5 310B-A15B | DeepSeek-V4-Pro 1.6T-A49B | **Youtu-VL 2.0 32B-A4B** |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMLU-Pro | 5 | 65.01 | 66.26 | 67.11 | **72.06** |
| MMLU-Redux | 5 | 87.90 | 91.31 | 93.21 | **89.36** |
| MMMLU | 5 | 74.54 | 79.09 | 86.48 | **77.16** |
| MMLU | 5 | 82.83 | 86.22 | 90.06 | **84.93** |
| SimpleQA-Verified | 3 | 14.80 | 12.10 | 34.10 | **10.80** |
| SimpleQA (in-house) | 3 | 21.00 | 33.75 | 45.25 | **25.25** |
| INCLUDE | 5 | 76.29 | 77.70 | 85.52 | **74.99** |
| AGIEval | 0 | 65.06 | 70.45 | 72.46 | **60.30** |
| SuperGPQA | 5 | 42.66 | 42.67 | 54.20 | **34.58** |
| GPQA | 5 | 47.10 | 47.99 | 55.36 | **47.32** |
| GSM8K | 8 | 86.13 | 91.74 | 91.96 | **86.50** |
| MGSM | 8 | 81.60 | 73.70 | 79.90 | **82.30** |
| MATH | 4 | 52.18 | 53.98 | 63.22 | **56.32** |
| BBH | 3 | 86.85 | 88.82 | 88.36 | **84.99** |
| MBPP+ | 3 | 80.95 | 83.07 | 84.13 | **88.10** |
| HumanEval+ | 0 | 54.88 | 26.83 | 61.00 | **71.34** |
| LiveCodeBench v6 | 3 | 11.43 | 10.29 | 12.00 | **14.86** |
| CRUXEval | 1 | 71.94 | 72.63 | 69.88 | **77.13** |
| MultiPL-E | 0 | 66.64 | 56.41 | 63.41 | **70.00** |
| RepoBench | 3 | 28.42 | 35.57 | 32.72 | **30.98** |
| **Average (20 benchmarks)** | | 59.91 | 60.03 | 66.52 | **61.96** |

### Multimodal

| Benchmark | Qwen3.5 35B-A3B | InternVL3.5 241B-A28B | MiMo-V2.5 310B-A15B | **Youtu-VL 2.0 32B-A4B** |
| --- | ---: | ---: | ---: | ---: |
| AI2D (test) | 88.08 | 86.69 | 85.23 | **88.89** |
| LogicVista | 46.53 | 45.86 | 47.20 | **44.97** |
| WeMath | 41.33 | 39.81 | 45.14 | **50.00** |
| MMMU (val) | 64.06 | 59.56 | 65.56 | **60.06** |
| MMMU-Pro (10-option) | 50.06 | 48.44 | 50.12 | **43.64** |
| MathVista (testmini) | 69.50 | 71.60 | 70.00 | **68.20** |
| MMBench-EN (v1.1 dev) | 87.85 | 87.00 | 85.14 | **87.38** |
| MMBench-CN (v1.1 dev) | 87.31 | 84.75 | 86.15 | **84.44** |
| SimpleVQA | 51.01 | 45.73 | 49.38 | **48.05** |
| ChineseSimpleVQA | 48.55 | 39.55 | 47.27 | **47.45** |
| WorldVQA | 14.23 | 10.20 | 13.53 | **14.17** |
| BabyVision | 16.49 | 14.18 | 18.56 | **16.49** |
| PerceptionBench | 31.63 | 27.13 | 32.57 | **31.00** |
| RealWorldQA | 77.12 | 74.77 | 78.56 | **79.61** |
| MMStar | 70.07 | 67.67 | 68.07 | **69.40** |
| ChartQA (test) | 86.96 | 73.88 | 87.80 | **87.44** |
| CharXiv-RQ | 58.10 | 43.90 | 65.40 | **58.30** |
| OCRBench v2 (EN) | 50.74 | 55.13 | 52.00 | **50.48** |
| OCRBench v2 (CN) | 62.48 | 58.62 | 59.84 | **59.33** |
| CRPE (existence) | 97.06 | 95.78 | 94.14 | **97.04** |
| CRPE (relation) | 71.86 | 73.44 | 64.84 | **72.86** |
| HallusionBench | 61.16 | 54.49 | 57.65 | **60.08** |
| EmbSpatial-Bench | 82.06 | 75.41 | 80.00 | **82.69** |
| CountBenchQA | 89.53 | 78.85 | 95.48 | **94.87** |
| RefCOCO | 90.42 | 90.12 | 83.67 | **82.17** |
| **Average** | 63.77 | 60.10 | 63.33 | **63.16** |

### Long Context

| Benchmark | Group | Qwen3.5 35B-A3B | DeepSeek-V4-Pro 1.6T-A49B | Kimi-K2 1T-A32B | **Youtu-VL 2.0 32B-A4B** |
| --- | --- | ---: | ---: | ---: | ---: |
| RULER | <=32K | 88.33 | 93.04 | 95.53 | **94.55** |
| RULER | 64K | 87.94 | 92.90 | 93.86 | **92.30** |
| RULER | 128K | 87.53 | 93.91 | 90.63 | **88.58** |
| RULER | 256K | 84.70 | 92.78 | 89.76 | **83.94** |
| LongBench v2 | Short | 41.11 | 51.67 | 50.00 | **43.89** |
| LongBench v2 | Medium | 32.56 | 40.93 | 38.14 | **43.72** |
| MRCR v2 | <=32K | 32.04 | 38.45 | 42.57 | **41.69** |
| MRCR v2 | 32K-128K | 25.69 | 26.55 | 35.08 | **35.90** |
| MRCR v2 | 128K-256K | 15.94 | 22.77 | 25.02 | **28.58** |
| **Average (9 groups)** | | 55.09 | 61.44 | 62.29 | **61.46** |

## BPBench

| Model | Total (activated) params | arXiv papers (Nov) | Code (Nov) | Parliamentary text (Jul) | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kimi K3 | 2.8T (104B) | 0.5918 | 0.2788 | 0.4894<sup>a</sup> | 0.4533<sup>b</sup> |
| Qwen4-Max | 2.4T (71B) | 0.5935 | 0.2773 | 0.5185<sup>a</sup> | 0.4631<sup>b</sup> |
| Qwen3.8-Max | 2.4T (95B) | 0.6264 | 0.3245 | 0.5399<sup>a</sup> | 0.4969<sup>b</sup> |
| GLM-5.3 | 744B (40B) | 0.6872 | 0.3477 | 0.5589<sup>a</sup> | 0.5313<sup>b</sup> |
| GLM-5.2 | 744B (40B) | 0.6951 | 0.3559 | 0.5590 | 0.5366 |
| Inkling | 975B (41B) | 0.7150 | 0.3990 | 0.5630 | 0.5590 |
| Qwen3.5 35B-A3B Base | 35B (3B) | 0.6726 | 0.4253 | 0.5993 | 0.5657 |
| **Youtu-VL 2.0 32B-A4B** | 32B (4B) | **0.6797** | **0.4354** | **0.6058** | **0.5736** |
| MiniMax-M3 | 428B (23B)<sup>d</sup> | 0.7120<sup>c</sup> | 0.4531<sup>c</sup> | 0.5955<sup>a,c</sup> | 0.5869<sup>b,c</sup> |
| Qwen3.5-9B-Base | 9B (dense) | 0.6990 | 0.4591 | 0.6282<sup>a</sup> | 0.5954<sup>b</sup> |
| Qwen3.5-4B-Base | 4B (dense) | 0.7318 | 0.4991 | 0.6661<sup>a</sup> | 0.6323<sup>b</sup> |
| Qwen3.5-9B | 9B (dense) | 0.7206 | 0.5562 | 0.6748<sup>a</sup> | 0.6506<sup>b</sup> |

The table reports bits per byte (BPB) on the 2026 BPBench slices. Lower scores are better. Each domain score is the unweighted mean of its slices. *Average* is our unweighted mean across the three domains, not an official BPBench leaderboard score. We measured Youtu-VL 2.0 and Qwen3.5 35B-A3B Base locally. Other scores come from BPBench’s July and November 2026 releases.

<sup>a</sup> Uses November Hansard and Congressional Record scores in place of July data.<br>
<sup>b</sup> The average includes a November substitute and is approximate.<br>
<sup>c</sup> Excludes 31 failed chunks.<br>
<sup>d</sup> Vendor-estimated parameter count.

## Inference

For serving, follow the [SGLang guide](./sglang_code/README.md). It covers setup, launch commands, and text and image requests with raw prompts at `POST /generate`.

### Transformers

Use CUDA PyTorch with `torch.float8_e8m0fnu`, matching `torchvision`, and a compatible FlashAttention 2 backend. KDA requires Flash Linear Attention (FLA) even for text-only inference:

```bash
python -m pip install transformers accelerate pillow einops 'flash-linear-attention[cuda]==0.5.2'
```

Text continuation example:

```python
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

model_id = "tencent/Youtu-VL-A4B-Base"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
)
inputs = processor(text=["The answer to the first question is"], return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(processor.tokenizer.decode(outputs[0], skip_special_tokens=False))
```

For image inputs, also pass `images=[pil_image]` and include `<|vision_start|><|image_pad|><|vision_end|>` in the prompt.

### Inference latency

The [technical report](#citation) compares Youtu-VL2.0-32B-A4B-Base and Qwen3.6-35B-A3B. Both models ran in BF16 on one node with eight GPUs. SGLang used all eight GPUs for both tensor and expert parallelism. Requests ran one at a time and generated 256 tokens each.

![P90 latency for text-only (top) and vision-language (bottom) requests at context lengths from 4K to 1M tokens.](./assets/throughput.png)

From left to right: P90 time to first token (seconds), time per output token (milliseconds), and end-to-end latency (seconds). Lower is better. Shading marks sparse DSA in Youtu-VL 2.0 from 64K onward. The 512K and 1M points measure latency, not accuracy beyond the 256K training window.

## Citation

```bibtex
@article{youtuvl2,
  title = {{Youtu-VL 2.0: Native Multimodal Intelligence with Modality-Aware Design}},
  author = {Youtu Foundation Model Team},
  journal = {arXiv:2611.40926},
  year = {2026},
  url = {https://huggingface.co/papers/2611.40926}
}
```

## License

See [LICENSE.txt](./LICENSE.txt).
