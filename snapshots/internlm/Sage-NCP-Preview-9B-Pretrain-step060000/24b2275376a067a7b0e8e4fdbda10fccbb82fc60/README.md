---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
language:
- en
- zh
tags:
- ncp
- next-concept-prediction
- custom_code
- pretraining
---

# Sage-NCP-Preview-9B-Pretrain-step060000

[Base](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base) · [Instruct](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Instruct) · [Agent](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Agent) · [Blender](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Blender) · [All checkpoints](https://huggingface.co/collections/internlm/sage-ncp-preview-9b-6b2b82c737ef6b5d09c34811)

[Overview](#model-overview) · [Architecture](#architecture) · [Checkpoints](#training-and-checkpoints) · [Results](#benchmark-results) · [Quick start](#quick-start) · [LMDeploy](#inference-with-lmdeploy) · [vLLM](#inference-with-vllm) · [Citation](#citation) · [License](#license)

## Model Overview

We saved this checkpoint at **pretraining step 60,000**, after approximately **2.013 trillion tokens**. It includes the token embedding renormalization performed at this step.

Sage-NCP-Preview-9B is an 8.9B-parameter dense language model trained with next-token prediction and **Next Concept Prediction (NCP)**. The [ten checkpoints](#benchmark-results) cover the full run at intervals of roughly two trillion tokens.

## Architecture

Each concept represents a block of four tokens. For example, the encoder averages the hidden states of tokens 1–4 to form the first concept. The concept predictor then estimates the concept representation of tokens 5–8. The decoder uses this prediction to generate those four tokens one at a time.

| Module | Layers | Input |
|---|---:|---|
| Token encoder | 8 | One embedding per token |
| Concept predictor | 16 | One pooled state per four tokens |
| Token decoder | 8 | Token states and causally aligned concept predictions |

Each block of four layers consists of three Gated DeltaNet layers followed by one Multi-head Latent Attention (MLA) layer. Learned residual connections mix states across layers and carry information from the encoder and predictor to the decoder.

The concept predictor uses 32 codebooks, each with 128 vectors of 128 dimensions. A separate head scores the vectors in each codebook and uses the raw scores to compute a weighted sum. Concatenating the 32 sums yields a 4,096-dimensional concept vector.

| Property | Value |
|---|---|
| Parameters | 8.90B |
| Hidden / feed-forward dimensions | 4,096 / 12,288 |
| Gated DeltaNet | 16 query/key heads, 32 value heads, 128 dimensions per head |
| MLA | 24 heads, query rank 1,536, key/value rank 512 |
| Token embedding rows | 248,320 |
| Context window | 8,192 tokens |
| Position encoding | RoPE, base 10,000,000 |
| Model architecture | `SageNCPForCausalLM` |

## Training and Checkpoints

We pretrained Sage on English and Chinese text, source code, scientific documents, and patents. Each batch contained 4,096 sequences of 8,192 tokens. We used Muon for the attention and feed-forward projection matrices and Adam for the token embeddings and output head.

The training loss combines cross-entropy for next-token prediction, mean squared error for next-concept prediction, and a vector quantization loss.

We averaged the weights from steps 584,000, 588,000, 592,000, and 596,047 to produce [PretrainMerge](https://huggingface.co/internlm/Sage-NCP-Preview-9B-PretrainMerge), the starting point for mid-training. The [Base](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base) model combines three checkpoints from that later stage.

## Benchmark Results

The table tracks C-Eval and NQ-Open scores across ten pretraining checkpoints. We estimate cumulative token counts using 33,554,432 tokens per update.

| Step | Tokens (trillions) | C-Eval accuracy | NQ-Open F1 |
|---:|---:|---:|---:|
| **60,000** | **2.013** | **53.05** | **13.28** |
| [119,000](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step119000) | 3.993 | 67.01 | 17.49 |
| [179,000](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step179000) | 6.006 | 69.61 | 18.48 |
| [238,000](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step238000) | 7.986 | 70.28 | 18.10 |
| [298,000](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step298000) | 9.999 | 69.99 | 18.58 |
| [358,000](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step358000) | 12.012 | 72.21 | 19.81 |
| [417,000](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step417000) | 13.992 | 70.95 | 20.50 |
| [477,000](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step477000) | 16.005 | 71.10 | 20.40 |
| [536,000](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step536000) | 17.985 | 73.40 | 20.98 |
| [596,047](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step596047) | 20.000 | 71.92 | 21.62 |

We used BF16 weights and five examples per prompt for both tasks. Scores are on a 0–100 scale.

- **C-Eval** covers all 1,346 validation questions across 52 subjects. We chose the most likely answer letter, broke ties in option order, and averaged accuracy over questions.
- **NQ-Open** covers 3,610 questions without retrieved passages. We used greedy decoding with a limit of 256 generated tokens. For each question, we scored the first nonempty line and took the highest normalized token F1 across reference answers.

## Quick Start

Use Python 3.12 and a CUDA GPU with BF16 support. The following command installs the packages in [requirements.txt](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step060000/blob/main/requirements.txt). Pass a plain-text prompt directly to the tokenizer. The Transformers implementation expects unpadded inputs and recomputes the full prefix at each decoding step. The prompt and completion share an 8,192-token window. With `max_new_tokens=24`, keep the prompt at or below 8,168 tokens.

```bash
python -m pip install torch==2.9.1 transformers==5.18.0 accelerate==1.12.0 \
    flash-linear-attention==0.5.1 fla-core==0.5.1
```

```python
import os

# Use the bundled PyTorch paths for normalization, projections and attention.
for option in (
    "TE_RMS", "TE_MLA_PROJ", "GDN_TE_OUT_NORM", "TE_MLP_FC1",
    "MLA_TE_INPUT_NORM", "TE_FINAL_NORM", "FA3", "COMPILE_CROSS_ROUTER",
):
    os.environ[f"SAGE_NCP_{option}"] = "0"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "internlm/Sage-NCP-Preview-9B-Pretrain-step060000"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
).eval()

prompt = "The speed of light in a vacuum is approximately"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=24,
        do_sample=False,
        use_cache=False,
        pad_token_id=tokenizer.pad_token_id,
    )

new_tokens = output[0, inputs.input_ids.shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

## Inference with LMDeploy

Use a separate Python 3.12 environment for LMDeploy. Download the checkpoint with the Hugging Face CLI.

```bash
python -m pip install huggingface-hub==1.31.0
hf download internlm/Sage-NCP-Preview-9B-Pretrain-step060000 --local-dir ./Sage-NCP-Preview-9B-Pretrain-step060000
cd ./Sage-NCP-Preview-9B-Pretrain-step060000
```

On H200, install the [base dependencies](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step060000/blob/main/requirements-lmdeploy.txt) for CUDA 12.8.

```bash
python -m pip install -r requirements-lmdeploy.txt
```

Install LMDeploy and its CUDA extensions using the [Sage-NCP installation instructions](https://github.com/InternLM/lmdeploy/blob/ac53d180ee4ada3cd349023b9f6814e8c3b1ae0e/README.md#sage-ncp-9b-inference) at [ac53d180](https://github.com/InternLM/lmdeploy/commit/ac53d180ee4ada3cd349023b9f6814e8c3b1ae0e). On H200, run the dependency check with `--require-hopper-deps` to verify FA3, CuTe DSL and NCP FlashMLA.

Return to the model directory and run the following example on one H200. The PyTorch backend reads the original configuration directly and uses BF16 weights with FP32 GDN recurrent state. This checkpoint supports 8,192 tokens with standard RoPE.

```python
from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline

if __name__ == "__main__":
    backend = PytorchEngineConfig(
        dtype="bfloat16",
        session_len=8192,
        max_batch_size=1,
        max_prefill_token_num=4096,
        enable_prefix_caching=False,
        eager_mode=True,
    )
    with pipeline(".", backend_config=backend, trust_remote_code=False) as pipe:
        result = pipe(
            "The speed of light in a vacuum is approximately",
            gen_config=GenerationConfig(do_sample=False, max_new_tokens=24),
            do_preprocess=False,
        )
        print(result.text)
```

## Inference with vLLM

Sage-NCP support is under [upstream review in vLLM #77392](https://github.com/vllm-project/vllm/pull/77392). The [`feat/sage-ncp` branch](https://github.com/Nictheboy/vllm/tree/feat/sage-ncp) includes the changes from [#77389](https://github.com/vllm-project/vllm/pull/77389), [#77390](https://github.com/vllm-project/vllm/pull/77390), and [#77391](https://github.com/vllm-project/vllm/pull/77391). Choose one of the two installation commands below.

Use a separate Python 3.12 environment on Linux with Git and an NVIDIA Hopper GPU (H100 or H200) or newer. The [Sage-NCP implementation](https://github.com/Nictheboy/vllm/blob/feat/sage-ncp/vllm/models/sage_ncp/README.md) targets CUDA 12.8 or later. The [official precompiled wheel](https://wheels.vllm.ai/3392ed8b167c9afae37b7325d24c8cb2b3eb9206/cu132/vllm/) used here is built for **CUDA 13.2** (`cu132`). Check that your driver and PyTorch environment support this build. No local C++ or CUDA compilation is required.

We verified configuration loading with Transformers 5.27.1. If Transformers 5.18.0 reports a missing `shift_tokens` value, install `transformers==5.27.1` in the vLLM environment. Keep the original checkpoint configuration.

**Install with pip**

```bash
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=3392ed8b167c9afae37b7325d24c8cb2b3eb9206 \
python -m pip install "git+https://github.com/Nictheboy/vllm.git@feat/sage-ncp"
```

**Or install with uv**

```bash
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=3392ed8b167c9afae37b7325d24c8cb2b3eb9206 \
uv pip install "git+https://github.com/Nictheboy/vllm.git@feat/sage-ncp"
```

**Offline inference in Python**

Pass plain text directly to `generate`. The prompt and continuation share the 8,192-token context window.

```python
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(model="internlm/Sage-NCP-Preview-9B-Pretrain-step060000", dtype="bfloat16")
    outputs = llm.generate(
        ["The speed of light in a vacuum is approximately"],
        SamplingParams(temperature=0.0, max_tokens=24),
    )
    print(outputs[0].outputs[0].text)
```

For long generations, you can keep the GDN recurrent state in FP32 by passing `mamba_ssm_cache_dtype="float32"` to `LLM` or adding `--mamba-ssm-cache-dtype float32` to the server command. This uses more memory for the recurrent state and keeps model inference in BF16.

**OpenAI-compatible server**

Start this server after the offline script exits. Send a plain-text `prompt` to `/v1/completions`. Use `internlm/Sage-NCP-Preview-9B-Pretrain-step060000` as the request’s `model`.

```bash
vllm serve internlm/Sage-NCP-Preview-9B-Pretrain-step060000 \
    --dtype bfloat16 \
    --host 127.0.0.1 \
    --port 8000
```

## Citation

For details on Next Concept Prediction, see the [NCP-ArchPreview technical report](https://arxiv.org/abs/2609.10715).

```bibtex
@misc{sage_ncp_preview_9b_pretrain_step060000,
  title        = {{Sage-NCP-Preview-9B-Pretrain-step060000}},
  howpublished = {Hugging Face model repository},
  url          = {https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step060000}
}
```

## License

The model weights and code are licensed under the [Apache License 2.0](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Pretrain-step060000/blob/main/LICENSE).
