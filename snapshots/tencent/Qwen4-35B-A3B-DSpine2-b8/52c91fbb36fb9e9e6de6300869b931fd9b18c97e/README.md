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
---

<h1 align="center">DSpine2</h1>

<p align="center">
  <a href="https://github.com/Tencent/DSpine"><img src="https://img.shields.io/badge/Code-Tencent%2FDSpine-181717?logo=github" alt="GitHub"></a>
  <a href="https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/blob/main/LICENSE.txt"><img src="https://img.shields.io/badge/License-Apache%202.0-green" alt="License: Apache 2.0"></a>
</p>

**DSpine2** is a **0.6B** draft model trained on **128K-token sequences** for speculative decoding with [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Each **8-token block** pairs one anchor token with seven draft proposals.

- **Complementary Linear-Sparse Memory (CLSM)** shares the target’s sparse attention (QSA) KV cache and uses a learned gate to add information from its Gated DeltaNet states.
- **Spherical Dynamic Codebook Bridge (SDCB)** passes expected token embeddings between layers using a fixed shortlist and dynamically selected vocabulary clusters.
- **Causal Tail Corrector** rescores candidates generated in parallel, one position at a time, using the anchor and earlier proposals.

## Results

We evaluated all six methods on **3,000 prompts** across **eight task categories**, with context lengths spanning **0–128K tokens**.

- **Benchmark suite** — We drew prompts from public test and validation splits of HumanEval, MBPP, LiveCodeBench, LongSWE-Bench, CodeSpan, LongSpec, BFCL-v3, GSM8K, MATH-500, AIME 2024, MMLU-Pro, IFEval, Spider, MT-Bench, and WildBench-v2. We will release the complete evaluation suite and reproduction scripts shortly.
- **Evaluation protocol and baselines** — All methods used `Qwen/Qwen4-35B-A3B` as the target model with identical sampling parameters (`temperature=0.6`, `top_p=0.95`, `top_k=20`) and a maximum context length of `128K`. For each baseline draft model, we used its official public Hugging Face checkpoint, recommended SGLang configuration, and default speculative block size (`Block`).
- **Metric** — **Mean Accepted Length** measures the average number of tokens accepted per speculative verification step, including the target model’s bonus token.

DSpine2 averaged **4.02 tokens per verification step** overall and **5.12** for 64K–128K contexts.

### By task

| Method | Block | Code Gen | Code Editing | Tool Calling | Math | Knowledge QA | Long-Doc QA | JSON & SQL | Chat & Writing | Overall |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native MTP | 4 | 2.53 | 2.66 | 2.69 | 2.51 | 2.37 | 2.52 | 2.52 | 2.33 | 2.50 |
| [DFlash2 (RadixArk)](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 8 | 3.49 | 3.41 | 3.18 | 3.32 | 2.86 | 2.81 | 3.10 | 2.63 | 3.07 |
| [DFlash2 (incoai)](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | 8 | 3.58 | 3.53 | 3.26 | 3.34 | 2.87 | 2.89 | 3.21 | 2.67 | 3.14 |
| [DFlash2 (dymoo)](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2) | 16 | 3.70 | 3.67 | 3.46 | 3.46 | 2.93 | 2.93 | 3.31 | 2.67 | 3.22 |
| [DMTP (Piggy12)](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) | 8 | 3.61 | 4.30 | 4.31 | 3.58 | 3.14 | 3.55 | 3.62 | 2.99 | 3.55 |
| **DSpine2** | 8 | **4.11** | **4.82** | **4.73** | **4.19** | **3.56** | **3.96** | **4.02** | **3.37** | **4.02** |

### By context length

![Mean accepted length for DSpine2 and five baselines across five context length ranges from 0 to 128K tokens](./comparison_by_context.png)

## Quick start

Using Python 3.11+ and SGLang 1.0.0.

```bash
python -m pip install "sglang-dspine @ git+https://github.com/tencent/dspine"
```

```bash
sglang serve \
  --model-path Qwen/Qwen4-35B-A3B \
  --speculative-algorithm DSPINE2 \
  --speculative-draft-model-path tencent/Qwen4-35B-A3B-DSpine2-b8 \
  --speculative-num-draft-tokens 8 \
  --tp-size 1 \
  --mamba-radix-cache-strategy extra_buffer \
  --mem-fraction-static 0.85 \
  --context-length 131072 \
  --max-running-requests 32 \
  --cuda-graph-max-bs-decode 32 \
  --port 30000 \
  --trust-remote-code
```


<details>
<summary>Test request</summary>

```bash
curl -sS http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "Write a Python function that merges two sorted lists.",
    "sampling_params": {
      "temperature": 0.6,
      "top_p": 0.95,
      "top_k": 20,
      "max_new_tokens": 128
    }
  }'
```

[SGLang’s `meta_info.spec_accept_length`](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/speculative/spec_decoding_metrics.py#L36-L54) includes the target’s bonus token.

</details>

## License

[Apache License 2.0](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/blob/main/LICENSE.txt)
