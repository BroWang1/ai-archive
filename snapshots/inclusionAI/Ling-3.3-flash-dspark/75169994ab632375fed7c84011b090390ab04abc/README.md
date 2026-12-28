---
library_name: sglang
pipeline_tag: image-text-to-text
base_model: inclusionAI/Ling-3.3-flash
tags:
- speculative-decoding
- dspark
- draft-model
license: mit
language:
- en
- zh
---

# Ling-3.3-flash-dspark

## Model Overview

**Ling-3.3-flash-dspark-bf16** is a draft model for speculative decoding with [Ling-3.3-flash](https://huggingface.co/inclusionAI/Ling-3.3-flash) on text-only and vision-language tasks. It proposes up to five tokens in parallel for verification.

Three MoE Transformer layers process hidden states from the target’s last three CSA layers. Each uses sliding window attention (SWA) over up to 2,048 preceding tokens and activates 4 of 128 routed experts per token. A low-rank Markov head models token dependencies within each block, and a confidence head estimates per-token acceptance probabilities for adaptive verification. Excluding the shared token embeddings and LM head, the model has approximately **6.43B total parameters** and **0.58B active parameters per token**.

We trained the draft model on a mix of text-only and vision-language data using **FP8 mixed precision** and **512K-token sequences**. The released **BF16** weights can be quantized to FP8 for inference.

## Acceptance Length

We evaluated the draft model using **5 speculative tokens** per round, `temperature=1.0`, `top_p=0.95`, and `top_k=20`.

| Group | Benchmark | Acceptance Length (5 draft tokens) |
| :--- | :--- | ---: |
| NLP | GSM8K | 4.616 |
|  | MATH-500 | 4.624 |
|  | AIME 2025 | 4.332 |
|  | HumanEval | 4.671 |
|  | MBPP | 4.608 |
|  | LiveCodeBench | 4.129 |
|  | MT-Bench | 3.334 |
|  | Alpaca | 3.103 |
|  | Arena-Hard-v2 | 3.306 |
| VL | MMMU-Pro | 3.563 |
|  | MathVision | 3.704 |
|  | CharXiv | 4.289 |
| Long context | AA-LCR | 4.346 |
|  | HLE-NLP | 3.676 |
|  | HLE-VL | 3.469 |

Acceptance length (AL) measures the average number of tokens generated per verification round, including the bonus token, aggregated across all requests for each benchmark (Token Micro).

## Serving with SGLang

For full instructions on serving with DSpark, see the [Ling-3.3-flash Quickstart](https://huggingface.co/inclusionAI/Ling-3.3-flash#quickstart).