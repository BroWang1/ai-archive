---
library_name: transformers
license: apache-2.0
base_model:
- Qwen/Qwen3.5-0.8B
tags:
- decision-making
- multimodal
- structured-prediction
---

# Sage-Decision-1.5-0.8B

**Sage-Decision-1.5-0.8B** is a multimodal native structured decision model in the **Sage-Decision-1.5** family (`0.8B`, `2B`, `4B`, `9B`, `27B`), fine-tuned from **[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)**.
It accepts a shared `state`, a schema of named `questions`, and optional `images`, and returns a calibrated probability distribution for every question in a single forward pass.

## How inference works

1. Preserve the question and option order, and map each question's options to
   single-token answer symbols (`A`–`Z`, `a`–`z`, `0`–`9`, extended with
   existing single-token CJK symbols up to 1,203 options).
2. Render the system prompt, `state`, decision schema, and a complete
   assistant JSON skeleton with one `<decision>` placeholder per field.
   Preserve the checkpoint's chat template and empty thinking block.
3. Run one Hugging Face forward pass with bidirectional (non-causal)
   full-attention layers and causal Gated DeltaNet layers, and read logits at
   the position **immediately before each `<decision>` placeholder**.
4. Take a softmax over only that field's allowed candidate-symbol logits, then
   apply the checkpoint's probability calibration.
5. Map symbols back to the original option values and return typed JSON answers.

This API performs structured candidate scoring in one forward pass. It does not
call `generate()` or sample free-form text. A request can contain multiple
fields; no gold answers are inserted into the prompt. The inference compiler
uses only `state`, `questions`, and optional `images`.

## Benchmark results

Evaluated on the **Public Decision Index 0.3** suite (37 public benchmarks across
5 areas, 110,087 requests) and the **Public Vision Decision Index 0.3** suite
(11 public multimodal benchmarks, 12,210 requests) under identical prompts and
official scorers.

| Model | Public Decision Index 0.3 ↑ | Public Vision Decision Index 0.3 ↑ | Knowledge | Language | Retrieval | Tools | Arts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6 Luna (Decisions) | 47.34 | 59.89 | 31.34 | 51.06 | 49.37 | 68.05 | 37.13 |
| Microsoft Decision 1.1 | 60.78 | 68.71 | 50.32 | 63.51 | 65.28 | 75.90 | 44.07 |
| Gemini Decision 1 | 60.82 | 73.34 | 51.06 | 63.50 | 65.93 | 75.87 | 41.37 |
| Jev 1.14 | 60.70 | 74.08 | 57.12 | 61.18 | 63.53 | 73.78 | 39.16 |
| Intern-Decision-0.8B | 8.45 | 38.82 | 6.87 | 9.92 | 1.56 | 16.67 | 7.48 |
| Intern-Decision-2B | 14.99 | 53.40 | 11.50 | 18.98 | 10.81 | 19.33 | 14.17 |
| Intern-Decision-4B | 25.48 | 61.83 | 22.94 | 36.29 | 11.43 | 28.15 | 27.35 |
| **Sage-Decision-1.5-0.8B** | **50.82** | **58.71** | **26.50** | **53.51** | **66.14** | **71.82** | **37.64** |
| Sage-Decision-1.5-2B | 59.18 | 68.62 | 35.42 | 61.96 | 69.75 | 82.26 | 50.05 |
| Sage-Decision-1.5-4B | 68.63 | 75.61 | 51.59 | 71.58 | 74.28 | 88.20 | 58.00 |
| Sage-Decision-1.5-9B | 70.60 | 76.24 | 55.79 | 73.39 | 75.26 | 88.29 | 60.04 |
| Sage-Decision-1.5-27B | 73.76 | 79.35 | 62.99 | 76.03 | 76.14 | 89.01 | 63.11 |

## Quick start

Use **Python 3.12+** with PyTorch and Hugging Face Transformers. Install the
dependencies from the model directory, then import `DecisionEngine` from
`inference.py`:

```bash
pip install -r requirements.txt
```

```python
from inference import DecisionEngine

engine = DecisionEngine(device="cuda")  # Load once; reuse for subsequent requests.
request = {
    "state": "The customer was charged twice and asks for the extra payment back.",
    "questions": {
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this request?",
            "criteria": {
                "billing": "Payments and refunds",
                "delivery": "Shipping and delivery",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "Rate the priority.",
            "criteria": ["Low", "Medium", "High"],
        },
        "refund_requested": {
            "type": "noul",
            "instructions": "Is the customer asking for a refund?",
        },
    },
}
response = engine.predict(request)  # One Python dict in, one response dict out.
print(response["answers"])
```

`predict(request)` accepts one request dictionary per call and returns a
JSON-serializable Jev-compatible response. It does not read request files or
mutate the supplied dictionary. Reuse the engine across requests.

For multiple independent requests, `predict_many` scores them in order and
returns one response per input:

```python
responses = engine.predict_many([request_a, request_b, request_c])
```

Key options for `DecisionEngine`:

- `checkpoint`: defaults to the directory containing `inference.py`. Pass a
  local path to load another copy of the same scale so its default calibration
  temperature matches.
- `device` / `dtype`: defaults to `device="cuda"`, `dtype="bfloat16"`.
- `attn_implementation`: defaults to `"sdpa"` (`"flash_attention_2"` and
  `"eager"` are also supported). `inference.py` reads `sage_decision_attention`
  from `config.json` and automatically enables non-causal bidirectional
  attention on all 6 full-attention layers while keeping the
  18 Gated DeltaNet layers causal. Do not serve these
  weights with a causal-only wrapper, as causal masking degrades accuracy.
- `max_length`: defaults to `32768` tokens (configurable); inputs exceeding
  `max_length` are rejected without truncation.
- `max_pixels`: optional override for multimodal image processor `longest_edge`.
- On CUDA GPUs, installing `flash-linear-attention` and `causal-conv1d` enables
  fused Gated DeltaNet kernels; otherwise Transformers runs its exact PyTorch
  reference implementation automatically.

### Request format

```json
{
  "state": "The customer was charged twice and asks for the extra payment back.",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this request?",
      "criteria": {
        "billing": "Payments and refunds",
        "delivery": "Shipping and delivery"
      }
    },
    "urgency": {
      "type": "score",
      "instructions": "Rate the priority.",
      "criteria": ["Low", "Medium", "High"]
    },
    "refund_requested": {
      "type": "noul",
      "instructions": "Is the customer asking for a refund?"
    }
  }
}
```

- **choice**: `criteria` is an ordered object mapping option values to descriptions.
- **score**: `criteria` is a list (values become `"0"`, `"1"`, …) or an ordered
  object with finite numeric string keys.
- **noul**: a binary decision with options `no`, then `yes`. Optional criteria
  can describe these values using `no`/`yes` or `false`/`true` keys.

Supply one or more named questions per request, with up to **1,203 options** per
question. Inputs exceeding `DecisionEngine(max_length=32768)` are rejected
without truncation.

### Images

Set the request dictionary's `images` list in the intended order:

```python
request["images"] = ["images/frame-1.png", "images/frame-2.png"]
response = engine.predict(request)
```

The checkpoint processor handles image resizing and token expansion. Relative
paths are resolved against `DecisionEngine(media_root=".")` (default: the
working directory); image tokens count toward `max_length`.

### Response format

`answers` maps each field name to:

| Field | Meaning |
|---|---|
| `type` | `choice`, `score`, or `noul` |
| `probabilities` | Calibrated distribution over the original option values |
| `confidence` | Maximum candidate probability |
| `decision` | Highest-probability option value; lexical tie-breaking |
| `choice` | Selected value, for choice questions |
| `noul` | Probability of `yes`, for binary questions |
| `score` | Probability-weighted expected numeric value, for score questions |
| `legend` | Score values and their descriptions, for score questions |
| `source` | `local` |

The response follows the Jev envelope (`model`, `answers`, `usage`) together
with `backend` (`"hf"`), `attention_mode` (`"noncausal_full_attention"`),
`timing`, and `calibration`. `usage.output_tokens` and `usage.decision_count`
count scored fields, not generated text tokens. `confidence` for a score
question belongs to its most likely category; the reported expected `score` can
lie between categories.

## Calibration

The default temperature for **Sage-Decision-1.5-0.8B** is **`1.15361853`**. Each
checkpoint's global temperature was fitted independently by NLL minimization on
a deterministic 20% source-group split (20,222 groups / 21,848
requests across 35 Public Decision Index 0.3 benchmarks) and evaluated on the disjoint 80%
held-out split (**80,890 groups / 87,334 held-out requests /
187,971 labeled fields**), reducing ECE on **Sage-Decision-1.5-0.8B** from
**4.36%** to **1.36%** while preserving **66.17%**
weighted accuracy and **100%** of Top-10 retrieval rankings on `ToolRet` (685
queries) and `BRIGHT` (218 valid queries).

| Model | Default `T` | Held-Out Acc | Raw ECE ↓ | Calibrated ECE ↓ | Raw NLL ↓ | Calibrated NLL ↓ | Retrieval Top-10 Preserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Sage-Decision-1.5-0.8B** | **1.153619** | **66.17%** | **4.36%** | **1.36%** | **0.8819** | **0.8750** | **100% (0 changed)** |
| Sage-Decision-1.5-2B | 1.178300 | 72.44% | 4.05% | 1.39% | 0.7557 | 0.7462 | 100% (0 changed) |
| Sage-Decision-1.5-4B | 1.125386 | 79.84% | 1.88% | 1.21% | 0.5789 | 0.5753 | 100% (0 changed) |
| Sage-Decision-1.5-9B | 1.139244 | 81.48% | 1.66% | 0.61% | 0.5304 | 0.5266 | 100% (0 changed) |
| Sage-Decision-1.5-27B | 1.134724 | 83.67% | 1.22% | 0.94% | 0.4728 | 0.4691 | 100% (0 changed) |

`inference.py` applies candidate probability calibration directly on the
field-restricted distribution:

```text
p = softmax(candidate_logits.float())
calibrated_p = softmax(log(p) / T)
```

This is candidate probability calibration, **not a sampling temperature**. It
updates `confidence`, the `noul` probability, and the expected `score` while
preserving the argmax decision. For uncalibrated candidate probabilities, pass
`DecisionEngine(temperature=1.0)`. Any custom temperature must be finite and
positive.

## License and acknowledgment

Sage-Decision-1.5 is derived from the Qwen3.5 series. The original Qwen license is preserved
as [LICENSE-QWEN](LICENSE-QWEN). Retain the license and applicable
upstream notices when redistributing. These weights were modified by decision
tuning, and this release adds the structured inference wrapper and model card.
We thank the Qwen team for the original models and multimodal processor.
