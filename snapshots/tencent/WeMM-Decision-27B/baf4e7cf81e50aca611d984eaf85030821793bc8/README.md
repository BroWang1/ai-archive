---
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
---
# WeMM-Decision-27B

**WeMM-Decision-27B** is the flagship dense 27B multimodal decision model from the **WeMM-Decision** series, built on `Qwen/Qwen3.5-27B`. Purpose-built for high-accuracy, structured, single-pass decision making across **text and images**, it combines a **Depth-Recurrent Loop** protocol with **in-process PaddleOCR (`PP-OCRv6_small`)** and directly outputs calibrated probability distributions, confidence scores, and deterministic structured decisions in one forward pass (`output_tokens = 0`)—without autoregressive text generation.

## Architecture & Inference Features

- **Single-Pass Code Readout**: Uses a BF16 `Qwen3.5-27B` backbone with `noncausal_full_attention` and an FP32 255-way code readout head (`readout.safetensors`) to score all candidate options in one forward pass.
- **Depth-Recurrent Loop (Enabled by Default)**: Configured in `decision_config.json` to execute `64` physical decoder layers as **`88` effective layer calls** per forward pass, repeating layer blocks `[24, 36)` and `[36, 48)` with residual weight `alpha = 0.25` (no extra weights required). Can be dynamically toggled or adjusted via `loop_enabled` / `loop_alpha` (`--loop on|off`, `--loop-alpha`).
- **Typed Decision Primitives**:
  - **`choice`**: Selects among up to 255 options with a full calibrated probability distribution and confidence score.
  - **`noul`**: Evaluates binary yes/no propositions, returning a calibrated probability in `[0, 1]`.
  - **`score`**: Evaluates ordered multi-level rubrics (2–10 levels), returning an expected continuous score and per-level distribution.
- **Built-in PaddleOCR (`PP-OCRv6_small`, Enabled by Default)**: Vision inputs are processed up to `max_pixels = 1,638,400` (1.6 MP per image). Official Hugging Face Safetensors weights (`PaddlePaddle/PP-OCRv6_small_det_safetensors` and `PaddlePaddle/PP-OCRv6_small_rec_safetensors`) are bundled offline in `ocr_models/` and run **in-process in PyTorch + `transformers`** (no PaddlePaddle installation required). OCR text is automatically injected into the prompt when `chars >= 100` and `alnum >= 4`.
- **Self-Contained Package**: Bundles model weights, `ocr_models/`, standalone CLI/HTTP utilities, and the Decision Index evaluation engine (`batch_size=8`, `max_batch_tokens=8192`).

## WeMM-Decision Model Series

| Model | Backbone | Architecture | Weights Size | Default `batch_size` | Recommended VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| [tencent/WeMM-Decision-4B](https://huggingface.co/tencent/WeMM-Decision-4B) | `Qwen/Qwen3.5-4B` | Dense 4B (32 layers) | ~9.1 GB | `8` | >= 16 GB |
| [tencent/WeMM-Decision-9B](https://huggingface.co/tencent/WeMM-Decision-9B) | `Qwen/Qwen3.5-9B` | Dense 9B (32 layers) | ~16.8 GB | `8` | >= 24 GB |
| **[tencent/WeMM-Decision-27B](https://huggingface.co/tencent/WeMM-Decision-27B)** *(this repo)* | `Qwen/Qwen3.5-27B` | Dense 27B (Depth-Recurrent Loop: 64→88 layers) | ~52.2 GB | `8` | >= 60 GB |
| [tencent/WeMM-Decision-35B-A3B](https://huggingface.co/tencent/WeMM-Decision-35B-A3B) | `Qwen/Qwen3.6-35B-A3B` | MoE 35B / 3B active (40 layers) | ~69.3 GB | `4` | >= 80 GB |

## Requirements

Python 3.10+ (tested on Python 3.12, CUDA 12.8 / 13.0) and an NVIDIA GPU with >= 60 GB VRAM (e.g., A800-80GB / H20-96GB / H100-80GB / RTX PRO 6000):

```bash
# Optional — on CUDA 12.8/12.9 hosts (e.g. A800 / H20), install cu128 PyTorch first
# (skip this line on CUDA 13.0+ hosts such as RTX PRO 6000, where default PyPI +cu130 works directly):
# python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
env -u PIP_CONSTRAINT -u NVIDIA_PRODUCT_NAME -u NVIDIA_PYTORCH_VERSION \
  python -m pip install --no-build-isolation --no-deps causal-conv1d==1.7.0
```

## Quickstart

Run the bundled end-to-end verification (checking 64→88 loop execution trace + `PP-OCRv6_small`) and Text/Vision demo directly from the model directory:

```bash
bash inference/quickstart.sh
python3 inference/run_infer.py --demo
```

## Python Usage (`transformers` `AutoModel`)

```python
import torch
from transformers import AutoModel

model_id = "tencent/WeMM-Decision-27B"  # or local checkpoint path "."

# Both Depth-Recurrent Loop (64->88 layers, alpha=0.25) and PP-OCRv6_small are enabled by default.
model = AutoModel.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device="cuda:0",
)

# 1. Multi-option decision (`choice`)
choice_resp = model.system_one(
    state={"service": "payment-api", "p99_latency_ms": 4820, "db_pool": "100/100"},
    questions={
        "action": {
            "type": "choice",
            "instructions": "Select the safest immediate mitigation action.",
            "criteria": {
                "rollback": "Roll back the synchronous lock deployment immediately.",
                "wait": "Wait 24 hours without action.",
            },
        }
    },
)
print(choice_resp["answers"]["action"])

# 2. Multimodal binary judgment (`noul`, with bundled PP-OCRv6_small enabled by default)
noul_resp = model.system_one(
    state="Examine the attached invoice image.",
    images=["inference/assets/sample_invoice.png"],
    questions={
        "exceeds_1000": {
            "type": "noul",
            "instructions": "Is the TOTAL DUE (USD) greater than $1,000.00?",
        }
    },
)
print(noul_resp["answers"]["exceeds_1000"])

# 3. Rubric-based scoring (`score`)
score_resp = model.system_one(
    state="The summary covers all key metrics accurately, though one minor footnote is omitted.",
    questions={
        "quality": {
            "type": "score",
            "instructions": "Rate the overall quality of the summary.",
            "criteria": [
                "Poor: inaccurate or missing core facts",
                "Fair: partially accurate with notable gaps",
                "Good: accurate with minor omissions",
                "Excellent: complete, accurate, and well-structured",
            ],
        }
    },
)
print(score_resp["answers"]["quality"])

model.close()
```

## More Documentation

For batch CLI inference, `pipeline("decision")` usage, structured `assets`-payload compatibility, HTTP serving, dynamic Loop/OCR controls, and Decision Index evaluation, see [`inference/README.md`](./inference/README.md).
