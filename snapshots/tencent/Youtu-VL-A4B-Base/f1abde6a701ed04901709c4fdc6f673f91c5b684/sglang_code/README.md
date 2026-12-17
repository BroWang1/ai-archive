# SGLang Serving for Youtu-VL-A4B-Base

This directory provides the external SGLang model adapter and launch script for serving **Youtu-VL-A4B-Base** (`Youtu-VL2.0-32B-A4B-Base`), preserving the trained hybrid decoder (`3 KDA : 1 gated DSA`, four-stream Gated Residual, modality-aware Quantile Balancing MoE, and Text-selective Engram).

## Requirements

Validated package versions:

- **SGLang**: `0.5.20` (with native GatedResidual, PLE, and SiTU support)
- **PyTorch**: `2.13.0` (CUDA)
- **Transformers**: `5.17.0`
- **FlashInfer**: `flashinfer-python==0.6.18`
- **Flash Linear Attention**: `flash-linear-attention==0.5.2`

Hardware:

- Single-node multi-GPU machine in `bfloat16` (recommended: 8× 80GB+ GPUs such as H100/H200).
- The model checkpoint must be downloaded to a local directory containing `config.json` and the `.safetensors` weights.

## Quick Start

### 1. Default High-Throughput Serving (8 GPUs, 4 Replicas)

By default, `serve_youtu_vl_moe_sglang.sh` starts **4 data-parallel replicas** with `TP=2, EP=2, DP=4` (`2 × 4 = 8` GPUs) behind one HTTP endpoint on port `8000`:

```bash
# Activate your SGLang 0.5.20 environment, or set SGLANG_ENV=/path/to/env
MODEL_PATH=/path/to/Youtu-VL-A4B-Base \
  bash /path/to/Youtu-VL-A4B-Base/sglang_code/serve_youtu_vl_moe_sglang.sh
```

### 2. Single-Replica Long-Context Serving (8 GPUs, up to 256K)

For long-context workloads (64K–256K), run a single 8-GPU replica by setting `DP_SIZE=1`:

```bash
MODEL_PATH=/path/to/Youtu-VL-A4B-Base \
TP_SIZE=8 EP_SIZE=8 DP_SIZE=1 PORT=8000 \
  bash /path/to/Youtu-VL-A4B-Base/sglang_code/serve_youtu_vl_moe_sglang.sh
```

> **Note:** `DP_SIZE` defaults to `4`. Always pass `DP_SIZE=1` (or `--dp-size 1`) when raising `TP_SIZE` to `8` on an 8-GPU node.

### 3. Launching Directly via Python

If you prefer invoking Python directly instead of the shell wrapper (always launch via `launch.py` rather than `python -m sglang.launch_server` so config compatibility patches and linear-attention cache registration run before `ServerArgs` initialization):

```bash
export PYTHONPATH=/path/to/Youtu-VL-A4B-Base
export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_code
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=sglang_code
export SGLANG_EXTERNAL_MM_MODEL_ARCH=YoutuVLMoEForConditionalGeneration
export SGLANG_MM_BUFFER_SIZE_MB=0
export SGLANG_MM_SKIP_COMPUTE_HASH=0

python -m sglang_code.launch \
  --model-path /path/to/Youtu-VL-A4B-Base \
  --tp-size 2 --ep-size 2 --dp-size 4 --pp-size 1 \
  --trust-remote-code --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --host 0.0.0.0 --port 8000 \
  --mem-fraction-static 0.75 \
  --chunked-prefill-size 16384 --max-prefill-tokens 32768 \
  --mm-preprocess-cache-size-mb 0 --mm-feature-transport cpu \
  --page-size 1 --disable-radix-cache \
  --cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled
```

## Sending Requests

**Youtu-VL-A4B-Base** is a pre-trained **base** model without instruction tuning. Use raw prompts with `POST /generate`.

### Text Continuation

```bash
curl -s http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The answer of Q1 is (A). The answer of Q2 is (B). The answer of Q3 is (",
    "sampling_params": {
      "max_new_tokens": 32,
      "temperature": 0.0
    }
  }'
```

### Multimodal (Image + Text)

Include `<|vision_start|><|image_pad|><|vision_end|>` in the prompt and pass the image path or URL via `image_data`:

```bash
curl -s http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "<|vision_start|><|image_pad|><|vision_end|>Describe this image in one sentence:",
    "image_data": ["/path/to/image.jpg"],
    "sampling_params": {
      "max_new_tokens": 64,
      "temperature": 0.0
    }
  }'
```

## Configuration

`serve_youtu_vl_moe_sglang.sh` accepts both environment variables and CLI flags (CLI takes precedence):

| Environment Variable | CLI Flag | Default | Description |
| --- | --- | --- | --- |
| `MODEL_PATH` | `--model-path` | *(required)* | Local path to the Hugging Face checkpoint directory. |
| `SGLANG_ENV` | — | *(active Python)* | Optional path to a conda/venv prefix containing SGLang `0.5.20`. |
| `PORT` | `--port` | `8000` | HTTP server port (`--host` is bound to `0.0.0.0`). |
| `TP_SIZE` | `--tp-size` | `2` | Tensor parallelism per replica. |
| `EP_SIZE` | `--ep-size` | `TP_SIZE` | Expert parallelism per replica. |
| `DP_SIZE` | `--dp-size` | `4` | Number of independent replicas (`GPUs = TP_SIZE × DP_SIZE`). |
| `MEM_FRACTION_STATIC` | `--mem-fraction-static` | `0.75` | Static GPU memory fraction reserved for KV/Mamba cache. |
| `CHUNKED_PREFILL_SIZE` | `--chunked-prefill-size` | `16384` | Tokens per prefill chunk. |
| `MAX_PREFILL_TOKENS` | `--max-prefill-tokens` | `32768` | Maximum prefill tokens per forward batch. |
| `CONTEXT_LENGTH` | `--context-length` | *(from config, 262144)* | Override maximum sequence length. |
| `DISABLE_CUDA_GRAPH` | `--disable-cuda-graph` | `0` | Set to `1` to disable both decode and prefill CUDA graphs. |
| `DISABLE_RADIX_CACHE` | `--disable-radix-cache` | `1` | Keeps radix cache disabled by default for multimodal/KDA correctness. |
| `DISABLE_OVERLAP_SCHEDULE` | `--disable-overlap-schedule` | `0` | Set to `1` to disable overlap scheduling. |
| `SERVED_MODEL_NAME` | `--served-model-name` | `Youtu-VL-A4B-Base` | Model name exposed by the server. |
| `UTU_OPT` | — | `1` | Master switch for fused custom kernels; set `UTU_OPT=0` to fall back to reference PyTorch/SGLang ops. |
| `MOE_EXTRA_ARGS` | — | *(empty)* | Extra flags appended directly to SGLang launch arguments. |

### Optional Performance Tuning

The following opt-in environment variables are disabled (`0`) by default and can be enabled for long-context or multi-image workloads:

| Environment Variable | Default | Description |
| --- | --- | --- |
| `UTU_OPT_DSA_MIN_CONTEXT` | `0` | Prompt-length threshold (e.g. `65536`) below which prefill uses dense MLA while still writing indexer keys so decode remains sparse. |
| `UTU_OPT_SHARED_MM_SELECT` | `0` | Set to `1` to route each multimodal token to its matching text/vision shared expert via grouped GEMM instead of running both and masking. |
| `UTU_OPT_GPU_MM_HASH` | `0` | Set to `1` to precompute multimodal image feature hashes on GPU before CPU transfer (reduces CPU overhead on multi-image requests; retains tokenizer staging heap via glibc `mallopt`). |
| `UTU_OPT_SP_MEGAMOE_MM` | `0` | Set to `1` (with `UTU_OPT_SP_MEGAMOE=1`) to enable multimodal MegaMoE under sequence parallelism (e.g. `TP=8 EP=8`). |

## Notes & Limitations

- **Multimodal Endpoint (`POST /generate`)**: For this base checkpoint, `chat_template.jinja` does not emit image placeholder tokens. Always use `POST /generate` with explicit `<|vision_start|><|image_pad|><|vision_end|>` placeholders and `image_data` for multimodal prompts; sending `image_url` to `/v1/chat/completions` silently drops image placeholders.
- **Supported Modalities**: Text and image inputs are supported. Video inputs are not supported.
- **Parallelism**: Single-node TP/EP/DP serving is supported. Pipeline parallelism (`--pp-size > 1`) is not supported and is rejected at launch.
- **MoE Runner Backend**: Do not pass `--moe-runner-backend triton_kernel`, as that specialized backend does not support this checkpoint's SiTU activation. Use the default (`auto` / generic Triton or DeepGEMM).
- **Prefill CUDA Graph**: Decode CUDA graphs (`full`) are enabled by default, while prefill CUDA graphs remain `disabled` by default to preserve multimodal boundary handling.
- **Offline Loading**: `HF_HUB_OFFLINE` defaults to `1` because `MODEL_PATH` must be a local directory; set `HF_HUB_OFFLINE=0` if you need online access.
- **NVCC Preflight**: The launcher runs a lightweight `nvcc` + `c++` check before spawning workers to fail fast on broken CUDA toolchains; set `SGLANG_SKIP_NVCC_PREFLIGHT=1` to bypass it.
