# Sage-Evolve-35B Deployment Guide

The **Sage-Evolve-35B** release is a 35B-A3B Mixture-of-Experts (MoE) model stored in `bfloat16` weight format. This guide provides deployment examples for the following configurations across **LMDeploy**, **vLLM**, and **SGLang**:

- MTP speculative decoding (Recommended)
- Basic serving without MTP
- Long-context inference configuration
- OpenAI-compatible client invocation

> **NOTE:** The commands below are reference configurations. Inference frameworks are under active development, so please refer to the latest framework documentation and your local validation results when tuning production deployments.

---

## LMDeploy

Use the latest [LMDeploy](https://github.com/InternLM/lmdeploy) (`>=0.13.0`).

- **Serving with MTP (Recommended)**

```bash
lmdeploy serve api_server \
    internlm/Sage-Evolve-35B \
    --trust-remote-code \
    --backend pytorch \
    --tp 2 \
    --reasoning-parser default \
    --tool-call-parser qwen3_coder \
    --speculative-algorithm qwen3_5_mtp \
    --speculative-num-draft-tokens 4 \
    --max-batch-size 256
```

- **Basic Serving without MTP**

```bash
lmdeploy serve api_server \
    internlm/Sage-Evolve-35B \
    --trust-remote-code \
    --backend pytorch \
    --tp 2 \
    --reasoning-parser default \
    --tool-call-parser qwen3_coder
```

- **Long-Context Serving**

For ultra-long-context inference (e.g., 256K–512K tokens), configure `--session-len` and YaRN RoPE scaling parameters as needed:

```bash
lmdeploy serve api_server \
    internlm/Sage-Evolve-35B \
    --trust-remote-code \
    --tp 2 \
    --backend pytorch \
    --reasoning-parser default \
    --tool-call-parser qwen3_coder \
    --session-len 262144 \
    --max-batch-size 64
```

---

## vLLM

Use the latest [vLLM](https://github.com/vllm-project/vllm) release or nightly Docker image.

- **Serving with MTP (Recommended)**

```bash
vllm serve internlm/Sage-Evolve-35B \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

- **Basic Serving without MTP**

```bash
vllm serve internlm/Sage-Evolve-35B \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder
```

---

## SGLang

Use the latest [SGLang](https://github.com/sgl-project/sglang) release or nightly Docker image.

- **Serving with MTP (Recommended)**

```bash
SGLANG_ENABLE_SPEC_V2=1 \
python3 -m sglang.launch_server \
    --model-path internlm/Sage-Evolve-35B \
    --trust-remote-code \
    --tp-size 2 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --mamba-scheduler-strategy extra_buffer \
    --speculative-algo 'NEXTN' \
    --speculative-eagle-topk 1 \
    --speculative-num-steps 3 \
    --speculative-num-draft-tokens 4
```

- **Basic Serving without MTP**

```bash
python3 -m sglang.launch_server \
    --model-path internlm/Sage-Evolve-35B \
    --trust-remote-code \
    --tp-size 2 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder
```

---

## Client Request Example

Once the API server is running (default port `23333` for LMDeploy, `8000` for vLLM / SGLang), you can query it via the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://127.0.0.1:23333/v1",  # Change to :8000/v1 for vLLM or SGLang
)

model_name = client.models.list().data[0].id

response = client.chat.completions.create(
    model=model_name,
    messages=[
        {"role": "user", "content": "Explain why 2D simple random walks are recurrent while 3D random walks are transient."}
    ],
    max_tokens=4096,
    temperature=0.8,
    top_p=0.95,
)

print(response.choices[0].message.content)
```

To disable thinking mode dynamically on a per-request basis, pass `enable_thinking: False` via `chat_template_kwargs`:

```python
response = client.chat.completions.create(
    model=model_name,
    messages=[{"role": "user", "content": "Summarize Sage Evolve in two sentences."}],
    max_tokens=1024,
    temperature=0.8,
    top_p=0.95,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False}
    },
)
```
