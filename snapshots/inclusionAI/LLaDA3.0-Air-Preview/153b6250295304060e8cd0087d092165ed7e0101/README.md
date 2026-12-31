---
license: mit
model_name: LLaDA3.0-Air-Preview
base_model: inclusionAI/Ling-3.2-air
pipeline_tag: image-text-to-text
language:
- zh
- en
tags:
- llada
- mixture-of-experts
- block-diffusion
- self-speculative-decoding
- sglang
---

<p align="center">
  <img src="./assets/teams.png" width="416" alt="Ant Group, Inclusion AI and LLaDA">
</p>

<h1 align="center">LLaDA3.0-Air-Preview</h1>

<p align="center">
  <a href="https://www.inclusion-ai.org/LLaDA3.0/"><img src="https://img.shields.io/badge/Tech%20Blog-00857C.svg?logo=readme&amp;logoColor=white" alt="Tech Blog"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick%20Start-SGLang-1677ff" alt="Quick Start with SGLang"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-b5212f" alt="Cite with BibTeX"></a>
  <br>
  <a href="#architecture">Architecture</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="https://huggingface.co/collections/inclusionAI/llada30">LLaDA3.0 family</a> ·
  <a href="https://huggingface.co/inclusionAI/LLaDA3.0-Live">LLaDA3.0-Live</a>
</p>

**LLaDA3.0-Air-Preview** is a vision-language model with over 100 billion parameters. Its **self-speculative decoding (Self-Spec)** uses block diffusion (BD) to draft tokens in parallel and a single autoregressive (AR) pass to verify them. No separate draft model is required.

- **Speed** — Compared with AR on the same model, Self-Spec delivered [end-to-end speedups](#self-spec-speedups) of **3.27×** on general tasks, **2.44×** per model step on agentic tasks, and **2.58×** on vision-language tasks.
- **Reasoning** — 93.33 on AIME 2026 and 86.11 on GPQA Diamond.
- **Vision and tool use** — 90.82 on OmniDocBench 1.5 and 73.03 on Terminal-Bench 2.1.

## Architecture

LLaDA3.0-Air-Preview is built on [Ling-3.2-Air](https://huggingface.co/inclusionAI/Ling-3.2-air), a **124B-A5.5B MoE model with hybrid attention (KDA + Gated MLA)**. We continued training the model by jointly optimizing next-token prediction and masked block reconstruction.

![LLaDA3.0-Air-Preview architecture with BiKDA, joint AR and BD training, and a decoding round from parallel drafting through optional correction to causal AR verification.](./assets/architecture.png)

The diagram shows top-1 verification. The sampling preset uses rejection sampling.

- **BiKDA** lets tokens use context in both directions within a block while preserving causal order across blocks.
- **SOLDIFF** learns which masked tokens to reveal first during training.
- The **correction head** uses earlier draft tokens to rescore later candidates without another backbone pass.

## Evaluation

### Benchmark results

We evaluated LLaDA3.0-Air-Preview on 19 benchmarks across reasoning, coding, tool use and vision.

![Scores for LLaDA3.0-Air-Preview and four comparison models on eight general, six agentic, and five vision-language benchmarks.](./assets/benchmarks.png)

We used step-level scoring for SciCode, the Claude Code harness for SWE-bench Pro and AA-partial scoring for AutomationBench v1.0.6. GDPval-AA v2.1 uses its own scale. Settings vary across models.

<details>
<summary><strong>LLaDA3.0-Air-Preview scores in text form</strong></summary>

| Workload | Benchmark | Score |
| --- | --- | ---: |
| General | LiveCodeBench v6 | 79.52 |
| General | GPQA Diamond | 86.11 |
| General | AIME 2026 | 93.33 |
| General | OlympiadBench | 87.41 |
| General | Multi-IF | 81.32 |
| General | HLE (text only) | 27.34 |
| General | AA-LCR 1.1 | 78.40 |
| General | SciCode | 50.35 |
| Agentic | Terminal-Bench 2.1 | 73.03 |
| Agentic | SWE-bench Pro | 51.98 |
| Agentic | TAU3-Banking | 47.84 |
| Agentic | AutomationBench v1.0.6 | 68.76 |
| Agentic | BrowseComp | 82.57 |
| Agentic | BFCL v4 | 71.81 |
| Vision-language | MMMU-Pro Vision | 75.66 |
| Vision-language | MMSearch | 79.33 |
| Vision-language | CharXiv-RQ | 83.60 |
| Vision-language | OmniDocBench 1.5 | 90.82 |
| Vision-language | GDPval-AA v2.1 | 1496.90 |

</details>

### Self-Spec speedups

We compared Self-Spec with AR decoding on the same BF16 model (1×) across samples from 16 benchmarks. Agentic results average speedups over model steps. Tool latency also affects total task time.

| Workload | Benchmarks | Decoding | End to end |
| --- | ---: | ---: | ---: |
| General | 6 | 3.38× | **3.27×** |
| Agentic | 6 | 3.35× | **2.44×** |
| Vision-language | 4 | 2.65× | **2.58×** |

<details>
<summary><strong>Speedups by benchmark</strong></summary>

| Workload | Benchmark | Decoding | End to end |
| --- | --- | ---: | ---: |
| General | KOR-Bench | 3.42× | 3.25× |
| General | AIME 2026 | 3.84× | 3.78× |
| General | OlympiadBench | 3.90× | 3.86× |
| General | HLE (text only) | 2.63× | 2.61× |
| General | IFBench | 3.60× | 3.27× |
| General | SciCode | 3.06× | 3.03× |
| Agentic | Terminal-Bench 2.1 | 2.61× | 2.41× |
| Agentic | SWE-bench Pro | 3.67× | 2.32× |
| Agentic | TAU3-Banking | 3.54× | 2.24× |
| Agentic | AutomationBench v1.5 | 3.94× | 3.13× |
| Agentic | BrowseComp | 3.02× | 2.35× |
| Agentic | BFCL v4 | 3.34× | 2.18× |
| Vision-language | MMMU-Pro Vision | 2.50× | 2.45× |
| Vision-language | BabyVision | 2.48× | 2.45× |
| Vision-language | CharXiv-RQ | 2.53× | 2.38× |
| Vision-language | OmniDocBench 1.5 | 3.17× | 3.09× |

We used AutomationBench v1.5 for timing and v1.0.6 for quality. In a separate single-request test on six math and coding benchmarks, end-to-end speedups ranged from 2.29× (LiveCodeBench v6) to 4.05× (MATH-500).

</details>

## Quick start

### Serve LLaDA3.0-Air-Preview with SGLang

Use the [`asahi/llada3_moe` branch of SGLang](https://github.com/AsaHIXx/sglang/tree/asahi/llada3_moe) on Linux with four GPUs that support BF16 and FlashAttention-3.

Set `REPO_ID` to this model’s Hugging Face ID and [download the full snapshot](https://huggingface.co/docs/huggingface_hub/guides/download#download-from-the-cli) (about 233 GiB). If you already have it, set `MODEL` to its local directory and skip the download.

```bash
MODEL="$PWD/LLaDA3.0-Air-Preview"
hf download "$REPO_ID" --local-dir "$MODEL"
```

Start the server in the same shell. The [SGLang preset](https://github.com/AsaHIXx/sglang/blob/d3506c46fcf6362205f06a840058de0072a613b7/examples/llada3/README.md) loads the bundled vision encoder and correction head. It runs Self-Spec with four-way tensor parallelism and one active request.

```bash
python -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name llada3 \
  --tp-size 4 \
  --attention-backend fa3 \
  --max-running-requests 1 \
  --llada3-fast self-spec \
  --host 127.0.0.1 \
  --port 30000
```

<details id="try-a-vision-request">
<summary><strong>Try a vision request</strong></summary>

**How much more data could a lunar orbiter send with one extra watt-hour?** Pick three consecutive slots with a total energy budget of 12 Wh, then try 13 Wh. The fastest slot falls in a blackout.

![Simulated lunar downlink chart with eight ten-minute slots, data rates, energy costs, and a blackout in slot D.](./assets/downlink.png)

**Send the chart and question with Python 3**

Once the server is ready, open a second terminal in the **downloaded snapshot directory**. The example uses only the Python standard library.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

image = base64.b64encode(Path("assets/downlink.png").read_bytes()).decode("ascii")
prompt = (
    "Our lunar orbiter has one chance to downlink science data. "
    "Pick exactly three consecutive 10-minute slots. A blackout invalidates "
    "the entire window, and the transmitter can spend at most 12 Wh. "
    "Rates stay constant within each slot. Which window returns the most data? "
    "Would one extra Wh change your choice? Use 1 GB = 1,000 MB. "
    "For each budget, give the slot letters, energy used and GB returned. "
    "State the gain in GB. Keep the answer under 65 words."
)
content = [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
    {"type": "text", "text": prompt},
]
payload = {
    "model": "llada3",
    "messages": [{"role": "user", "content": content}],
    "temperature": 0.6,
    "top_k": 20,
    "top_p": 0.95,
    "max_completion_tokens": 4096,
    "stream": False,
}
request = Request(
    "http://127.0.0.1:30000/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request) as response:
    result = json.load(response)
print(result["choices"][0]["message"]["content"])
```

**Check the answer**

| Budget | Best slots | Energy used | Data returned |
| --- | --- | ---: | ---: |
| 12 Wh | F–H | 11 Wh | 15 GB |
| 13 Wh | E–G | 13 Wh | 18 GB |

The extra watt-hour makes E–G feasible. Replacing H with E adds 5 MB/s for 600 seconds, a gain of **3 GB**. Every window containing D is invalid.

</details>

<details>
<summary><strong>Inference options</strong></summary>

The chat template enables thinking by default. The chart example uses `temperature=0.6`.

| Option | Set in | Parameters or flags |
| --- | --- | --- |
| Thinking (recommended) | Request | `temperature=1.0`, `top_p=0.95`, `top_k=20` |
| Greedy decoding | Request | `temperature=0` or `top_k=1` |
| Text only | Server | `--disable-llada3-vision` |
| AR or standalone BD | Server | `--llada3-fast ar` or `--llada3-fast bd` |

With one active request, Self-Spec uses the correction head when `temperature > 0` and `top_k=20`. Greedy decoding, AR and standalone BD bypass it.

When available, `usage.tpf` reports generated tokens per forward pass, counting both drafting and verification.

</details>

<details>
<summary><strong>Optional 1M context with YaRN</strong></summary>

LLaDA3.0-Air-Preview supports 262,144 tokens natively. The default command serves up to 73,728 tokens with YaRN off. To enable 4× YaRN and keep image input available, restart the server with the following command.

```bash
python -m sglang.launch_server \
  --model-path "$MODEL" \
  --served-model-name llada3 \
  --tp-size 4 \
  --attention-backend fa3 \
  --max-running-requests 1 \
  --llada3-fast self-spec \
  --host 127.0.0.1 \
  --port 30000 \
  --context-length 1048576 \
  --json-model-override-args '{
    "max_position_embeddings": 1048576,
    "rope_scaling": {
      "rope_type": "yarn",
      "factor": 4.0,
      "original_max_position_embeddings": 262144,
      "rope_theta": 6000000
    }
  }'
```

The 1,048,576-token limit covers input and output combined. Check your KV cache capacity before serving long prompts.

We verified the short [chart example](#try-a-vision-request) with this setting. This SGLang version uses [native rotary frequencies for prefill chunks containing the image](https://github.com/AsaHIXx/sglang/blob/d3506c46fcf6362205f06a840058de0072a613b7/python/sglang/srt/models/llada3_image.py#L89-L99). Multimodal accuracy near 1M tokens remains unverified.

</details>

## Limitations

- Double-check small labels, units and calculations in visual tasks.
- Applications execute tool calls. Validate arguments, limit permissions and require approval for consequential actions.
- Speedups vary with workload, hardware and serving settings. We measured speed and quality separately.

## Citation

```bibtex
@misc{llada30airpreview2026,
  title  = {{LLaDA3.0-Air-Preview}},
  url    = {https://www.inclusion-ai.org/LLaDA3.0/},
  author = {{Ant Group InclusionAI Team}},
  month  = {Dec},
  year   = {2026}
}
```

## License

The model weights are released under the [MIT License](LICENSE). See [third-party notices](NOTICE.md) for the base model and the licenses of the accompanying code.
