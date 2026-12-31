---
license: apache-2.0
library_name: transformers
tags:
- minicpm-o
- minicpm-v
- multimodal
- full-duplex
- omni-agent
language:
- en
- zh
pipeline_tag: any-to-any
---

<p align="center">
  <a href="https://github.com/OpenBMB/MiniCPM-o"><img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-OCR/main/assets/minicpm-ocr/minicpm-logo.jpg" width="300" alt="面壁小钢炮 · MiniCPM"></a>
</p>

<h1 align="center" id="minicpm-o-55">MiniCPM-o 5.5</h1>

<p align="center"><strong>See, listen, and speak while thinking and acting</strong></p>

<p align="center">
  <strong>Try It Live</strong> &nbsp; <a href="https://platform.modelbest.ai/playground/duplex">Global</a> / <a href="https://platform.modelbest.cn/playground/duplex">CN</a>
  &emsp;·&emsp;
  <strong>API Guide</strong> &nbsp; <a href="https://platform.modelbest.ai/console/docs/api/o5_5">Global</a> / <a href="https://platform.modelbest.cn/console/docs/api/o5_5">CN</a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp; <a href="#examples">Examples</a> &nbsp;·&nbsp; <a href="#model-weights">Model Weights</a> &nbsp;·&nbsp; <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp; <a href="https://github.com/OpenBMB/MiniCPM-o">GitHub</a> &nbsp;·&nbsp; <a href="https://openbmb.cn/en/model/minicpm-o-5-5">Blog</a> &ensp;|&ensp; <a href="https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/main/README_zh.md">中文</a>
</p>

MiniCPM-o 5.5 is the world's first **native full-duplex omni-modal agent model**. Built on a **35B-A3B MoE** architecture, it extends real-time full-duplex interaction from conversation to autonomous tool use, continuously processing live video and audio streams while concurrently speaking, reasoning, and executing actions.

## Highlights

- **🛠️ Native full-duplex omni-modal tool calling:** Extending Omni-Flow into **OmniAgent-Flow**, MiniCPM-o 5.5 uses time-division multiplexing (TDM) to interleave continuous video and audio perception, speech generation, variable-length reasoning, and tool execution on a unified timeline. The model continues perceiving the scene and conversing while tools execute, dynamically adapting to user barge-in and intent shifts in real time.

- **🏆 Open-source full-duplex omni-modal SOTA:** MiniCPM-o 5.5 achieves **SOTA among omni-modal models under 100B parameters**, scoring **76.6** on **Omni-StreamingEval**, **86.4** on **FDB v1.5**, and **60.0** on **FDB v3**, surpassing **Doubao-Seed-Realtime-1.0** (61.5), **GPT-Live-1** (80.1), and **Gemini 4 Live** (59.0), respectively. It delivers the strongest sub-100B audio and omni-modal understanding without trade-offs, preserving strong general vision-language and reasoning performance.

- **🧩 Customizable full-duplex interaction:** **[DuFlex](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/DuFlex_en.md)** is a native full-duplex interaction paradigm that makes the model's real-time perception, turn-taking, and action policies directly steerable through lightweight harness design. By configuring multimodal context streams, behavioral prompts, and tool schemas without external state-machine scaffolding, developers can specify what the model monitors, when it speaks proactively or acts silently, and whether outputs render as speech or structured UI.

- **🖥️ Parallel foreground–background agent execution:** **[CPM-o Desktop](https://github.com/OpenBMB/CPM-o-Desktop)** decouples low-latency foreground duplex interaction from asynchronous, long-horizon background execution, integrating external coding and working agents such as **Codex** and **Claude Code**. Through **AgentBus** and shared memory, MiniCPM-o 5.5 dispatches, updates, and cancels background tasks without blocking live conversation.

- **⚡ Low-latency on-device MoE inference:** **Lookahead Expert Scheduling 2.0 (LES 2.0)** extends cross-layer lookahead expert scheduling from decoding to the prefill stage. Combined with on-device memory and quantization optimizations, it reduces memory footprint by **82%** (**42.4 → 7.58 GiB**) and P95 frame-level decision latency from **2.28 s to 0.88 s**, enabling real-time local full-duplex interaction on **M4 iPad**.

- **🔌 Broad hardware and serving ecosystem:** Day-0 hardware adaptations cover **Huawei Ascend, Intel, MetaX, and Houmo AI**, with broader multi-chip support via **FlagOS (FlagRelease)** and ready-to-run inference across **vLLM, vLLM-Omni, SGLang-Omni, llama.cpp, and llama.cpp-omni**.

## Evaluation

We evaluate MiniCPM-o 5.5 along two dimensions: full-duplex interaction and foundational capabilities across modalities.

### Full-Duplex Interaction and Agent Capabilities

<p align="center">
  <a href="https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/duplex_radar.png">
    <img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/duplex_radar.png" width="80%" alt="MiniCPM-o 5.5 · Full-duplex benchmark radar chart" />
  </a>
</p>

### Foundational Capabilities across Modalities

<p align="center">
  <a href="https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_radar.png">
    <img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_radar.png" width="80%" alt="MiniCPM-o 5.5 · Simplex benchmark radar chart" />
  </a>
</p>

<details>
<summary><strong>Vision-Language Understanding</strong></summary>

[![MiniCPM-o 5.5 · Simplex benchmark table 1](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_table_1.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_table_1.png)

</details>

<details>
<summary><strong>Language Capabilities</strong></summary>

[![MiniCPM-o 5.5 · Simplex benchmark table 2](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_table_2.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_table_2.png)

</details>

<details>
<summary><strong>Omni-Modal Understanding</strong></summary>

[![MiniCPM-o 5.5 · Simplex benchmark table 3](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_table_3.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_table_3.png)

</details>

<details>
<summary><strong>Audio Understanding and Speech Generation</strong></summary>

[![MiniCPM-o 5.5 · Audio understanding and speech generation benchmark table](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_table_4.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_table_4.png)

</details>

## Examples

<p align="center">
  <a href="https://youtu.be/VZRT1rIzvOo"><img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/video_cover.png" alt="MiniCPM-o 5.5 demo video cover" width="800"></a>
</p>

## Model Weights

<div style="max-width:100%;overflow-x:auto">
<table style="display:table;width:100%;max-width:840px">
  <thead>
    <tr>
      <th align="left">Model</th>
      <th align="left">Format</th>
      <th align="left">🤗 Hugging Face</th>
      <th align="left"><img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/modelscope_logo.png" alt="" width="30" height="16" style="display:inline-block;vertical-align:middle;margin:0"> ModelScope</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="5" align="center" valign="middle" style="vertical-align:middle"><strong>MiniCPM-o 5.5</strong></td>
      <td><strong>BF16</strong></td>
      <td><a href="https://huggingface.co/openbmb/MiniCPM-o-5_5">MiniCPM-o-5_5</a></td>
      <td><a href="https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5">MiniCPM-o-5_5</a></td>
    </tr>
    <tr>
      <td><strong>GGUF</strong></td>
      <td><a href="https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf">MiniCPM-o-5_5-gguf</a></td>
      <td><a href="https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-gguf">MiniCPM-o-5_5-gguf</a></td>
    </tr>
    <tr>
      <td><strong>GPTQ</strong></td>
      <td><a href="https://huggingface.co/openbmb/MiniCPM-o-5_5-GPTQ">MiniCPM-o-5_5-GPTQ</a></td>
      <td><a href="https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-GPTQ">MiniCPM-o-5_5-GPTQ</a></td>
    </tr>
    <tr>
      <td><strong>AWQ</strong></td>
      <td><a href="https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ">MiniCPM-o-5_5-AWQ</a></td>
      <td><a href="https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-AWQ">MiniCPM-o-5_5-AWQ</a></td>
    </tr>
    <tr>
      <td><strong>INT4</strong></td>
      <td><a href="https://huggingface.co/openbmb/MiniCPM-o-5_5-int4">MiniCPM-o-5_5-int4</a></td>
      <td><a href="https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-int4">MiniCPM-o-5_5-int4</a></td>
    </tr>
    <tr>
      <td rowspan="2" align="center" valign="middle" style="vertical-align:middle"><strong>DSpark (VL Only)</strong></td>
      <td><strong>BF16</strong></td>
      <td><a href="https://huggingface.co/openbmb/MiniCPM-o-5_5-VL-only-DSpark">MiniCPM-o-5_5-VL-only-DSpark</a></td>
      <td><a href="https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-VL-only-DSpark">MiniCPM-o-5_5-VL-only-DSpark</a></td>
    </tr>
    <tr>
      <td><strong>GGUF</strong></td>
      <td><a href="https://huggingface.co/openbmb/MiniCPM-o-5_5-VL-only-DSpark-gguf">MiniCPM-o-5_5-VL-only-DSpark-gguf</a></td>
      <td><a href="https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-VL-only-DSpark-gguf">MiniCPM-o-5_5-VL-only-DSpark-gguf</a></td>
    </tr>
  </tbody>
</table>
</div>

**DSpark** is an optional draft model for speculative decoding with MiniCPM-o 5.5. It supports text and vision only. Duplex mode is unsupported.

## Quick Start

| Task | Get Started |
| --- | --- |
| [Inference with Transformers](#inference-with-transformers) | [Install Dependencies](#dependency-installation) → [Initialize the Model](#model-initialization) → [Choose an Interaction Mode](#interaction-modes) → **[Full-Duplex with Tool Calling](#full-duplex-with-tool-calling)** |
| Web Demo | Run [MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) with the MiniCPM-o 5.5 API. Try full-duplex conversations with live camera video, screen sharing, and custom tools. |
| Server Deployment | [Realtime Server](#realtime-server) (simple Python server) · [vLLM-Omni](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/vllm.md) · [SGLang-Omni](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/minicpm_o_5_5.md) |
| On-Device Inference | [llama.cpp-omni](https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md) with [GGUF Weights](#model-weights) |

## Realtime Server

Use this simple Python server to test full-duplex conversations and tool calling over WebSocket.

<details>
<summary>Click to View the Realtime Server-Client Example</summary>

Install `minicpmo-utils[all]` first. The `minicpmo-serve` command starts a FastAPI server with HTTP endpoints, WebSocket sessions, and a worker-compatible `/backend` channel. The example sets `fc_duplex: true` to enable function calling (FC).

### Start the Server

```bash
minicpmo-serve --model-path openbmb/MiniCPM-o-5_5 --host 0.0.0.0 --port 8000 --device cuda --dtype bfloat16 --api-key secret
```

`python -m minicpmo.serve` is equivalent. Every flag also has an environment
variable (`--model-path` / `MINICPMO_MODEL_PATH` is required):


| Flag                                                | Env                                             | Default                                                                     |
| --------------------------------------------------- | ----------------------------------------------- | --------------------------------------------------------------------------- |
| `--model-path`                                      | `MINICPMO_MODEL_PATH`                           | required                                                                    |
| `--model-name`                                      | `MINICPMO_MODEL_NAME`                           | `minicpm-o5-5-realtime`                                                     |
| `--host` / `--port`                                 | `MINICPMO_HOST` / `MINICPMO_PORT`               | `0.0.0.0` / `8000`                                                          |
| `--device`                                          | `MINICPMO_DEVICE`                               | `auto` (`cuda`/`mps`/`cpu`)                                                 |
| `--dtype`                                           | `MINICPMO_DTYPE`                                | `bfloat16`                                                                  |
| `--attn-implementation`                             | `MINICPMO_ATTN_IMPLEMENTATION`                  | `sdpa`                                                                      |
| `--api-key`                                         | `MINICPMO_API_KEY`                              | unset (no auth on `/v1/realtime`)                                           |
| `--enable-accel` / `--accel-json`                   | `MINICPMO_ENABLE_ACCEL` / `MINICPMO_ACCEL_ARGS` | off; `--accel-json` is a JSON object passed as `model.enable_accel(**args)` |
| `--no-preload`                                      | `MINICPMO_NO_PRELOAD=1`                         | preload on startup                                                          |
| `--max-active-sessions`                             | —                                               | `1` (extra sessions get `worker_busy`)                                      |
| `--max-session-seconds`                             | —                                               | `900`                                                                       |
| `--init-timeout-seconds`                            | —                                               | `30`                                                                        |
| `--temp-dir`                                        | `MINICPMO_TEMP_DIR`                             | unset                                                                       |
| `--ref-audio` / `--ref-audio-zh` / `--ref-audio-en` | `MINICPMO_REF_AUDIO(_ZH/_EN)`                   | model `assets/`                                                             |
| `--log-level`                                       | —                                               | `info`                                                                      |




### Endpoints


| Method | Path                           | Purpose                                                                                      |
| ------ | ------------------------------ | -------------------------------------------------------------------------------------------- |
| `GET`  | `/health`                      | `status` (`ok`/`degraded`), `loaded`, `load_error`, `active_sessions`, `max_active_sessions` |
| `GET`  | `/v1/info`                     | model name/path, session defaults, endpoint list                                             |
| `WS`   | `/v1/realtime`                 | public realtime session (needs `?model=...`)                                                 |
| `WS`   | `/backend`                     | full-duplex worker channel (same messages, adds `server_send_ts`)                            |
| `POST` | `/sessions/{session_id}/close` | close an active session (`404` if unknown)                                                   |




### Realtime Handshake

Connect with query parameters and the realtime subprotocol:

- `model` (required), `mode` (`audio` | `omni`, default `omni`),
`ref_audio_lang` (`zh` | `en`, default `zh`).
- Optional `--api-key` is accepted as `Authorization: Bearer <key>`, `?api_key=`,
or subprotocol `map-api-key.<key>`.
- Offer subprotocol `map.realtime`.
- On connect the server first sends `{"type": "session.queue_done"}`.
- When the session slot is full it sends an `error` event with
`error.code = worker_busy` and closes with `1013`; no `session.init` within
`--init-timeout-seconds` sends `init_timeout` and closes with `1008`.

The first client message must be `session.init`:

```json
{"type": "session.init", "payload": {
  "fc_duplex": true,
  "generate_audio": true,
  "tts_prompt_audio": "<base64 WAV, 16 kHz mono>",
  "system": {"segments": [{"kind": "text", "text": "You are a helpful assistant."}]},
  "tools": []
}}
```

`/v1/realtime` does not accept server file paths (`tts_prompt_audio_path`, `ref_audio_path`); send base64. When `fc_duplex` and `generate_audio` are both true, `tts_prompt_audio` (base64 WAV) or an audio segment in `system.segments` is required, otherwise `invalid_request`; `generate_audio: false` needs neither. A successful init returns `session.created` with `session_id`, `mode`, `model`, `session_config` and `system_prefill`. `session.init` also accepts `system_prompt` (or `instructions`) when `system` is absent, `max_spoken_tokens`, `decode_mode`, `decoding_policy`, `tts_pad_protocol`, `ref_audio_base64` and the non-spoken budgets; defaults are `max_spoken_tokens=24` (FC) / `20` (no-FC), `decode_mode=greedy`, `decoding_policy=raise_protocol_error`, `tts_pad_protocol=revised`, budgets `45` / `25`.

Input units use `input.append`:

```json
{"type": "input.append", "input": {
  "input_id": "u1",
  "audio_base64": "<1 s, 16 kHz, 16000 samples: WAV or raw float32 base64>",
  "video_frames": ["<PNG base64>"]
}}
```

In FC mode `audio_base64` is required; `mode=omni` requires exactly one video frame per unit and `mode=audio` rejects frames. In no-FC mode at least one of audio, frames or text is required.

Tool results are sent as `input.tool_result` (with `tool_call_id` and `content`), or streamed with `input.tool_result.delta` / `input.tool_result.done`; standalone events use `input.standalone_event`. Close with `{"type": "session.close"}` (server sends `session.closed`, reason `client_closed`).

Realtime events are `response.output.delta` (`kind`: `listen`/`text`/`audio`, audio is base64 little-endian float32 at `sample_rate`, default 24000), or FC events `response.unit.started`, `response.think.begin/delta/end`, `response.tool_call.begin/delta/done`, `response.spoken.delta/end`, `response.non_spoken.end`, `response.unit.committed` and `session.closed`.

### Minimal WebSocket Client

FC duplex, tools on, no video (same flow as Scenario 2): each `input.append` is one 1 s unit, the server emits `response.unit.started` ... `response.unit.committed`, a tool call is answered with `input.tool_result`, and the unit loop stops at `session.close`.

```python
import asyncio, base64, json
import websockets

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

async def main(ref_wav, pcm_units):
    url = "ws://127.0.0.1:8000/v1/realtime?model=minicpm-o5-5-realtime&mode=audio"
    tts_prompt_audio = base64.b64encode(open(ref_wav, "rb").read()).decode()  # whole WAV file
    async with websockets.connect(
        url, subprotocols=["map.realtime"], max_size=None
    ) as ws:
        print(json.loads(await ws.recv()))  # session.queue_done
        await ws.send(json.dumps({
            "type": "session.init",
            "payload": {
                "fc_duplex": True,
                "generate_audio": True,
                "tts_prompt_audio": tts_prompt_audio,  # base64 WAV, 16 kHz mono
                "system_prompt": "You are operating in duplex Agent mode.",
                "tools": TOOLS,
            },
        }))
        print(json.loads(await ws.recv()))  # session.created

        for unit_index, pcm in enumerate(pcm_units):
            await ws.send(json.dumps({
                "type": "input.append",
                "input": {
                    "input_id": f"u{unit_index}",
                    "audio_base64": base64.b64encode(pcm).decode(),
                },
            }))
            while True:  # events of this unit
                event = json.loads(await ws.recv())
                print(event["type"], event.get("kind"), event.get("text"))
                if event["type"] == "response.tool_call.done":
                    await ws.send(json.dumps({
                        "type": "input.tool_result",
                        "tool_call_id": event["tool_call_id"],
                        "content": json.dumps({"weather": "Sunny, 24C"}),
                    }))
                if event["type"] == "response.unit.committed":
                    break

        await ws.send(json.dumps({"type": "session.close"}))
        while True:  # drain pending events until session.closed
            event = json.loads(await ws.recv())
            print(event["type"], event.get("reason"))
            if event["type"] == "session.closed":
                break

# ref_wav: 16 kHz mono WAV, e.g. assets/ref_audio_zh.wav;
# pcm_units: one 1 s unit per item, raw 16 kHz mono float32 little-endian (16000 samples)
asyncio.run(main("assets/ref_audio_zh.wav", pcm_units))
```

`response.unit.started` carries `tool_events` / `standalone_events` echoed for this unit; `response.think.*` and `response.tool_call.*` cover non-spoken output; `response.spoken.delta` has `steps` and `audio` (base64 float32 at `sample_rate`, 24000); `response.spoken.end` has `reason` (`listen`/`turn_eos`/`tts_pad`/`slot_eos`/`slot_end`) and `full_text`.

</details>

## Inference with Transformers

The examples use NVIDIA GPUs and `transformers>=5.27.0` (tested with Python 3.12). Run examples that use `assets/` from the model repository root with the sample files downloaded.

### Dependency Installation

<details>
<summary>Click to Show Dependency Installation</summary>

- Without TTS or streaming inference:
```bash
pip install "transformers>=5.27.0" accelerate torch torchaudio "minicpmo-utils>=2.0.5"
```

- With TTS, streaming inference, or single-GPU acceleration (`minicpmo.accel`), or serve:
```bash
pip install "transformers>=5.27.0" accelerate torch torchaudio "minicpmo-utils[all]>=2.0.5"
```

- Optional kernel acceleration for the Gated DeltaNet (GDN) layers of the LLM (`causal_conv1d` for the conv path, `flash-linear-attention` / `fla` for the gated delta rule):
```bash
pip install causal-conv1d flash-linear-attention
```

`transformers` picks them up automatically and otherwise falls back to the PyTorch reference implementation. `flash-linear-attention` pulls in `fla-core`. CUDA kernels require a matching `nvcc`/CUDA toolkit at build time.


**Note:** FFmpeg is required for video frame extraction (`get_video_frame_audio_segments` with `use_ffmpeg=True`) and video generation (`generate_duplex_video`). For more information, visit the [official FFmpeg website](https://www.ffmpeg.org/).

  **macOS (Homebrew):**

  ```bash
  brew install ffmpeg
  ```

  **Ubuntu/Debian:**

  ```bash
  sudo apt update && sudo apt install ffmpeg
  # Optional: CJK fonts for rendering Chinese subtitles in generate_duplex_video
  sudo apt install -y fontconfig fonts-wqy-microhei
  ```

</details>

### Model Initialization

<details>
<summary>Click to Show Model Initialization</summary>

```python
import torch
from transformers import AutoModel, AutoProcessor

model_path = "openbmb/MiniCPM-o-5_5"

# Load omni model (default: init_vision=True, init_audio=True, init_tts=True)
# For vision-only: set init_audio=False and init_tts=False
# For audio-only: set init_vision=False
model = AutoModel.from_pretrained(model_path, trust_remote_code=True, attn_implementation="sdpa", dtype=torch.bfloat16, init_vision=True, init_audio=True, init_tts=True)
model.eval().cuda()

# Optional: attach processor once to avoid reloading on first chat()/streaming call
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
model.prepare_processor(processor=processor)

# Initialize TTS vocoder (Token2wav) for audio output
model.init_tts()

# Switch to full-duplex mode and back to simplex
duplex_model = model.as_duplex()
model = duplex_model.as_simplex(reset_session=True)

# Switch to FC full-duplex mode (slot protocol with tool calling) and back to simplex
model = model.as_fc_duplex(generate_audio=True)
model = model.as_simplex(reset_session=True)
```

</details>

### Interaction Modes

The model starts in **half-duplex** mode and waits for the user to finish speaking before replying. In **full-duplex** mode, it keeps listening while it speaks. Both modes support speech-only and omni (audio and video) conversations.

| Interaction Mode | How to Switch Modes | When to Use It |
| --- | --- | --- |
| [Full-Duplex with Tool Calling](#full-duplex-with-tool-calling) | `model = model.as_fc_duplex()` | The agent needs to call tools while the conversation continues. |
| [Full-Duplex without Tool Calling](#full-duplex-without-tool-calling) | `model = model.as_duplex()` | The model should keep listening while speaking, without calling tools. |
| [Half-Duplex](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#half-duplex) | `model = model.as_simplex(reset_session=True)` | The user and model take turns, even when the model streams its reply. |

Use `as_simplex()` only when switching back from either full-duplex mode.

#### **Full-Duplex with Tool Calling**

`FcDuplex` can reason and call tools during a live conversation. Each one-second unit runs `streaming_prefill` → `streaming_spoken_generate` → `streaming_non_spoken_generate` (zero or more times) → `finalize_unit`. See `fc_protocol.py` for the protocol types.

<details>
<summary>Common Setup for Scenarios 2 and 3</summary>

Define the weather tool for both scenarios. For Scenario 2, replace `audio_units` with one-second chunks of 16 kHz mono audio in `float32` format. Scenario 3 uses `input_mode="omni"` and reads synchronized audio and video frames from the same file.

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]

audio_units = [...]  # list of 1s 16kHz float32 mono arrays
```

</details>

<details>
<summary>Scenario 1 · OmniLiveAct with Streaming Tool Calls</summary>

A streaming case from OmniLiveAct: one instruction in the audio stream, two visual triggers, a `count` tool and two distractors. `assets/example_case/` ships `data/case.json` (system prompt, tools, expected actions), `data/audio_16k.wav`, `data/frames/` (30 frames at 1 fps) and `example_usage.py` (loaders + a deterministic `LocalToolWorld` sandbox). Set `model_path` to the local directory containing `assets/example_case/`. This example uses its own tools from `case.json`.

```python
import json
import sys
from pathlib import Path

example_dir = str(Path(model_path) / "assets" / "example_case")
sys.path.insert(0, example_dir)
from example_usage import (
    load_case, load_audio_16k, load_frames,
    audio_unit_count, iter_audio_units, frame_for_unit, LocalToolWorld,
)

case = load_case(Path(example_dir), {})
audio, frames = load_audio_16k(case.audio_path), load_frames(case.frames_dir)
sr, unit_sec, drain_units = 16000, 1.0, 5
total_units = audio_unit_count(len(audio) / sr, unit_sec) + drain_units

fc = model.as_fc_duplex(generate_audio=False, decode_mode="greedy")
fc.prepare(
    prefix=case.system_prompt,
    tools=case.tools,
    generate_audio=False,
    input_mode="omni",
)
world = LocalToolWorld()
world.set_case(case)

pending = None
for unit_idx, pcm in enumerate(iter_audio_units(audio, int(sr * unit_sec), total_units)):
    fc.streaming_prefill(
        audio_waveform=pcm,
        frame_list=[frame_for_unit(frames, unit_idx)],
        sample_rate=sr,
        tool_responses=pending,
    )
    pending = None
    spoken = fc.streaming_spoken_generate(
        max_tokens=64,
        decode_mode="greedy",
        tts_pad_protocol="revised",
        decoding_policy="constrained_decoding",
    )
    if not spoken["is_listen"] and spoken["text"]:
        print(f"[{unit_idx}] speak>", spoken["text"])
    non_spoken = fc.streaming_non_spoken_generate(
        max_tokens=45 if spoken["is_listen"] else 25,
        decode_mode="greedy",
        decoding_policy="constrained_decoding",
    )
    if not non_spoken["terminated"]:
        fc.streaming_non_spoken_generate(close_reason="budget_reached")
    spans = non_spoken["closed_spans"] + fc.finalize_unit()["closed_spans"]

    calls = {}
    for span in spans:
        if span["type"] == "tool_call" and not span["tool_call"]["error"]:
            c = span["tool_call"]
            calls.setdefault((c["name"], json.dumps(c["arguments"], sort_keys=True)), c)
    pending = []
    for (name, _), call in calls.items():
        result = world.execute(name, call["arguments"], unit_time_sec=unit_idx * unit_sec)
        print(f"[{unit_idx}] tool> {name}({call['arguments']}) -> {result.get('text')}")
        pending.append({"call_id": f"call_{len(pending)}", "content": result.get("text")})
    pending = pending or None

fc.cleanup()
model = fc.as_simplex(reset_session=True)
```

`example_usage.py` also has an oracle mode that runs without a model (`python3 example_usage.py`); the loop above replaces that oracle block and keeps its loaders and `LocalToolWorld` unchanged. `LocalToolWorld.execute` returns `{"ok", "status", "tool", "result_id", "text", "matched_action_id"}`; `text` is the exact tool result the model expects back in `input_event_slot`.

</details>

<details>
<summary>Scenario 2 · Audio-Only Conversation</summary>

```python
fc = model.as_fc_duplex(generate_audio=True, decode_mode="greedy")
fc.prepare(
    language="zh",
    has_video=False,
    prefix=None, # set it as you want
    ref_audio="assets/ref_audio_zh.wav",  # ref audio path of system prompt
    task="You are operating in duplex Agent mode.",  # set it as you want to
    tools=tools,
    tts_prompt_audio_path="assets/ref_audio_zh.wav",
    generate_audio=True,
    input_mode="audio",  # 16kHz PCM only, no video frames
)

pending_tool_responses = None
call_idx = 0
for audio_unit in audio_units:
    fc.streaming_prefill(
        audio_waveform=audio_unit,
        sample_rate=16000,
        tool_responses=pending_tool_responses,
    )
    pending_tool_responses = None

    spoken = fc.streaming_spoken_generate(
        max_tokens=24,
        decode_mode="greedy",
        tts_pad_protocol="revised",            # "legacy" or "revised" (default) 
        decoding_policy="raise_protocol_error",  # or "constrained_decoding"
    )
    if not spoken["is_listen"] and spoken["text"]:
        print("speak>", spoken["text"])

    non_spoken = fc.streaming_non_spoken_generate(max_tokens=25, decode_mode="greedy")

    unit_info = fc.finalize_unit()
    tool_responses = []
    for span in unit_info.get("closed_spans", []):
        if span.get("type") == "tool_call":
            call_idx += 1
            call = span["tool_call"]  # {"wire", "name", "arguments", "error"}
            tool_responses.append(
                {"call_id": f"call_{call_idx}", "content": {"weather": "Sunny, 24C"}}
            )
    pending_tool_responses = tool_responses or None

fc.cleanup()
model = fc.as_simplex(reset_session=True)
```

</details>

<details>
<summary>Scenario 3 · Omni Conversation</summary>

```python
from minicpmo.utils import get_video_frame_audio_segments

video_path = "assets/omni_duplex1.mp4"
video_frames, audio_segments, _ = get_video_frame_audio_segments(video_path, stack_frames=1, use_ffmpeg=True, adjust_audio_length=True)

fc = model.as_fc_duplex(generate_audio=True, decode_mode="greedy")
fc.prepare(
    language="zh",
    has_video=True,
    prefix=None, # set it as you want
    ref_audio="assets/ref_audio_zh.wav",
    task="You are operating in duplex Agent mode.",  # set it as you want to
    tools=tools,
    tts_prompt_audio_path="assets/ref_audio_zh.wav",
    generate_audio=True,
    input_mode="omni",  # 16kHz PCM + exactly 1 video frame per unit
)

pending_tool_responses = None
call_idx = 0
for unit_idx in range(len(audio_segments)):
    fc.streaming_prefill(
        audio_waveform=audio_segments[unit_idx],
        frame_list=[video_frames[unit_idx]],
        sample_rate=16000,
        tool_responses=pending_tool_responses,
    )
    pending_tool_responses = None

    spoken = fc.streaming_spoken_generate(
        max_tokens=24,
        decode_mode="greedy",
        decoding_policy="raise_protocol_error",
    )
    if not spoken["is_listen"] and spoken["text"]:
        print("speak>", spoken["text"])

    non_spoken = fc.streaming_non_spoken_generate(max_tokens=25, decode_mode="greedy")

    unit_info = fc.finalize_unit()
    tool_responses = []
    for span in unit_info.get("closed_spans", []):
        if span.get("type") == "tool_call":
            call_idx += 1
            call = span["tool_call"]
            tool_responses.append(
                {"call_id": f"call_{call_idx}", "content": {"weather": "Sunny, 24C"}}
            )
    pending_tool_responses = tool_responses or None

fc.cleanup()
model = fc.as_simplex(reset_session=True)
```

</details>

#### Full-Duplex without Tool Calling

Use this mode for continuous audio or video conversations without tool calls or concurrent reasoning.

<details>
<summary><strong>Full-Duplex Video Example without Tool Calling</strong></summary>

```python
import librosa
import torch
from minicpmo.utils import generate_duplex_video, get_video_frame_audio_segments

model = model.as_duplex()

# Load video and reference audio
video_path = "assets/omni_duplex1.mp4"
ref_audio_path = "assets/ref_audio_zh.wav"
ref_audio, _ = librosa.load(ref_audio_path, sr=16000, mono=True)

# Extract video frames and audio segments
video_frames, audio_segments, stacked_frames = get_video_frame_audio_segments(video_path, stack_frames=1, use_ffmpeg=True, adjust_audio_length=True)

# Prepare duplex session with system prompt and voice reference
model.prepare(
    prefix_system_prompt="Streaming Omni Conversation.",
    ref_audio=ref_audio,
    prompt_wav_path=ref_audio_path,
)

results_log = []
timed_output_audio = []

# Process each 1-second unit in streaming fashion
for chunk_idx in range(len(audio_segments)):
    audio_chunk = audio_segments[chunk_idx] if chunk_idx < len(audio_segments) else None
    frame = video_frames[chunk_idx] if chunk_idx < len(video_frames) else None
    frame_list = []
    if frame is not None:
        frame_list.append(frame)
        if stacked_frames is not None and chunk_idx < len(stacked_frames) and stacked_frames[chunk_idx] is not None:
            frame_list.append(stacked_frames[chunk_idx])

    # Step 1: Streaming prefill
    model.streaming_prefill(
        audio_waveform=audio_chunk,
        frame_list=frame_list,
        max_slice_nums=1,  # Increase for HD mode (e.g., [2, 1] for stacked frames)
        batch_vision_feed=False,  # Set True for faster processing
    )

    # Step 2: Streaming generate (returns a dict per unit)
    result = model.streaming_generate(
        prompt_wav_path=ref_audio_path,
        max_new_speak_tokens_per_chunk=20,
        decode_mode="sampling",
    )

    if result["audio_waveform"] is not None:
        timed_output_audio.append((chunk_idx, result["audio_waveform"]))

    chunk_result = {
        "chunk_idx": chunk_idx,
        "is_listen": result["is_listen"],
        "text": result["text"],
        "end_of_turn": result["end_of_turn"],
        "current_time": result["current_time"],
        "audio_length": len(result["audio_waveform"]) if result["audio_waveform"] is not None else 0,
    }
    results_log.append(chunk_result)

    print("listen..." if result["is_listen"] else f"speak> {result['text']}")

# Generate output video with AI responses
# Install CJK fonts (fonts-noto-cjk or fonts-wqy-microhei) to render CJK subtitles correctly.
generate_duplex_video(
    video_path=video_path,
    output_video_path="duplex_output.mp4",
    results_log=results_log,
    timed_output_audio=timed_output_audio,
    output_sample_rate=24000,
)
```

- **Interruption / Session Stop:**
  ```python
  model.set_break_event()         # Interrupt the current speaking turn
  model.clear_break_event()

  model.set_session_stop()        # Stop the entire session (implies break)
  model.clear_session_stop()
  ```

- **Listen/Speak Decision Controls:** Pass per-call overrides to `streaming_generate(...)` or configure via environment variables (read on every `prepare()`):
  ```python
  result = model.streaming_generate(
      prompt_wav_path=ref_audio_path,
      ls_decision_mode="binary",
      speak_threshold=0.3,
  )
  ```

| Environment Variable | Default | Description |
|---|---|---|
| `MINICPMO_LS_DECISION_MODE` | `binary` | `binary` (renormalized over `{<\|listen\|>, <\|speak\|>}`) or `legacy` (full-vocab sampling) |
| `MINICPMO_LS_SPEAK_THRESHOLD` | `0.3` | Speak threshold in `(0, 1)` for `binary` mode |

</details>

### [More Transformers Examples](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md)

- **Half-Duplex Conversations** · [Omni](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#omni-conversation) · [Speech](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#speech-conversation)
- **Multimodal Tasks** · [Speech and Audio](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#speech-and-audio) · [Visual Understanding](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#visual-understanding)
- **Turn-Based Generation** · [Tool Calling, Streaming and Thinking](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#generation-options)
- **Performance** · [Acceleration and Multi-GPU Parallelism](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#inference-acceleration)

## License

The MiniCPM-o 5.5 model weights and code are released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Statement

MiniCPM-o 5.5 generates responses from patterns learned in multimodal training data. It has no personal opinions and makes no independent value judgments. Its outputs do not represent the views or positions of the developers.

The developers assume no liability for problems arising from the use of MiniCPM-o 5.5, including data security risks, adverse public reactions, or harm caused by misleading outputs, misuse, or redistribution of the model. See the [project statement](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/project_en.md#statement).

## Citation

If you use MiniCPM-o 5.5 in your research, please consider citing the following foundational work on full-duplex interaction and multimodal understanding in the MiniCPM-o and MiniCPM-V series.

```bibtex
@misc{cui2026minicpmo45realtimefullduplex,
  title={MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction},
  author={Junbo Cui and Bokai Xu and Chongyi Wang and Tianyu Yu and Weiyue Sun and Yingjing Xu and Tianran Wang and Zhihui He and Wenshuo Ma and Tianchi Cai and others},
  year={2026},
  url={https://arxiv.org/abs/2604.27393}
}

@proceedings{yu2025minicpmv45cookingefficient,
  title={MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipe},
  author={Tianyu Yu and Zefan Wang and Chongyi Wang and Fuwei Huang and Wenshuo Ma and Zhihui He and Tianchi Cai and Weize Chen and Yuxiang Huang and Yuanqian Zhao and others},
  year={2025},
  url={https://arxiv.org/abs/2509.18154},
}

@article{yao2024minicpm,
  title={MiniCPM-V: A GPT-4V Level MLLM on Your Phone},
  author={Yao, Yuan and Yu, Tianyu and Zhang, Ao and Wang, Chongyi and Cui, Junbo and Zhu, Hongji and Cai, Tianchi and Li, Haoyu and Zhao, Weilin and He, Zhihui and others},
  journal={arXiv preprint arXiv:2408.01800},
  year={2024},
  url={https://arxiv.org/abs/2408.01800}
}
```