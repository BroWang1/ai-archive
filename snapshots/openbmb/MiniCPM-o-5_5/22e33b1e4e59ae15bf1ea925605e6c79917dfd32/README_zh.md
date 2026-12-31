<p align="center">
  <a href="https://github.com/OpenBMB/MiniCPM-o/blob/main/README_zh.md"><img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-OCR/main/assets/minicpm-ocr/minicpm-logo.jpg" width="300" alt="面壁小钢炮 · MiniCPM"></a>
</p>

<h1 align="center" id="minicpm-o-55">MiniCPM-o 5.5</h1>

<p align="center"><strong>边看、边听、边说，同时思考和行动</strong></p>

<p align="center">
  <strong>在线体验</strong> &nbsp; <a href="https://platform.modelbest.ai/playground/duplex">Global</a> / <a href="https://platform.modelbest.cn/playground/duplex">CN</a>
  &emsp;·&emsp;
  <strong>API 指南</strong> &nbsp; <a href="https://platform.modelbest.ai/console/docs/api/o5_5">Global</a> / <a href="https://platform.modelbest.cn/console/docs/api/o5_5">CN</a>
</p>

<p align="center">
  <a href="#quick-start">快速开始</a> &nbsp;·&nbsp; <a href="#examples">示例</a> &nbsp;·&nbsp; <a href="#model-weights">模型权重</a> &nbsp;·&nbsp; <a href="#evaluation">性能评估</a> &nbsp;·&nbsp; <a href="https://github.com/OpenBMB/MiniCPM-o/blob/main/README_zh.md">GitHub</a> &nbsp;·&nbsp; <a href="https://openbmb.cn/model/minicpm-o-5-5">博客</a> &ensp;|&ensp; <a href="https://huggingface.co/openbmb/MiniCPM-o-5_5">English</a>
</p>

MiniCPM-o 5.5 是全球首个**原生全双工全模态智能体模型**。模型基于 **35B-A3B MoE** 架构，将实时全双工交互从对话推进至自主行动，在持续接收实时视频与音频流的同时，并行完成语音对话、思考推理与工具调用。

## 模型亮点

- **🛠️ 全双工全模态原生工具调用：** 我们将 Omni-Flow 扩展为 **OmniAgent-Flow**，基于时分复用（TDM）机制将连续音视频感知、语音生成与不定长的思考推理、工具调用统一在同一时间线上交错执行。工具运行期间模型仍能持续感知画面与语音交互，并实时响应用户的插话打断与意图变更。

- **🏆 开源全双工全模态 SOTA：** MiniCPM-o 5.5 在 **100B 参数以下全模态模型中取得 SOTA**，在全双工视听评测 **Omni-StreamingEval**、音频双工评测 **FDB v1.5** 与全双工智能体评测 **FDB v3** 上分别达到 **76.6**、**86.4** 和 **60.0** 分，超越 **Doubao-Seed-Realtime-1.0**（61.5）、**GPT-Live-1**（80.1）和 **Gemini 4 Live**（59.0）。模型在实现 100B 以下最强音频与全模态理解能力的同时，无损保持了通用图文理解与语言推理性能。

- **🧩 可定制的全双工交互：** **[DuFlex](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/DuFlex.md)** 是面向全双工模型的原生交互定制范式，使模型在连续视听流中的实时感知、话轮时机与行动策略可通过轻量级 Harness 直接调控。开发者无需搭建复杂的外部状态机或编排脚手架，只需配置多模态上下文流、行为准则提示词与工具接口，即可定义模型持续监测的画面信息、主动开口或静默执行的时机，以及以语音还是结构化 UI 呈现结果。

- **🖥️ 前后台并行的长程任务执行：** 全双工智能体运行时 **[CPM-o Desktop](https://github.com/OpenBMB/CPM-o-Desktop)** 将低延迟的前台实时全双工交互与后台异步长程执行解耦，支持接入 **Codex**、**Claude Code** 等外部智能体；通过 **AgentBus** 与共享记忆机制，MiniCPM-o 5.5 可在不阻塞实时对话的前提下派发、更新或取消后台任务。

- **⚡ 低延迟端侧 MoE 实时推理：** **Lookahead Expert Scheduling 2.0（LES 2.0）** 将跨层前瞻专家调度从解码阶段扩展至预填充阶段；结合端侧内存与量化布局优化，内存占用降低 **82%**（**42.4 → 7.58 GiB**），P95 帧级决策延迟从 **2.28 秒降至 0.88 秒**，在 **M4 iPad** 上实现本地实时全双工交互。

- **🔌 广泛的硬件与推理服务生态：** 已完成对<strong>华为昇腾、Intel、沐曦（MetaX）、后摩智能（Houmo AI）</strong>的 Day-0 硬件适配，通过 **FlagOS（FlagRelease）** 原生拓展更多芯片平台，并开箱支持 **vLLM、vLLM-Omni、SGLang-Omni、llama.cpp 和 llama.cpp-omni** 推理部署。

<a id="evaluation" name="evaluation"></a>

## 性能评估

我们从全双工交互能力和各模态基础能力两个维度对 MiniCPM-o 5.5 进行系统评估。

### 全双工全模态交互与智能体能力

<p align="center">
  <a href="https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/duplex_radar_zh.png"><img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/duplex_radar_zh.png" alt="MiniCPM-o 5.5 · 全双工评测雷达图" width="80%"></a>
</p>

<details>
<summary><strong>全双工视听、语音与智能体评测详情</strong></summary>

[![MiniCPM-o 5.5 · 全双工视听、语音与智能体评测对比](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/duplex_table_zh.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/duplex_table_zh.png)

</details>

### 各模态基础能力

<p align="center">
  <a href="https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_radar.png"><img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_radar.png" alt="MiniCPM-o 5.5 · 单工评测雷达图" width="80%"></a>
</p>

<details>
<summary><strong>图文理解</strong></summary>

[![MiniCPM-o 5.5 · 单工评测表 1](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_table_1.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_table_1.png)

</details>

<details>
<summary><strong>语言能力</strong></summary>

[![MiniCPM-o 5.5 · 单工评测表 2](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_table_2.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_table_2.png)

</details>

<details>
<summary><strong>全模态理解</strong></summary>

[![MiniCPM-o 5.5 · 单工评测表 3](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_table_3.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_table_3.png)

</details>

<details>
<summary><strong>音频理解与语音生成</strong></summary>

[![MiniCPM-o 5.5 · 音频理解与语音生成评测表](https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/simplex_table_4.png)](https://github.com/OpenBMB/MiniCPM-o/blob/main/assets/minicpmo5dot5/simplex_table_4.png)

</details>

<a id="examples" name="examples"></a>

## 示例

<p align="center">
  <a href="https://youtu.be/VZRT1rIzvOo"><img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/minicpmo5dot5/video_cover.png" alt="MiniCPM-o 5.5 演示视频封面" width="800"></a>
</p>

<a id="model-weights" name="model-weights"></a>

## 模型权重

<div style="max-width:100%;overflow-x:auto">
<table style="display:table;width:100%;max-width:840px">
  <thead>
    <tr>
      <th align="left">模型</th>
      <th align="left">权重版本</th>
      <th align="left">🤗 Hugging Face</th>
      <th align="left"><img src="https://raw.githubusercontent.com/OpenBMB/MiniCPM-o/main/assets/modelscope_logo.png" alt="" width="30" height="16" style="display:inline-block;vertical-align:middle;margin:0"> ModelScope</th>
    </tr>
  </thead>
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
      <td rowspan="2" align="center" valign="middle" style="vertical-align:middle"><strong>DSpark（仅图文）</strong></td>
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

**DSpark** 是可选的草稿模型，可通过投机解码加快 MiniCPM-o 5.5 的生成速度。它仅支持文本和图像输入，不支持双工模式。

<a id="quick-start" name="quick-start"></a>

## 快速开始

| 任务 | 操作指南 |
| --- | --- |
| [基于 Transformers 推理](#inference-with-transformers) | [安装依赖](#dependency-installation) → [初始化模型](#model-initialization) → [选择交互模式](#interaction-modes) → **[全双工工具调用](#full-duplex-with-tool-calling)** |
| 网页演示 | 使用 MiniCPM-o 5.5 API 运行 [MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo)，在全双工对话中共享摄像头画面或屏幕，并调用自定义工具。 |
| 服务部署 | [实时服务](#realtime-server)（简易 Python 服务） · [vLLM / vLLM-Omni](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/vllm_zh.md) · [SGLang-Omni](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/minicpm_o_5_5.md) |
| 端侧部署 | 使用 [llama.cpp-omni](https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md) 加载 [GGUF 权重](#model-weights) |

<a id="realtime-server" name="realtime-server"></a>

## 实时服务

使用这个简易 Python 服务，可通过 WebSocket 测试全双工对话和工具调用。

<details>
<summary>点击查看实时服务端与客户端示例</summary>

请先安装 `minicpmo-utils[all]`。运行 `minicpmo-serve` 即可启动 FastAPI 服务，提供 HTTP 接口、WebSocket 会话，以及兼容工作进程（worker）的 `/backend` 通道。以下示例通过 `fc_duplex: true` 启用工具调用（FC）。

### 启动服务

```bash
minicpmo-serve --model-path openbmb/MiniCPM-o-5_5 --host 0.0.0.0 --port 8000 --device cuda --dtype bfloat16 --api-key secret
```

也可以使用 `python -m minicpmo.serve` 启动服务。每个命令行参数都有对应的环境变量。必须通过 `--model-path` 或 `MINICPMO_MODEL_PATH` 指定模型路径。

| 命令行参数 | 环境变量 | 默认值 |
| --- | --- | --- |
| `--model-path` | `MINICPMO_MODEL_PATH` | 必填 |
| `--model-name` | `MINICPMO_MODEL_NAME` | `minicpm-o5-5-realtime` |
| `--host` / `--port` | `MINICPMO_HOST` / `MINICPMO_PORT` | `0.0.0.0` / `8000` |
| `--device` | `MINICPMO_DEVICE` | `auto` (`cuda`/`mps`/`cpu`) |
| `--dtype` | `MINICPMO_DTYPE` | `bfloat16` |
| `--attn-implementation` | `MINICPMO_ATTN_IMPLEMENTATION` | `sdpa` |
| `--api-key` | `MINICPMO_API_KEY` | 未设置（`/v1/realtime` 不进行身份验证） |
| `--enable-accel` / `--accel-json` | `MINICPMO_ENABLE_ACCEL` / `MINICPMO_ACCEL_ARGS` | 默认关闭；`--accel-json` 接受 JSON 对象，参数通过 `model.enable_accel(**args)` 传入 |
| `--no-preload` | `MINICPMO_NO_PRELOAD=1` | 启动时预加载模型 |
| `--max-active-sessions` | — | `1`（超出上限的新会话会收到 `worker_busy`） |
| `--max-session-seconds` | — | `900` |
| `--init-timeout-seconds` | — | `30` |
| `--temp-dir` | `MINICPMO_TEMP_DIR` | 未设置 |
| `--ref-audio` / `--ref-audio-zh` / `--ref-audio-en` | `MINICPMO_REF_AUDIO(_ZH/_EN)` | 模型目录下的 `assets/` |
| `--log-level` | — | `info` |

### 服务接口


| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/health` | 返回 `status`（`ok` 或 `degraded`）、`loaded`、`load_error`、`active_sessions` 和 `max_active_sessions` |
| `GET` | `/v1/info` | 查询模型名称和路径、会话默认配置及接口列表 |
| `WS` | `/v1/realtime` | 创建实时会话（需传入 `?model=...`） |
| `WS` | `/backend` | 全双工工作进程通道（消息格式与 `/v1/realtime` 相同，额外包含 `server_send_ts`） |
| `POST` | `/sessions/{session_id}/close` | 关闭指定会话（会话不存在时返回 `404`） |

### 实时会话握手

建立 WebSocket 连接时，请指定以下查询参数和子协议：

- `model` 为必填项。`mode` 可选 `audio` 或 `omni`，默认为 `omni`。
- `ref_audio_lang` 用于指定参考音频的语言，可选 `zh` 或 `en`，默认为 `zh`。
- 如果服务端设置了 `--api-key`，可通过请求头 `Authorization: Bearer <key>`、查询参数 `?api_key=` 或子协议 `map-api-key.<key>` 传入密钥。
- 客户端需声明 `map.realtime` 子协议。

连接成功后，服务端首先发送 `{"type": "session.queue_done"}`。以下两种情况会导致连接关闭：

- 会话数已达上限：服务端发送 `error` 事件（`error.code = worker_busy`），随后以状态码 `1013` 关闭连接。
- 客户端未在 `--init-timeout-seconds` 指定的时间内发送 `session.init`：服务端发送 `init_timeout`，随后以状态码 `1008` 关闭连接。


客户端发送的第一条消息必须是 `session.init`：

```json
{"type": "session.init", "payload": {
  "fc_duplex": true,
  "generate_audio": true,
  "tts_prompt_audio": "<base64 WAV, 16 kHz mono>",
  "system": {"segments": [{"kind": "text", "text": "You are a helpful assistant."}]},
  "tools": []
}}
```

`/v1/realtime` 不接受服务端文件路径（`tts_prompt_audio_path`、`ref_audio_path`）。请将音频编码为 Base64 后发送。

- 当 `fc_duplex` 和 `generate_audio` 均为 `true` 时，必须通过 `tts_prompt_audio` 提供经过 Base64 编码的 WAV 音频，或在 `system.segments` 中加入音频片段，否则会返回 `invalid_request`。当 `generate_audio: false` 时，两者均可省略。
- 初始化成功后，服务端返回 `session.created`，其中包含 `session_id`、`mode`、`model`、`session_config` 和 `system_prefill`。
- 未提供 `system` 时，`session.init` 也接受 `system_prompt` 或 `instructions`。其他可选参数包括 `ref_audio_base64`、`max_spoken_tokens`（启用工具调用时默认为 `24`，否则为 `20`）、`decode_mode=greedy`、`decoding_policy=raise_protocol_error` 和 `tts_pad_protocol=revised`。非语音输出的默认 token 预算为 `45`（聆听时）和 `25`（说话时）。

使用 `input.append` 逐个发送输入单元：

```json
{"type": "input.append", "input": {
  "input_id": "u1",
  "audio_base64": "<1 s, 16 kHz, 16000 samples: WAV or raw float32 base64>",
  "video_frames": ["<PNG base64>"]
}}
```

启用工具调用时，每个输入单元都必须包含 `audio_base64`。在 `mode=omni` 下，每个单元还必须包含且仅包含一帧视频；在 `mode=audio` 下，不能传入视频帧。未启用工具调用时，音频、视频帧和文本至少要提供一种。

通过 `input.tool_result` 一次性发送工具调用结果（包含 `tool_call_id` 和 `content`），或通过 `input.tool_result.delta` 和 `input.tool_result.done` 流式发送。独立事件使用 `input.standalone_event`。要结束会话，请发送 `{"type": "session.close"}`。服务端将返回 `session.closed`，关闭原因为 `client_closed`。

服务端根据是否启用工具调用返回不同的实时事件：

- **不启用工具调用**：通过 `response.output.delta` 返回增量结果。`kind` 为 `listen`、`text` 或 `audio`。音频为经 Base64 编码的小端序 `float32` 数据，采样率由 `sample_rate` 指定，默认为 24000 Hz。
- **启用工具调用**：事件包括 `response.unit.started`、`response.think.begin/delta/end`、`response.tool_call.begin/delta/done`、`response.spoken.delta/end`、`response.non_spoken.end`、`response.unit.committed` 和 `session.closed`。

### 最简 WebSocket 客户端

本示例与场景 2 的流程相同：启用全双工工具调用，只传音频，不传视频。每条 `input.append` 发送 1 秒音频。服务端以 `response.unit.started` 标记该单元开始，以 `response.unit.committed` 标记处理完成。客户端收到工具调用请求后，通过 `input.tool_result` 回传结果。发送 `session.close` 后结束循环。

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
    tts_prompt_audio = base64.b64encode(open(ref_wav, "rb").read()).decode()  # 完整的 WAV 文件
    async with websockets.connect(
        url, subprotocols=["map.realtime"], max_size=None
    ) as ws:
        print(json.loads(await ws.recv()))  # session.queue_done
        await ws.send(json.dumps({
            "type": "session.init",
            "payload": {
                "fc_duplex": True,
                "generate_audio": True,
                "tts_prompt_audio": tts_prompt_audio,  # 经 Base64 编码的 WAV 音频，16 kHz 单声道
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
            while True:  # 处理当前单元的事件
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
        while True:  # 读取剩余事件，直到收到 session.closed
            event = json.loads(await ws.recv())
            print(event["type"], event.get("reason"))
            if event["type"] == "session.closed":
                break

# ref_wav：16 kHz 单声道 WAV 文件，例如 assets/ref_audio_zh.wav
# pcm_units：每项为 1 秒的原始音频，16 kHz 单声道、小端序 float32（16000 个采样点）
asyncio.run(main("assets/ref_audio_zh.wav", pcm_units))
```

读取服务端返回的事件时，请注意以下字段：

- `response.unit.started`：回传当前单元的 `tool_events` 和 `standalone_events`。
- `response.think.*` 和 `response.tool_call.*`：分别返回推理和工具调用等非语音输出。
- `response.spoken.delta`：包含 `steps` 和 `audio`。音频为经 Base64 编码的 `float32` 数据，采样率为 `sample_rate`（24000 Hz）。
- `response.spoken.end`：包含完整文本 `full_text` 和结束原因 `reason`。原因可为 `listen`、`turn_eos`、`tts_pad`、`slot_eos` 或 `slot_end`。

</details>

<a id="inference-with-transformers" name="inference-with-transformers"></a>

## 基于 Transformers 推理

以下示例使用 NVIDIA GPU 和 `transformers>=5.27.0`，已在 Python 3.12 环境中测试。运行涉及 `assets/` 的示例前，请先下载示例文件，并将工作目录切换到模型仓库根目录。

<a id="dependency-installation" name="dependency-installation"></a>

### 安装依赖

<details>
<summary>点击查看依赖安装说明</summary>

- 如果不需要语音合成（TTS）或流式推理，安装基础依赖即可：
```bash
pip install "transformers>=5.27.0" accelerate torch torchaudio "minicpmo-utils>=2.0.5"
```

- 如果需要语音合成、流式推理、单卡加速（`minicpmo.accel`）或部署服务，请安装完整依赖：
```bash
pip install "transformers>=5.27.0" accelerate torch torchaudio "minicpmo-utils[all]>=2.0.5"
```

- 可选：为语言模型的 Gated DeltaNet（GDN）层安装加速算子。`causal_conv1d` 用于卷积计算，`flash-linear-attention`（`fla`）用于门控增量规则的计算：
```bash
pip install causal-conv1d flash-linear-attention
```

`transformers` 会自动检测并使用这些算子。未安装时，模型会回退到 PyTorch 参考实现。安装 `flash-linear-attention` 时会自动安装 `fla-core`。编译 CUDA 算子需要版本匹配的 `nvcc` 和 CUDA 工具包。


**注意：** 提取视频帧（调用 `get_video_frame_audio_segments` 并设置 `use_ffmpeg=True`）和生成视频（`generate_duplex_video`）都需要 FFmpeg。安装方式如下，详情请参阅 [FFmpeg 官网](https://www.ffmpeg.org/)。

  **macOS（Homebrew）：**

  ```bash
  brew install ffmpeg
  ```

  **Ubuntu/Debian：**

  ```bash
  sudo apt update && sudo apt install ffmpeg
  # 可选：安装中日韩字体，供 generate_duplex_video 渲染中文字幕
  sudo apt install -y fontconfig fonts-wqy-microhei
  ```

</details>

<a id="model-initialization" name="model-initialization"></a>

### 初始化模型

<details>
<summary>点击查看模型初始化示例</summary>

```python
import torch
from transformers import AutoModel, AutoProcessor

model_path = "openbmb/MiniCPM-o-5_5"

# 加载全模态模型（默认 init_vision=True、init_audio=True、init_tts=True）
# 仅使用视觉时，设置 init_audio=False 和 init_tts=False
# 仅使用音频时，设置 init_vision=False
model = AutoModel.from_pretrained(model_path, trust_remote_code=True, attn_implementation="sdpa", dtype=torch.bfloat16, init_vision=True, init_audio=True, init_tts=True)
model.eval().cuda()

# 可选：提前绑定处理器，避免首次调用 chat() 或流式接口时重新加载
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
model.prepare_processor(processor=processor)

# 初始化 TTS 声码器（Token2wav），用于生成语音
model.init_tts()

# 切换到全双工模式，再切回半双工模式
duplex_model = model.as_duplex()
model = duplex_model.as_simplex(reset_session=True)

# 切换到支持工具调用的全双工模式（使用槽位协议），再切回半双工模式
model = model.as_fc_duplex(generate_audio=True)
model = model.as_simplex(reset_session=True)
```

</details>

<a id="interaction-modes" name="interaction-modes"></a>

### 交互模式

模型默认使用**半双工**模式，等用户说完后再回复。在**全双工**模式下，模型说话时也能持续聆听。两种模式均支持纯语音对话和全模态对话（音频与视频同步输入）。

| 交互模式 | 切换方式 | 适用场景 |
| --- | --- | --- |
| [全双工（启用工具调用）](#full-duplex-with-tool-calling) | `model = model.as_fc_duplex()` | 智能体需要在对话过程中调用工具，同时保持交互。 |
| [全双工（不启用工具调用）](#full-duplex-without-tool-calling) | `model = model.as_duplex()` | 模型需要边说边听，但不需要调用工具。 |
| [半双工](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#half-duplex) | `model = model.as_simplex(reset_session=True)` | 用户和模型轮流发言，即使模型以流式方式回复也是如此。 |

只有从上述任一全双工模式切回半双工时，才需要调用 `as_simplex()`。

<a id="full-duplex-with-tool-calling" name="full-duplex-with-tool-calling"></a>

#### **全双工（启用工具调用）**

`FcDuplex` 支持在实时对话中推理和调用工具。模型以 1 秒为一个处理单元，依次执行 `streaming_prefill` → `streaming_spoken_generate` → `streaming_non_spoken_generate`（零次或多次）→ `finalize_unit`。协议类型定义见 `fc_protocol.py`。

<details>
<summary>场景 2 和场景 3 的通用配置</summary>

先为两个场景定义天气查询工具。场景 2 需要将 `audio_units` 替换为切分好的音频片段，每段 1 秒，采样率为 16 kHz，单声道，数据类型为 `float32`。场景 3 设置 `input_mode="omni"`，从同一个文件中读取时间对齐的音频片段和视频帧。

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

audio_units = [...]  # 单声道 float32 数组列表，每个数组为 1 秒、16 kHz 的音频
```

</details>

<details>
<summary>场景 1 · OmniLiveAct 流式工具调用</summary>

这个 OmniLiveAct 流式示例包含一条语音指令、两个视觉触发条件、一个 `count` 计数工具和两个干扰项。请将 `model_path` 设为包含 `assets/example_case/` 的本地目录。该示例使用 `case.json` 中定义的工具，无需运行场景 2 和场景 3 的通用配置。

`assets/example_case/` 目录包含以下文件：

- `data/case.json`：系统提示词、工具定义和预期动作。
- `data/audio_16k.wav`：采样率为 16 kHz 的音频。
- `data/frames/`：共 30 帧图像，每秒 1 帧。
- `example_usage.py`：数据加载函数和行为可复现的本地工具沙箱 `LocalToolWorld`。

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

运行 `python3 example_usage.py` 也可以进入无需加载模型的参考模式（oracle）。上面的循环替换了参考模式的执行逻辑，保留了原有的数据加载函数和 `LocalToolWorld`。`LocalToolWorld.execute` 返回 `{"ok", "status", "tool", "result_id", "text", "matched_action_id"}` 这些字段，其中 `text` 就是需要原样回填到 `input_event_slot` 的工具执行结果。

</details>

<details>
<summary>场景 2 · 纯语音对话</summary>

```python
fc = model.as_fc_duplex(generate_audio=True, decode_mode="greedy")
fc.prepare(
    language="zh",
    has_video=False,
    prefix=None, # 按需设置前缀
    ref_audio="assets/ref_audio_zh.wav",  # 系统提示词中的参考音频路径
    task="You are operating in duplex Agent mode.",  # 按需设置任务描述
    tools=tools,
    tts_prompt_audio_path="assets/ref_audio_zh.wav",
    generate_audio=True,
    input_mode="audio",  # 仅输入 16 kHz PCM 音频，不传视频帧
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
        tts_pad_protocol="revised",            # 可选 "legacy" 或 "revised"（默认）
        decoding_policy="raise_protocol_error",  # 也可使用 "constrained_decoding"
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
<summary>场景 3 · 全模态对话</summary>

```python
from minicpmo.utils import get_video_frame_audio_segments

video_path = "assets/omni_duplex1.mp4"
video_frames, audio_segments, _ = get_video_frame_audio_segments(video_path, stack_frames=1, use_ffmpeg=True, adjust_audio_length=True)

fc = model.as_fc_duplex(generate_audio=True, decode_mode="greedy")
fc.prepare(
    language="zh",
    has_video=True,
    prefix=None, # 按需设置前缀
    ref_audio="assets/ref_audio_zh.wav",
    task="You are operating in duplex Agent mode.",  # 按需设置任务描述
    tools=tools,
    tts_prompt_audio_path="assets/ref_audio_zh.wav",
    generate_audio=True,
    input_mode="omni",  # 每个单元包含 16 kHz PCM 音频和一帧视频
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

<a id="full-duplex-without-tool-calling" name="full-duplex-without-tool-calling"></a>

#### 全双工（不启用工具调用）

如果只需要连续的语音或视频对话，不需要调用工具或在说话时同步推理，请使用此模式。

<details>
<summary><strong>全双工视频对话示例（不启用工具调用）</strong></summary>

```python
import librosa
import torch
from minicpmo.utils import generate_duplex_video, get_video_frame_audio_segments

model = model.as_duplex()

# 加载视频和参考音频
video_path = "assets/omni_duplex1.mp4"
ref_audio_path = "assets/ref_audio_zh.wav"
ref_audio, _ = librosa.load(ref_audio_path, sr=16000, mono=True)

# 提取视频帧和音频片段
video_frames, audio_segments, stacked_frames = get_video_frame_audio_segments(video_path, stack_frames=1, use_ffmpeg=True, adjust_audio_length=True)

# 使用系统提示词和参考语音初始化全双工会话
model.prepare(
    prefix_system_prompt="Streaming Omni Conversation.",
    ref_audio=ref_audio,
    prompt_wav_path=ref_audio_path,
)

results_log = []
timed_output_audio = []

# 以 1 秒为一个单元进行流式处理
for chunk_idx in range(len(audio_segments)):
    audio_chunk = audio_segments[chunk_idx] if chunk_idx < len(audio_segments) else None
    frame = video_frames[chunk_idx] if chunk_idx < len(video_frames) else None
    frame_list = []
    if frame is not None:
        frame_list.append(frame)
        if stacked_frames is not None and chunk_idx < len(stacked_frames) and stacked_frames[chunk_idx] is not None:
            frame_list.append(stacked_frames[chunk_idx])

    # 第 1 步：流式预填充
    model.streaming_prefill(
        audio_waveform=audio_chunk,
        frame_list=frame_list,
        max_slice_nums=1,  # 高清模式可增大此值，例如堆叠多帧时使用 [2, 1]
        batch_vision_feed=False,  # 设为 True 可加快处理速度
    )

    # 第 2 步：流式生成（每个单元返回一个字典）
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

# 生成包含模型回复的视频
# 请安装中日韩字体（fonts-noto-cjk 或 fonts-wqy-microhei），以正确显示中文字幕
generate_duplex_video(
    video_path=video_path,
    output_video_path="duplex_output.mp4",
    results_log=results_log,
    timed_output_audio=timed_output_audio,
    output_sample_rate=24000,
)
```

- **打断当前发言或结束会话：**
  ```python
  model.set_break_event()         # 打断当前发言
  model.clear_break_event()

  model.set_session_stop()        # 结束整个会话，同时打断当前发言
  model.clear_session_stop()
  ```

- **控制模型何时聆听、何时说话：** 可在调用 `streaming_generate(...)` 时为本次生成指定参数，也可设置环境变量。每次调用 `prepare()` 时都会重新读取环境变量。
  ```python
  result = model.streaming_generate(
      prompt_wav_path=ref_audio_path,
      ls_decision_mode="binary",
      speak_threshold=0.3,
  )
  ```

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `MINICPMO_LS_DECISION_MODE` | `binary` | `binary`：仅在 `{<\|listen\|>, <\|speak\|>}` 两个标记之间重新归一化概率；`legacy`：在整个词表中采样。 |
| `MINICPMO_LS_SPEAK_THRESHOLD` | `0.3` | `binary` 模式下的发言阈值，取值范围为 `(0, 1)`。 |

</details>

### [更多 Transformers 示例](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md)

- **半双工对话** · [全模态对话](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#omni-conversation) · [语音对话](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#speech-conversation)
- **多模态任务** · [语音与音频](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#speech-and-audio) · [视觉理解](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#visual-understanding)
- **多轮对话生成** · [工具调用、流式生成与思考](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#generation-options)
- **性能优化** · [推理加速与多卡并行](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/minicpm_o5dot5/transformers.md#inference-acceleration)

## 模型与代码许可

本仓库代码与模型权重均采用 [Apache-2.0 协议](https://www.apache.org/licenses/LICENSE-2.0) 开源。

## 声明

作为多模态大模型，MiniCPM-o/V 系列模型通过学习大量的多模态数据来生成内容，但它无法理解、表达个人观点或价值判断，它所输出的任何内容都不代表模型开发者的观点和立场。

对于因使用 MiniCPM-o/V 系列模型而引发的任何问题，包括但不限于数据安全问题、公共舆论风险，或模型被误导、滥用、传播或不当利用所带来的任何风险和问题，我们将不承担任何责任。

详见[项目声明](https://github.com/OpenBMB/MiniCPM-o/blob/main/docs/project_zh.md#声明)。

## 引用

如果我们的模型、代码或论文对你有帮助，欢迎引用相关论文 📝，也欢迎给本项目点个 Star ⭐️！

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
