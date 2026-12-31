---
library_name: transformers
language:
- zh
- en
tags:
- custom_code
- full-duplex
- speech-to-speech
- text-to-speech
- streaming
- mixture-of-experts
- diffusion
- safetensors
license: apache-2.0
---
<p align="center">
  <img src="assets/teams.png" width="440" alt="Ant Group, Inclusion AI, LLaDA and Venus">
</p>

<h1 align="center">LLaDA3.0-Live<br>Listening, Speaking, and Delegating in Real-Time Full Duplex</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44721"><img src="https://img.shields.io/badge/Technical%20Report-2612.44721-b5212f.svg?logo=arxiv&amp;logoColor=white" alt="Technical Report on arXiv (2612.44721)"></a>
  <a href="https://www.inclusion-ai.org/LLaDA-Research/blog/llada3-live/"><img src="https://img.shields.io/badge/Blog-00857C.svg?logo=readme&amp;logoColor=white" alt="Blog"></a>
  <br>
  <a href="https://huggingface.co/inclusionAI/LLaDA3.0-Live" title="Hugging Face weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-LLaDA3.0--Live-yellow" alt="Hugging Face weights"></a>
  <a href="https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live" title="ModelScope weights"><img src="https://img.shields.io/badge/%F0%9F%A4%96%20Checkpoint-LLaDA3.0--Live-624aff" alt="ModelScope weights"></a>
  <a href="https://huggingface.co/inclusionAI/LLaDA3.0-Live-GUFF" title="Hugging Face GGUF weights"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-GGUF-yellow" alt="Hugging Face GGUF weights"></a>
  <a href="https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live-GUFF" title="ModelScope GGUF weights"><img src="https://img.shields.io/badge/%F0%9F%A4%96%20Checkpoint-GGUF-624aff" alt="ModelScope GGUF weights"></a>
  <br>
  <a href="https://github.com/inclusionAI/LLaDA3.0-Live"><img src="https://img.shields.io/badge/GitHub-LLaDA3.0--Live-24292f.svg?logo=github&amp;logoColor=white" alt="GitHub"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick%20Start-Transformers-1677ff" alt="Quick Start"></a>
  <a href="https://github.com/inclusionAI/LLaDA3.0-Live/tree/HEAD/docs/cookbook"><img src="https://img.shields.io/badge/Inference-Cookbook-7254d8" alt="Inference Cookbook"></a>
  <a href="#bibtex"><img src="https://img.shields.io/badge/Cite-BibTeX-b5212f" alt="BibTeX"></a>
</p>

<p align="center">
  <strong>Inclusion AI</strong> &nbsp;·&nbsp; <strong>AntAfu</strong> &nbsp;·&nbsp; <strong>Venus Team</strong><br>
  Ant Group
</p>

**LLaDA3.0-Live** is an open-source, full-duplex speech-to-speech model for Chinese and English. It listens while it speaks, so it can keep talking through a brief “mm-hmm” or pause when you interrupt. If an agent is searching in the background, you can say “Actually, check Friday instead” to update the request by voice.

## ✨ Highlights

- 🎙️ **Full-duplex conversation.** LLaDA3.0-Live scored **94.3/100** on the Artificial Analysis Intelligence Index Conversational Dynamics benchmark. On Full-Duplex-Bench v1.5, it stopped speaking **600 ms** after an interruption began and replied **990 ms** after it ended, on average.
- 🤖 **Asynchronous delegation.** You can give [Agent-Venus](https://github.com/inclusionAI/Agent-Venus) new instructions by voice while it works on your desktop. LLaDA3.0-Live achieved up to **53.0% Pass@1** on [Full-Duplex-Bench v3](#full-duplex-benchmarks), the highest score among the open-source systems evaluated.
- ⚡ **Self-speculative decoding.** The Thinker drafts tokens with block diffusion and verifies them autoregressively on the same backbone. The self-speculative variant averaged **2.63 tokens per forward pass**.
- 🔊 **Expressive speech.** The Talker streams **24 kHz** audio with control over pitch, speaking rate, loudness, emotion, dialect, and nonverbal sounds. It produced its first frame about **10 ms** after synthesis began.

![LLaDA3.0-Live and seven baselines on audio, reasoning, recognition, conversation, delegation, and synthesis benchmarks.](assets/figure-1-benchmarks.png)

*Figure 1. General capabilities (left) and full-duplex interaction (right). Dark blue bars show LLaDA3.0-Live. Longer bars indicate better performance.*

## Model Architecture

The encoder converts each 400 ms chunk of 16 kHz mono audio into five embeddings. The **Thinker** processes them with a **7.9B** mixture-of-experts backbone that activates **1.3B parameters per token**. The **Talker** converts reply text into 80 ms audio frames, while the runtime routes validated task requests to an external agent.

![Thinker routes speech text to Talker and requests to a backend. The next panels show draft verification and a weather lookup during a conversation.](assets/figure-2-architecture.png)

*Figure 2. Thinker–Talker architecture (a), self-speculative decoding (b), and a weather lookup during a live conversation (c).*

## Full-Duplex Benchmarks

![LLaDA3.0-Live scores 94.3 out of 100 on conversational dynamics and up to 53.0% Pass@1 on task delegation. Mean turn-taking, stop, and post-interruption reply times are 0.73, 0.60, and 0.99 seconds.](assets/duplex-benchmarks.png)

*The upper panels show the top nine results per benchmark. The Full-Duplex-Bench v3 chart shows the best result for LLaDA3.0-Live. Pass@1 was 53.0% with DeepSeek4.1-Flash or Ling3.3-Flash and 49.0% with Qwen3.5-9B. Hosted API latencies exclude measured network round-trip time.*

## Repository Structure

The checkpoint pairs two Transformers models from the same revision. Load each model from its own directory. The repository root has no top-level `AutoModel`.

| Directory | Role | Load with |
| --- | --- | --- |
| [`thinker/`](thinker/README.md) | 16 kHz mono audio in 400 ms chunks → conversation state, speech text, and control events | `AutoProcessor` and `AutoModelForCausalLM` |
| [`talker/`](talker/README.md) | Text → 24 kHz mono audio in 80 ms frames via a temporal predictor and waveform decoder | `AutoModel` |
| `router/` | Maps Thinker token IDs to Talker token IDs during streaming | Serving runtime with both tokenizers |

For a single component, download its entire directory, including the Python files. For live serving, keep both tokenizers and `router/` together with the two models.

## Hardware Requirements

The Thinker examples use Linux, Python 3.12, Transformers 5.2, and a CUDA GPU with BF16 support. The standalone Talker can also run on CPU.

| Use case | GPU setup | Guide |
| --- | --- | --- |
| Generate speech text from a WAV file | One GPU for the Thinker | [Quick Start](#quick-start) |
| Speak with the model or save a spoken reply | One GPU shared by the Thinker and Talker | [Transformers demo](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/hf/docs/cookbook/llada_live_hf.md#web-demo-on-one-gpu) |
| Synthesize text with the Talker alone | CPU or one GPU | [Streaming Talker](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/hf/docs/cookbook/llada_live_hf.md#streaming-talker) |
| Serve concurrent conversations | Two GPUs, one for each model | [SGLang deployment](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/sglang/docs/cookbook/llada_live.md) |

Download GGUF weights from [Hugging Face](https://huggingface.co/inclusionAI/LLaDA3.0-Live-GUFF) or [ModelScope](https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live-GUFF) for local inference. Use [llama.cpp](https://github.com/inclusionAI/LLaDA3.0-Live/blob/main/docs/cookbook/llada_live_gguf.md) for browser calls or WAV replay, or try [MLX](https://github.com/inclusionAI/LLaDA3.0-Live/blob/main/docs/cookbook/llada_live_mlx.md) for offline WAV replay on Apple silicon.

## Quick Start

### Download a matched revision

The checkpoint includes custom Python code that runs when loaded. Review the code and dependencies before installation and before enabling `trust_remote_code=True`.

Replace `YOUR_REVIEWED_COMMIT_HASH` with the commit you reviewed. Use a fresh directory for each revision to keep both models, the router, and the tokenizers in sync.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
REVISION="YOUR_REVIEWED_COMMIT_HASH"
MODEL_DIR="./LLaDA3.0-Live-$REVISION"
hf download inclusionAI/LLaDA3.0-Live --revision "$REVISION" --local-dir "$MODEL_DIR" &&
  cd "$MODEL_DIR" &&
  python -m pip install -r requirements.txt
```

### Run Thinker on a WAV file

Place a 16 kHz mono file named `question.wav` in the downloaded root and run the following code there. This example prints only the text intended for speech. For a spoken reply, use the [audio replay example](#generate-a-spoken-reply-or-synthesize-text).

```python
import numpy as np
import soundfile as sf
from transformers import AutoModelForCausalLM, AutoProcessor

audio, rate = sf.read("question.wav", dtype="float32")
if rate != 16000 or audio.ndim != 1 or audio.size == 0:
    raise ValueError("Expected a nonempty 16 kHz mono WAV file.")

options = dict(trust_remote_code=True, local_files_only=True)
processor = AutoProcessor.from_pretrained("./thinker", **options)
model = AutoModelForCausalLM.from_pretrained(
    "./thinker", dtype="auto", device_map={"": 0}, **options
).eval()

# Complete the last 400 ms chunk, then allow 8 seconds of silence for the reply.
chunk_size = 6400
padding = (-audio.size) % chunk_size
audio = np.pad(audio, (0, padding + 20 * chunk_size))

with model.new_duplex_session(processor.tokenizer, mode="ar") as call:
    for chunk in audio.reshape(-1, chunk_size):
        event = call.step(chunk)
        if event["protocol_errors"]:
            raise ValueError(event["protocol_errors"])
        if event["state"] in ("response", "backchannel"):
            print(event["text"], end="", flush=True)
```

Greedy autoregressive decoding is the default. For self-speculative decoding, set `mode="self_spec"` in `new_duplex_session`. Add `sampling="rejection"` to sample speech tokens with rejection sampling.

Start a fresh session for each call. For longer replies, increase the trailing silence in this offline example. In a live session, keep sending microphone audio through pauses and during playback.

### Choose a system prompt

The default prompt lives in `thinker/config.json` under `duplex.system_prompt`. It asks Thinker to acknowledge the request aloud before delegating. Two alternatives are available under `duplex.additional_system_prompts`.

- **`para`** enables expressive speech and dialect tags.
- **`gui`** lets Thinker delegate a GUI action directly. A turn may contain a delegation request with no spoken output.

To use `para` with the model and audio from the example above, open a new session.

```python
prompt = model.config.duplex["additional_system_prompts"]["para"]
with model.new_duplex_session(processor.tokenizer, system_prompt=prompt) as call:
    event = call.step(audio[:chunk_size])
```

### Generate a spoken reply or synthesize text

The following commands use the [Transformers source implementation](https://github.com/inclusionAI/LLaDA3.0-Live/tree/HEAD/hf). In a fresh shell, open its `hf/` directory and set `MODEL_ROOT` to the absolute path of the downloaded snapshot. Place `question.wav` in the current directory and use new output filenames.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hf.txt -r requirements-tts.txt
export MODEL_ROOT="/path/to/downloaded/snapshot"

# Replay a recording and save the first spoken reply.
python run_duplex.py --model-root "$MODEL_ROOT" --audio question.wav --output reply.wav

# Synthesize a sentence directly with the Talker.
python -m llada_live_tts --model "$MODEL_ROOT/talker" --language English \
  --text "It's eighteen degrees in Hangzhou." --out hello.wav
```

Both commands write 24 kHz mono WAV files. For English replies, append `--language english` to `run_duplex.py`. For microphone input, follow the [one-GPU web demo](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/hf/docs/cookbook/llada_live_hf.md#web-demo-on-one-gpu).

## 🚀 SGLang Support

For concurrent calls, follow the [SGLang and SGLang-Omni cookbook](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/sglang/docs/cookbook/llada_live.md) in a separate environment. Set `DUPLEX_MODEL_ROOT` in `sglang/config/local.env` to the absolute path of the matched snapshot. The default setup gives the streaming Talker eight synthesis slots.

![Microphone audio reaches Thinker every 400 ms. Talker sends 80 ms frames to playback while an external backend returns a result summary to the session.](assets/full-duplex-inference.png)

*Figure 3. Speech and background tasks run concurrently. A result summary rejoins the conversation with a later audio chunk.*

With a backend configured, the runtime collects and validates each complete delegation request before dispatching it. Only speech text goes to the Talker. Try the [Skydive-like PoC](https://github.com/inclusionAI/LLaDA3.0-Live/tree/HEAD/examples/agent_venus) to control a Mac by voice with Agent-Venus.

## Limitations and Responsible Use

- The model can mishear names and numbers, mispronounce words, or interrupt at the wrong time. Dialect control had the lowest success rate among the six speech controls tested (58.40%).
- Verify tool arguments and obtain authorization before executing external actions. The checkpoint generates requests. Applications must supply any search services, credentials, and tool executors.
- Send only validated speech text to Talker. Keep raw events, tool arguments, and delegation requests out of the audio stream.
- Obtain permission to process speech and protect recordings, transcripts, and logs.

## ⚖️ License and Attribution

The [inference source code](https://github.com/inclusionAI/LLaDA3.0-Live/blob/HEAD/LICENSE) is licensed under Apache 2.0. Parts of the inference code are adapted from SGLang and SGLang-Omni. See the [Apache License 2.0 included with the Thinker](thinker/LICENSE-APACHE-2.0).

## BibTeX

If you use LLaDA3.0-Live in your research, please cite our [technical report (arXiv:2612.44721)](https://arxiv.org/abs/2612.44721).

```bibtex
@article{LLaDA3Live,
  title = {{LLaDA3.0-Live}: Listening, Speaking, and Delegating in Real-Time Full Duplex},
  author = {Haoxing Chen and Kun Chen and Xueyi Chen and Zhiyu Cui and
            Jinjie Gu and Zhangxuan Gu and Yuge Huang and Yilei Jiang and
            Zhenzhong Lan and Hao Li and Jianguo Li and Yuke Li and
            Huabin Liu and Haoxuan Liu and Kaiyang Liu and Jian Liu and
            Lin Liu and Zihang Liu and Yuxuan Lou and Yuxin Ma and
            Guobin Ma and Xiusong Sun and Renhe Sun and Ye Tao and
            Qi Wang and Huanyu Wang and Weiqiang Wang and Lingxiao Wei and
            Jincenzi Wu and Rumeng Wu and Yipeng Xing and Chenyi Yan and
            Kai Yang and Yingtao Zhang and Zhihui Zhang and Yuan Zhou and
            Liwang Zhu and Pengcheng Zhu},
  journal = {arXiv preprint arXiv:2612.44721},
  year = {2026}
}
```