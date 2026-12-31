---
base_model: inclusionAI/LLaDA3.0-Live
base_model_relation: quantized
language:
- zh
- en
pipeline_tag: audio-to-audio
tags:
- gguf
- speech-to-speech
- llada
- full-duplex
---

# LLaDA3.0-Live GGUF

[Original model](https://huggingface.co/inclusionAI/LLaDA3.0-Live) · [Inference code](https://github.com/inclusionAI/LLaDA3.0-Live) · [Technical report](https://arxiv.org/abs/2612.44721)

LLaDA3.0-Live listens while speaking. Try asking for a story, then say
“Wait, make it about a rabbit” during playback. The model can distinguish
a short acknowledgment from a change of request and adjust its reply.

This is the **GGUF weight repository** for local, single-caller inference.
The Live runner uses llama.cpp for **AR greedy** decoding and native GGML
for both speech components. Use a source revision containing `gguf/run.py`
and `docs/cookbook/llada_live_gguf.md`. A standalone text runner cannot
start a voice conversation from the Thinker file alone.

## How a voice call works

| Component | What runs during a call |
| --- | --- |
| Audio encoder | Reads 16 kHz mono input in 400 ms chunks, uses up to eight previous chunks and produces five embeddings per step. |
| Thinker | A mixture of experts with 7.9B parameters and 1.3B active per token decides when to listen or speak and emits up to five content tokens per step. |
| Talker | Starts synthesizing partial replies while the Thinker keeps listening. The Web demo streams 80 ms packets of 24 kHz mono audio. |

The Web demo supports English and Chinese controls, prompt presets and
custom prompts. A request such as “Check tomorrow’s weather in Hangzhou”
can produce a spoken acknowledgment and a separate task preview. The
local demo does not browse the web or execute that task. For an agent
service or SelfSpec, use the original snapshot with the SGLang cookbook.

## Quick start

Choose one row. File sizes are approximate decimal GB on disk. Runtime
memory also includes working buffers, context and model caches.

| Use | Thinker | Encoder | Talker | Total |
| --- | --- | --- | --- | ---: |
| First voice call | Q4_K_M | original | Q5_0 | 9.4 GB |
| Smaller download, experimental | Q4_K_M | Q8_0 | Q4_0_MTP | 8.1 GB |

### Download only the selected files

Install the Hugging Face CLI and set `REPO_ID` to the identifier of this
GGUF repository. Keep the directory layout. Skip this step if your
snapshot is already local.

```bash
export GGUF_ROOT="$HOME/models/LLaDA3.0-Live-GGUF"
hf download "$REPO_ID" --local-dir "$GGUF_ROOT" \
  --include "LLaDA3.0-Live-Thinker-Q4_K_M.gguf" \
  "thinker/audio.gguf" "thinker/*.json" "thinker/*.jinja" \
  "talker/talker-Q5_0.gguf" "talker/*.json"
```

For the smaller download, use `thinker/audio-Q8_0.gguf` and
`talker/talker-Q4_0_MTP.gguf` in the same command. Keep the tokenizer,
configuration and template files from the same revision.

### Start a call or replay a recording

Build the native library following `docs/cookbook/llada_live_gguf.md` in
the source repository. Use the pinned llama.cpp revision and Python
environment from that guide. Run the following commands at the source
root, with `GGUF_ROOT` pointing to the files above.

```bash
live() {
  python gguf/run.py --model-root "$GGUF_ROOT" --profile Q4_K_M \
    --audio-profile original --talker-profile Q5_0 "$@"
}

live --self-check
live --web
```

Open [the call page](http://127.0.0.1:18884/) on the same machine.
For the smaller combination, replace the profile arguments in `live`
with `--audio-profile Q8_0 --talker-profile Q4_0_MTP`. The runner defaults
to the full-size Talker if `--talker-profile` is omitted.

To test a recorded question, stop the Web server and run the following
in the same shell. Pick a new filename for each reply.

```bash
live --audio question.wav --tail 12 --output answer.wav
```

### Hardware and timing

Build for CPU, CUDA, Metal or Vulkan. The runtime estimates device
placement from available memory. Backend support and speed vary by
device, driver and available RAM. Use `--device cpu` for a compatibility
check or `--audio-device cpu` to keep speech on the CPU.

The Web demo runs a short timing probe on startup. After warmup, each of
five synthetic cycles has a 400 ms budget for one Thinker step and five
speech packets. Check `cycles_over_budget` and try a real recording before
relying on the device for a live call. A successful probe does not measure
network delays, microphone capture or long-session behavior.

## Files and quantization

### Choose one Thinker

These recommendations draw on a small set of synthetic conversations.
Higher precision generally brought token predictions closer to the HF
reference. Check dates and task details at every precision. Speed depends
on which layers fit on your device.

| Filename | Size (decimal GB) | What to expect |
| --- | ---: | --- |
| `LLaDA3.0-Live-Thinker-Q3_K_M.gguf` | 4.53 | Smallest, with the most prediction drift in our sample. Use when memory is tight and check turn decisions. |
| `LLaDA3.0-Live-Thinker-Q4_K_S.gguf` | 4.96 | Saves a little space over Q4_K_M. A turn-format error appeared in a development replay. |
| `LLaDA3.0-Live-Thinker-Q4_K_M.gguf` | 5.22 | **Recommended starting point.** Good balance of size and response fidelity for everyday calls. |
| `LLaDA3.0-Live-Thinker-Q5_K_S.gguf` | 5.80 | Compact upgrade from four bits. Predictions tracked the reference more closely in our sample. |
| `LLaDA3.0-Live-Thinker-Q5_K_M.gguf` | 5.98 | A little larger than Q5_K_S, with a small improvement in how closely token probabilities matched. |
| `LLaDA3.0-Live-Thinker-Q6_K.gguf` | 6.73 | Close to Q8_0 in our short tests. A good choice when fidelity matters and Q8_0 is too large. |
| `LLaDA3.0-Live-Thinker-Q8_0.gguf` | 8.41 | Lowest divergence from the reference token probabilities in our sample. Needs more memory than Q6_K. |
| `LLaDA3.0-Live-Thinker-BF16.gguf` | 15.80 | Full-size AR reference for comparing outputs, preparing MLX caches and requantizing. |

The Thinker profile name describes the base quantizer. The compact Thinkers protect
attention and shared projections at Q8_0, with extra Q6_K expert down
projections at the edges of Q3_K_M and Q5_K_M. Some profiles use
activation-weighted fitting. The Q8_0 baseline is unchanged. Different
precisions can change task arguments even when state tokens agree.

### Choose one audio encoder

Download the configuration, tokenizer and chat template in `thinker/`
alongside the encoder. Both encoders work with every Thinker profile.
Q8_0 packs 192 transformer projections while retaining the original
convolutional front end and multimodal projector.

| File | Size (GB) | `--audio-profile` | What to expect |
| --- | ---: | --- | --- |
| `thinker/audio.gguf` | 1.29 | original | **Default.** Keep this for the reference turn decisions and delegation behavior. |
| `thinker/audio-Q8_0.gguf` | 0.705 | Q8_0 | Frees memory for more GPU layers. Some replies and task arguments changed in replay. Encoding alone was slightly slower on our test GPU. |

### Choose one Talker for voice output

Download `talker/*.json` and one of the following files. Thinker and Talker
profiles can be selected independently. The descriptions below refer to
speech-code predictions and memory use. We have not ranked the voices
in a listening test.

| File | Size (GB) | `--talker-profile` | What to expect |
| --- | ---: | --- | --- |
| `talker/talker-Q4_0_MTP.gguf` | 2.14 | Q4_0_MTP | Smallest and experimental. Also compresses the temporal predictor. Check pronunciation on your own phrases. |
| `talker/talker-Q4_0.gguf` | 2.66 | Q4_0 | Smallest option that keeps the original predictor. Speech-code predictions drifted more than Q5_0. |
| `talker/talker-Q5_0.gguf` | 2.83 | Q5_0 | **Recommended starting point.** Closer to the original predictions than Q4_0 for a small increase in size. |
| `talker/talker-Q8_0.gguf` | 3.36 | Q8_0 | Closest to the original first-code probabilities among the tested standard quantized profiles. |
| `talker/talker.gguf` | 4.97 | original (default) | Full-size reference for comparing pronunciation, pacing and voice quality. |

The compact Talkers use activation-weighted block scales at the selected
precision for 196 attention and MLP matrices and Q8_0 for the text table.
The Q4_0_MTP variant also quantizes the temporal predictor, using Q8_0 for
58 sensitive matrices and Q4_0 for the remaining 73. Other profiles retain
the original predictor. The codec output, feedback and waveform decoder
keep their original precision.

For native MLX replay on Apple silicon, see `docs/cookbook/llada_live_mlx.md`
in the source distribution. The recommended MLX conversion source is the
BF16 Thinker.

## Compatibility and limitations

The root files use the upstream llama.cpp `bailingmoe3` graph. They contain
the causal language backbone, its tokenizer and Live metadata. The runtime
filters vocabulary padding and the mask token. Bidirectional draft convolutions
are omitted. Use the original Transformers snapshot for SelfSpec.

The speech components use Live-specific GGUF architectures
`llada3_live_audio` and `llada3_live_talker`. The Live runtime reads their
tensors into native GGML graphs. Inference requires no PyTorch installation. The `llada_live.keys` field maps compact
tensor names to their original keys. These files require the Live speech
graphs. A generic text chat UI cannot process the duplex audio protocol or
synthesize speech by opening the root file alone.

Quantization and backend arithmetic can change speech decisions, wording
and task arguments. Check dates and generated actions before using them.
The source repository includes tools for comparing profiles on your own
recordings. Try a brief acknowledgment, a mid-sentence interruption and a
question containing a date before choosing a smaller profile.

## Reference measurements

The table shows one startup check per configuration on an NVIDIA H20-3e
with CUDA and a Q4_K_M Thinker. Each row covers five timed cycles after
one warmup cycle. Times include both models and exclude model loading,
microphone input, network and playback.

| Encoder | Talker | Median cycle | Slowest cycle | Over 400 ms |
| --- | --- | ---: | ---: | ---: |
| original | Q5_0 | 83.3 ms | 92.7 ms | 0 / 5 |
| Q8_0 | Q4_0_MTP | 79.1 ms | 84.8 ms | 0 / 5 |

Both combinations also produced speech for a short arithmetic question,
stopped playback on manual interruption and emitted a weather task preview
in separate WebSocket replays. These examples check the integration.
Measure response quality and timing on your own target hardware.
