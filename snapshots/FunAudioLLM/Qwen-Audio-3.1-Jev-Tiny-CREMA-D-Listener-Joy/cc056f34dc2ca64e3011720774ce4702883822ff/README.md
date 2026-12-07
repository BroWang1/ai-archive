---
license: cc-by-nc-sa-4.0
base_model: FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny
base_model_relation: adapter
datasets:
- FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes
language:
- en
tags:
- audio
- qwen-audio-jev
- audio-emotion-recognition
- funasr
- safetensors
---

# Jev-Tiny · CREMA-D audio-only listener votes for “happy”

Given one recording, this Noul head estimates the fraction of listeners who would choose **happy** from CREMA-D’s six emotion labels after hearing the voice alone. The training target is the number of happy votes divided by the number of audio-only responses for that recording. The actor’s scripted emotion and a speaker’s actual feelings are different questions. [Labeled recordings, individual predictions and protocol](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes)

The adapter contains **1,025 parameters** in a **2,234-byte safetensors file**, a BF16 weight of shape `[1, 1024]` and a bias of shape `[1]`. Use the [original Tiny checkpoint at revision 63057b7](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d). Its audio encoder, decoder and other decision heads supply the rest of the model.

**Try the same question in your browser.** Play the bundled CREMA-D recording to compare the original Tiny prediction and the fitted head with eight listeners’ published votes. Upload your own recording to see both predictions. Reference votes are shown only for the bundled example. [Open the listener-vote comparison](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=listener-joy)

## Score a local recording

Already have the original Tiny weights? The native SDK can apply this model’s 2,234-byte Noul head to that local base with `--decision-head`. The CPU example downloads the head and its descriptor, verifies them against the base, and scores a WAV. [Run the installed SDK example](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/319341a69274244da5ea15256def4a62d47b1f62/examples/decision_heads/installed.md#crema-d-listener-joy)

With Python 3.12, install matching PyTorch and TorchAudio builds for your hardware, then the SDK. The SDK uses FFmpeg from your PATH when available. On supported platforms the `[hf]` extra includes an audio decoder. The commands below use a POSIX shell and the CPU example uses float32. The first run downloads approximately 1.73 GiB of original Tiny weights. [Decoder and platform support](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/4770e010d824a091fb3ffe8ee165949d4957e03e/docs/dependencies.md) · [SDK release](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.4.3)

```sh
python -m pip install "torch==2.10.0" "torchaudio==2.10.0"
python -m pip install "qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.4.3/qwen_audio_jev-0.4.3-py3-none-any.whl#sha256=521877abb021641cac13bf81a6e20321911dc457c6b9df810142a167e9985dc9"
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy --local-dir crema-joy
python crema-joy/score_joy.py recording.wav
```

To reuse a previously downloaded complete Tiny checkpoint offline, run `python crema-joy/score_joy.py --base /path/to/original-Tiny recording.wav`. Add `--device cuda:0` for one BF16-capable NVIDIA GPU. The script prints one JSON line per WAV with the model probability in `listener_vote`. [Runnable example](score_joy.py)

For Python, start in the downloaded `crema-joy` directory. This example reuses the same original SDK model and replaces its Noul weights in memory. Put a WAV at `../recording.wav` or change that file path.

```python
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from qwen_audio_jev.hf.inference import load_inference_model
from qwen_audio_jev.hf.processing_jev import JevProcessor
from score_joy import BASE, REVISION, QUESTION, apply_head, check_base

base = Path(snapshot_download(BASE, revision=REVISION))
check_base(base)
model = load_inference_model(base, "cpu").eval()
apply_head(model, Path("noul-head.safetensors"))  # updates model.jev_decision_head.noul
request = {"task": "noul", "question_id": "listener_vote", "question": QUESTION,
           "criteria": [0, 1], "audio": ["../recording.wav"], "audio_roles": ["input"]}
inputs = JevProcessor.from_pretrained(base, max_length=2048)(request)
with torch.inference_mode():
    print(model(**inputs).noul_logits[0].float().sigmoid().item())
```

Use this fixed non-streaming request. The SDK serializes the question identifier and expands `[0, 1]` into its standard true and false proposition descriptions. Rewording the proposition, changing the question ID or substituting an emotion changes the model input. The head was evaluated only with the question shown.

```json
{"task":"noul","question_id":"listener_vote","question":"Would a listener hearing only audio_0 describe the delivery as happy?","criteria":[0,1],"audio":["recording.wav"],"audio_roles":["input"]}
```

## Score with ONNX Runtime on CPU

The same 2,234-byte Noul head works with the community Tiny INT8 graphs. Follow the [Tiny ONNX setup](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/30d29739297447b296665f1e62e609c4c075ee41/docs/tiny-onnx.md) once. From the SDK checkout, download the three small files below. The request keeps the question and labels used during training.

```sh
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy decision-head.json noul-head.safetensors request.json --local-dir crema-joy
cp /path/to/your.wav crema-joy/recording.wav
python examples/tiny_onnx.py crema-joy/request.json --model-dir "$JEV_ONNX_MODEL" --decision-head crema-joy/decision-head.json
```

The probability is in `answers.listener_vote.noul`. At four CPU threads on an Apple M4, the tuned INT8 runtime returned 0.000143 for [the recording with 0/10 happy votes](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes/viewer/listening/test?row=0) and 0.338181 for [the recording with 9/10 happy votes](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes/viewer/listening/test?row=19). For those same clips the native FP32 runner returned 0.000119 and 0.332140. [Head descriptor](decision-head.json) · [Request](request.json)

## Held-out results

The experiment used 256 training clips from 72 actors and 64 validation clips from 9 other actors. FunASR trained the Noul head for three epochs using soft-target binary cross-entropy. Epoch 1 had the lowest validation loss. The primary test used 128 clips from 9 further actors with 1,156 audio-only responses. Actor 1001 contributed a separate eight-clip demonstration. The constant predictor uses the **256 training clips’ mean vote fraction**, 0.0598362. Each clip has equal weight in the mean squared error (MSE). Lower is better. [Split protocol](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes/blob/4ba2b6d6e71fe82308696bca7731a139155befb4/protocol/protocol.json) · [Training settings](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes/blob/4ba2b6d6e71fe82308696bca7731a139155befb4/evaluation/training.json) · [Test metrics](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes/blob/4ba2b6d6e71fe82308696bca7731a139155befb4/evaluation/metrics.json)

| Split | Original Tiny MSE | Training-mean MSE | Adapted Tiny MSE |
| --- | ---: | ---: | ---: |
| Test · 128 clips, 9 actors | 0.42362683 | 0.02650116 | **0.01577590** |
| Demo · 8 clips, actor 1001 | 0.41761783 | **0.03960494** | 0.04253268 |

The adapted head beat the constant on the test set. The constant had lower error on the demo actor. Both results concern acted English speech and the specified listening task. Applicability to spontaneous speech, other emotions or other listener populations has not been established. Overlap between CREMA-D and the original Tiny model’s pretraining data is unknown.

Select a recording below to hear the WAV and see all six listener-vote counts. The two clips illustrate the remaining error. The original and adapted columns below were computed on an NVIDIA L20Z in BF16. The final column uses this adapter on a two-thread Apple silicon CPU in FP32.

| CREMA-D recording | Happy votes | Original GPU | Adapted GPU | Adapted CPU |
| --- | ---: | ---: | ---: | ---: |
| [1031_TIE_SAD_XX](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes/viewer/listening/test?row=0) | 0/10 | 0.065605 | 0.000123 | 0.000119 |
| [1022_TAI_HAP_XX](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-CREMA-D-Listener-Votes/viewer/listening/test?row=19) | 9/10 | 0.997603 | 0.325092 | 0.332140 |

Adapter SHA-256: `6f536726d1a06b57f32b38535301b398ea79ca00d42c0e6cfb81b0c888bd0810`. The original weight shard has SHA-256 `72fbe9eac8c61e70bbb814a6cce835de8ce0e4f0a2b98d03f414bd2166f17560`. The example verifies the pinned export manifest, weight shard, configuration, tokenizer and frontend files before scoring.

## Credits and license

Adapted from the Qwen Audio Team’s original Jev-Tiny. The adapter weights are licensed under CC BY-NC-SA 4.0. CREMA-D was created by Houwei Cao, David G. Cooper, Michael K. Keutmann, Ruben C. Gur, Ani Nenkova and Ragini Verma. Its database is licensed under ODbL 1.0 and its individual contents under DbCL 1.0. [Adapter license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy/blob/main/LICENSE) · [Original corpus and voting protocol](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) · [Jev training recipe](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/4e36693ca22d642b117d4270db0e8a08ff11dae3/finetune/crema_d.md)
