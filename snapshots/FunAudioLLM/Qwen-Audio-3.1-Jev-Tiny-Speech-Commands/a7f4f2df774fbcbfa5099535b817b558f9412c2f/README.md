---
license: cc-by-nc-sa-4.0
library_name: transformers
pipeline_tag: audio-classification
base_model: FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny
base_model_relation: finetune
language: [en]
datasets:
- google/speech_commands
tags:
- keyword-spotting
- speech-commands
- funasr
- audio-classification
---

# Jev-Tiny for English speech commands

This Jev-Tiny checkpoint scores ten English words — down, go, left, no, off, on,
right, stop, up and yes — plus `silence` for background sound and `unknown` for
other speech. FunASR fine-tuned the Choice head using 768 examples. The encoder,
audio adaptor, language model and other decision heads retain their released weights.

[Compare the two models on your own recording](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=command-unknown) · [Listen to the twelve classes](https://qwenaudio.github.io/qwen-audio-jev/speech-commands/) · [Reproduce training in English](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/4ca7f60af4866d2e992acc5d490611b2b5798f03/finetune/speech_commands.md) · [中文微调指南](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/4ca7f60af4866d2e992acc5d490611b2b5798f03/finetune/speech_commands_zh.md)

## Hear a correction and a regression

<video controls preload="metadata" width="500" src="https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/resolve/main/media/speech-command-review.mp4"></video>

In this 16-second comparison, the speaker says *backward*, which is outside the ten commands. Original Tiny selects `up` and the adapted model selects `unknown`. A second speaker says *down*. Original Tiny identifies it, while the adapted model selects `silence`. The displayed percentages are the winning probabilities from the published BF16 evaluation.

[MP4 with English and Chinese captions](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands/resolve/main/media/speech-command-review.mp4) · [Hear the 25 regressions](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/regressed) · [Hear the 390 corrections](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/decision_changes/corrected)

The audio comes from Pete Warden and the Speech Commands contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The video adds pauses, captions and waveforms. [Original recordings and source notice](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/blob/9a2275ce09e59427fb79ba6bbff291448570628f/source/README.md)

## Classify a recording

Already have the original Tiny weights? The native SDK can apply this model’s 131,344-byte Choice head to that local base with `--decision-head`. The CPU example downloads the head and its descriptor, verifies them against the base, and scores a WAV. [Run the installed SDK example](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/319341a69274244da5ea15256def4a62d47b1f62/examples/decision_heads/installed.md#speech-commands)

Install matching PyTorch and TorchAudio builds, `transformers==5.3.0`,
`accelerate` and FFmpeg. The standard Transformers pipeline runs on CPU with
the question, question ID and label order used for training already configured.
The checkpoint supplies Python model and feature-extractor code. You can pass
a local file path in place of the public recording URL.

```python
from transformers import pipeline

classify = pipeline(
    "audio-classification",
    model="FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands",
    trust_remote_code=True,
    device=-1,
    dtype="float32",
)
clip = "https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/resolve/9a2275ce09e59427fb79ba6bbff291448570628f/examples/yes.wav"
print(classify(clip, top_k=1))
```

The tested CPU result for this clip was `yes` with probability
0.9879. Use `top_k=None` for all twelve scores.
The model scores one complete clip at a time. The reported test recordings
are one second long. [Audio source](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/blob/9a2275ce09e59427fb79ba6bbff291448570628f/source/README.md)

## Use the INT8 model on CPU

The [CPU setup and inference guide](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/docs/tiny-onnx.md#classify-a-spoken-command-with-the-specialist) runs the specialist using the [community INT8 graphs](https://huggingface.co/ahmadw/Qwen-Audio-3.1-Jev-Tiny-ONNX-INT8/tree/cd8c9050f7287a2e173518183be47252e2ea4bd3) and this model's [128 KiB Choice head](adapters/choice.safetensors). The example uses ONNX Runtime and FFmpeg. If you already have the pinned graphs, the Choice head is the only additional model download.

The [portable head descriptor](adapters/decision-head.json) also lets the standard ONNX example apply these weights. With the [Tiny ONNX environment](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/30d29739297447b296665f1e62e609c4c075ee41/docs/tiny-onnx.md) set up, run the bundled 12-label request from the SDK checkout:

```sh
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands adapters/decision-head.json adapters/choice.safetensors --local-dir speech-commands
python examples/tiny_onnx.py examples/tasks/speech_command/demo.json --model-dir "$JEV_ONNX_MODEL" --decision-head speech-commands/adapters/decision-head.json
```

Both CPU models were evaluated on all 4,890 official test paths with ONNX Runtime 1.32.0, four intra-op threads and an Apple M4. A false command is one of the ten named words winning on a background or other-word recording. The last column counts matching top labels between each CPU model and its corresponding native BF16 evaluation.

| ONNX model | Accuracy | Macro-F1 | False commands on background | False commands on other words | Agreement with native BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Tiny | 4,045 / 4,890 (82.72%) | 78.67% | 251 / 408 | 387 / 408 | 4,759 / 4,890 |
| Speech Commands specialist | 4,408 / 4,890 (90.14%) | 89.21% | 24 / 408 | 192 / 408 | 4,809 / 4,890 |

The new head corrected 384 original ONNX errors and introduced 21 errors on previously correct recordings. For batch evaluation the models shared the audio encoder output and the fixed question prefix. On 42 selected recordings, all 1,008 probabilities exactly matched separate runs of the standard original and specialist inference paths.

CPU thread count affected this INT8 graph. With the same original model and audio, two intra-op threads gave 4,048 correct decisions and four threads gave 4,045. The winning label changed on 22 recordings. The largest probability difference was 0.06622. Separate uncached calls at both settings reproduced all 576 probabilities on 24 recordings, including all 22 with different winners. [Original two-thread probabilities](evaluation/onnx/original-two-threads.jsonl) · [Changed paths and four-thread results](evaluation/onnx/metrics.json)

Two recordings illustrate how the runtime can change a decision. On [a speaker saying *down*](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/default/test?row=869), the native specialist selects `down` and the ONNX specialist selects `no`. On [a speaker saying *on*](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/viewer/default/test?row=2940), the native specialist selects `up` and the ONNX specialist selects `on`. These are the first target-word examples in test order for each direction of change.

[Both ONNX probability vectors per test path](evaluation/onnx/paired-predictions.jsonl) · [Metrics and both 12-by-12 confusion matrices](evaluation/onnx/metrics.json) · [Reference labels and audio row numbers, joined by path](evaluation/by-clip.csv) · [Runtime source](https://huggingface.co/spaces/ahmadw/Qwen-Audio-Jev-Tiny-ONNX/tree/fbee0b143da67aad8238cfe509b9d156460b8bb4)

## Evaluation

Both models answered the same fixed question once per WAV on one GPU in BF16.
The dedicated Speech Commands v0.02 test set contains 4,890 official paths with
4,769 distinct WAV hashes. Counts below use the official paths. The operating
rule selects the highest-probability label, with no extra threshold.

| Measure | Original Tiny | Fine-tuned Tiny |
| --- | ---: | ---: |
| Correct across all 12 classes | 4,046 / 4,890 (82.74%) | 4,411 / 4,890 (90.20%) |
| Macro-F1, all 12 classes | 78.50% | 89.21% |
| Correct among ten target words | 3,897 / 4,074 | 3,900 / 4,074 |
| Background clips classified as a target word | 265 / 408 | 24 / 408 |
| Other words classified as a target word | 389 / 408 | 188 / 408 |
| Correctly selected `silence` | 143 / 408 | 384 / 408 |
| Correctly selected `unknown` | 6 / 408 | 127 / 408 |

Compared on the same test paths, fine-tuning corrected **390** of
the original errors and introduced **25** errors on previously
correct predictions. The CSV's `viewer_row` locates the original audio in the
public dataset. Count a false command when one of the ten named words wins
on a background or other-word clip. False activations per hour on a continuous
microphone stream have not been measured. The public baseline motivated this
adaptation study. Its test recordings were excluded from training and
validation. Overlap with Tiny's original pretraining data is unknown.
[Per-clip comparison](evaluation/by-clip.csv) · [All adapted probabilities](evaluation/predictions.jsonl) · [Per-class counts and metrics](evaluation/paired.json) · [Original predictions and audio](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test/tree/9a2275ce09e59427fb79ba6bbff291448570628f)

### How reliable is the winning probability?

Each recording contributes one decision. The table compares the winning probability with the observed fraction correct across ten equal-width confidence bins. The expected calibration error (ECE) weights each bin by its number of recordings. The multiclass Brier score uses all twelve probabilities and ranges from 0 to 2. Lower values are better for both metrics.

| Model and runtime | Mean confidence | Accuracy | ECE (percentage points) | Multiclass Brier |
| --- | ---: | ---: | ---: | ---: |
| Original · BF16 | 83.03% | 82.74% | 2.20 | 0.2205 |
| Fine-tuned · BF16 | 89.26% | 90.20% | 0.95 | 0.1385 |
| Original · INT8 ONNX | 82.99% | 82.72% | 2.65 | 0.2215 |
| Fine-tuned · INT8 ONNX | 89.30% | 90.14% | 1.04 | 0.1395 |

![Reliability diagram for the original and fine-tuned BF16 models, with the number of recordings in each confidence bin.](media/reliability.png)

The original BF16 model assigned 40% to under 50% confidence to 159 decisions. It got 43 right (27.0%). The fine-tuned BF16 model assigned at least 90% confidence to 3,692 decisions and missed 22. The results describe this mix of commands, other words and background recordings. Confidence can change with the microphone, class frequency or question. No post-training probability calibration was fitted for this report.

[All 40 bins and pinned raw scores](evaluation/calibration.json) · [Run the same check on your own labeled recordings](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/2e082579fa51727bcb474b10f92bf71c6d8abaee/benchmark/README.md#check-choice-confidence-against-observed-accuracy)

## Training

The speech clips came from the publisher's full [Speech Commands v0.02](https://huggingface.co/datasets/google/speech_commands) archive and used its training and validation partitions. The separate [12-class test archive](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Speech-Commands-v2-Test) was used only for evaluation.

The default recipe samples 64 examples per class for training and 16 for
validation. The 538 selected training speakers, 105 validation speakers and
239 speakers in the dedicated test archive are disjoint. The preparer also
checks the original split lists and hashes the 16 kHz PCM after padding to one
second. All 25 out-of-vocabulary words are represented in the training sample.
The 64 training and 16 validation background examples are generated white
noise, filtered noise and hum, using independent seeds. Generalization to
real background sound is evaluated on the dedicated test set.

Training used one GPU, a frozen backbone, AdamW with learning rate 0.0001,
a batch size of one, seed 42 and three epochs. FunASR selected the checkpoint
with the lowest validation loss on 192 examples. The validation losses were
0.39922, 0.36382, 0.35272 in epoch order. Epoch 3 was exported.
All 390 model tensors were checked against the
released base model. Only the Choice projection's weight and bias changed.
The full exported model tensor file is included, along with the two tensors
alone for the Space comparison. The Space applies both heads to a shared
decision state. CPU comparisons and the BF16 table can differ slightly.
[Exact data membership](training/protocol.json) · [Training and inference settings](training/run-protocol.json) · [Checkpoint selection](training/selection.json) · [Native FunASR export hashes](training/native-export.json) · [Benchmark environment](evaluation/predictions.run.json)

## Sources and terms

The [Qwen-Audio-Jev paper](https://arxiv.org/abs/2610.21614) describes the underlying audio decision architecture. The command-word adaptation and test results above are a subsequent experiment.

The weights are derived from the [original Jev-Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)
and distributed under the same [CC BY-NC-SA 4.0 license](LICENSE). The original
software notices accompany this release. The speech recordings were collected
by Pete Warden and the Speech Commands contributors under CC BY 4.0. This
repository includes membership manifests and original notices. The data
preparer downloads no files on its own. [Speech Commands paper](https://arxiv.org/abs/1804.03209) · [Recording license](training/source/LICENSE) · [Training code](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/3efcab3fe5ab683ebf8cfce6266a276f303db19c/finetune/speech_commands.md)
