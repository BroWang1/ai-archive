---
license: cc-by-nc-sa-4.0
base_model: FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny
base_model_relation: adapter
datasets:
- PolyAI/minds14
language:
- en
tags:
- audio-classification
- spoken-language-understanding
- intent-classification
- speech
- funasr
- qwen-audio-jev
---

# Jev-Tiny for spoken banking intents

Which of 14 banking requests does the caller make? This checkpoint contains the **131,392-byte Choice head** trained with FunASR on 397 English recordings from the en-US portion of MInDS-14. It takes one audio clip and returns a probability for each intent. The original Tiny encoder and language model are frozen. [Base model](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d) · [SDK](https://github.com/QwenAudio/Qwen-Audio-Jev)

**[Compare the two heads in your browser](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=minds14-banking)**. Play the caller asking to change an address or upload your own clip. The demo runs both heads on the same recording and shows all 14 probabilities.

## Results by recording locale

We reserved 83 en-US clips for choosing the training epoch, then ran the original model and the selected head on the same 1,329 held-out clips. Every en-GB and en-AU recording is in the test set. The last column counts individual clips that changed from wrong to correct and from correct to wrong.

| Recording locale | Test clips | Original correct | Adapted correct | Macro-F1, original → adapted | Corrected / regressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| en-US | 83 | 61 (73.5%) | 71 (85.5%) | 0.735 → 0.867 | 11 / 1 |
| en-GB | 592 | 412 (69.6%) | 464 (78.4%) | 0.685 → 0.781 | 61 / 9 |
| en-AU | 654 | 476 (72.8%) | 546 (83.5%) | 0.709 → 0.829 | 75 / 5 |

The source publishes one split named `train` per locale. The partitions above are specific to this experiment. IDs and decoded waveforms are disjoint across partitions. Speaker identity, the speakers’ accents and overlap with the base model’s pretraining are unknown. Every recording in the test has one of the 14 labels. Calls outside these categories and live banking traffic require separate evaluation. [Hear a direct-debit regression and browse all 1,329 scored calls](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-MInDS14-Intent-Evaluation/viewer/default/test?row=521) · [Per-clip results](evaluation/per-recording.csv) · [Per-class recall, macro-F1 and log loss](evaluation/metrics.json) · [All probabilities](evaluation/paired.jsonl)

The adapted head recognized fewer `direct_debit` examples in each locale, including four fewer in en-GB. The metrics measure agreement with the dataset labels. For instance, an en-US caller asks for a direct deposit, and the source assigns the label `direct_debit`. [Hear the source recording, row 345](https://huggingface.co/datasets/PolyAI/minds14/viewer/en-US/train?row=345)

## Try one recording on CPU

Use Python 3.12 with compatible PyTorch and TorchAudio builds. The commands below use CPU inference. The first run downloads about 1.73 GiB of base weights.

```sh
python -m pip install 'torch==2.10.0' 'torchaudio==2.10.0'
python -m pip install 'qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.4.2/qwen_audio_jev-0.4.2-py3-none-any.whl'
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-MInDS14-en-US --local-dir minds14-head
python minds14-head/classify_call.py minds14-head/example.wav
python minds14-head/classify_call.py minds14-head/example.wav --original
```

The included caller asks about changing an address. You can listen to the [original en-AU recording, row 238](https://huggingface.co/datasets/PolyAI/minds14/viewer/en-AU/train?row=238) and substitute your own audio path. The example preserves PolyAI's original WAV bytes under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Both commands use the same [question and ordered candidate list](request.json). For one supported CUDA GPU, add `--gpus 1`.

## Run the same head with ONNX Runtime on CPU

Already using the community Tiny INT8 graphs? Apply this model’s [131,392-byte Choice head](choice.safetensors) directly with the [SDK’s ONNX example](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/30d29739297447b296665f1e62e609c4c075ee41/docs/tiny-onnx.md). Use the 14 candidates and question in [request.json](request.json). The model directory keeps its original weights.

On 1,329 held-out calls, the INT8 runtime matched the dataset intent on **953 (71.7%)** with the original head and **1,088 (81.9%)** with the tuned head. The tuned INT8 and native BF16 runs chose the same intent on 1,281 calls. [Listen to the 48 disagreements and compare both distributions](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-MInDS14-Intent-Evaluation/viewer/runtime_disagreements/test). These measurements used ONNX Runtime 1.32.0 on an Apple M4 with four CPU threads. [Run and reproduce the comparison](evaluation/onnx/README.md) · [All paired INT8 probabilities](evaluation/onnx/paired.jsonl)

## Reproduce the evaluation

The training and scoring commands, pinned source revisions and input hashes are in the [reproduction guide](evaluation/README.md). Only en-US validation loss determined the selected checkpoint, epoch 3 of three. The input contains the waveform, a fixed question and the ordered classes. Transcripts and file IDs are excluded from the model prompt.

The output classes in order are `abroad`, `address`, `app_error`, `atm_limit`, `balance`, `business_loan`, `card_issues`, `cash_deposit`, `direct_debit`, `freeze`, `high_value_payment`, `joint_account`, `latest_transactions`, `pay_bill`.

Daniela Gerz and colleagues collected MInDS-14. Its source recordings are available under CC BY 4.0. The derived weights use the original Tiny model's CC BY-NC-SA 4.0 license. [MInDS-14 dataset](https://huggingface.co/datasets/PolyAI/minds14) · [Dataset paper](https://arxiv.org/abs/2104.08524) · [Qwen-Audio-Jev technical report](https://arxiv.org/abs/2610.21614)
