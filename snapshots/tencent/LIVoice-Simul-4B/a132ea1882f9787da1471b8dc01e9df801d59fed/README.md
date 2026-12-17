---
language:
  - zh
  - en
  - ja
  - ko
license: apache-2.0
base_model:
  - Qwen/Qwen3.5-4B
  - Qwen/Qwen3-0.6B
  - mistralai/Voxtral-Mini-4B-Realtime-2602
tags:
  - simultaneous-translation
  - speech-to-speech-translation
  - streaming
  - audio-to-audio
  - multilingual
extra_gated_eu_disallowed: true
---

<!-- Before publishing:
     1. Enable Gated access in the Hugging Face repository Settings; extra_gated_eu_disallowed only takes effect when the repository is gated. -->

<div align="center">

<img src="assets/livoice-logo.png" alt="LIVoice" width="280" />

<h1 align="center">LIVoice-Simul-4B</h1>

<p><strong>Listen · Translate · Speak, All at Once</strong></p>
<p>end-to-end streaming speech-to-speech simultaneous translation</p>

<p align="center">
  <a href="https://huggingface.co/tencent/LIVoice-Simul-4B/blob/main/README_ZH.md">简体中文</a> · <strong>English</strong>
</p>

</div>

## Introduction

**LIVoice-Simul-4B** is a set of merged weights for end-to-end streaming speech-to-speech simultaneous translation between Chinese, English, Japanese, and Korean (10 translation directions). The model consumes source speech chunk by chunk, decides on its own when to translate, and generates target-language text together with 24 kHz speech conditioned on the source speaker's voice.

"4B" refers to the Thinker backbone (Qwen3.5-4B); the Talker uses a 0.6B architecture. This repository contains the model weights only. The inference code and the real-time WebSocket server are published in a separate code repository (see [How to use](#how-to-use)).

## Model Description

**LIVoice-Simul-4B** is built for real-time cross-lingual voice communication. It covers four languages (Chinese, English, Japanese, and Korean), 5 language pairs, and 10 translation directions, and is jointly optimized for translation quality, latency, fluency of the translated speech, and preservation of the source voice.

The model connects a streaming audio encoder (Voxtral), a Thinker, a Talker, and a CosyVoice3 vocoder into a single end-to-end streaming simultaneous translation pipeline. It consumes input chunk by chunk, decides on its own whether to wait or translate, and produces target-language text and speech step by step.

| Component | Base / implementation | Parameters | Role |
| :--- | :--- | :---: | :--- |
| Audio Encoder | Audio tower / projector of Voxtral-Mini-4B-Realtime-2602 | — | Encodes source speech into representations the model can use |
| Thinker | Qwen3.5-4B (32 layers, 2560d, 24 Gated DeltaNet layers + 8 gated full-attention layers), fine-tuned for simultaneous interpretation | 4.21B | Streaming policy decisions and target-language text generation |
| Talker | Qwen3-0.6B architecture (28 layers), fine-tuned for simultaneous interpretation | 0.47B | Converts text into speech tokens |
| Vocoder | CosyVoice3 · Flow + HiFT | — | Decodes speech tokens into 24 kHz waveforms |
| Speaker Encoder | `campplus.onnx` | — | Extracts the source speaker embedding online for voice transfer |

- **Streaming decisions**: the input is fed in 1920 ms steps by default (640 ms / 1280 ms / 1920 ms / 2560 ms are supported), and the quality-latency trade-off can be tuned through the write threshold.
- **Text and speech outputs**: translated text and 24 kHz speech are generated together, with step-by-step events recorded.

> **Scope**: "4B" refers to the Thinker backbone size, not the total number of parameters of the full system; 1920 ms is the input step, not the end-to-end latency.

## Repository Contents

This repository provides **a single merged, self-contained weight directory** (about 14 GB). The Thinker (Qwen3.5-4B), the Talker, the Voxtral audio tower, and the vocoder (Flow / HiFT) weights are all packed into this one directory. Point `--model_dir` at the directory to run inference; no component needs to be downloaded or merged separately.

| Path | Contents |
| :--- | :--- |
| `config.json` | Model configuration |
| `model.safetensors`, `model.safetensors.index.json` | Merged model weights and the shard index |
| `voxtral_processor_config.json` | Voxtral audio processor configuration |
| `speech_decoder/cosyvoice3.yaml` | Vocoder configuration |
| `speech_decoder/flow.pt`, `speech_decoder/hift.pt` | Flow and HiFT vocoder weights |
| `speech_decoder/manifest.json` | Vocoder file manifest |

This directory already includes `speech_decoder/campplus.onnx` and `speech_decoder/speech_tokenizer_v3.onnx`. If you need to obtain them separately, download them from [FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) and place them in the `speech_decoder/` directory.

## Supported Languages and Directions

| Language pair | Directions |
| :--- | :--- |
| Chinese ↔ English | Chinese → English, English → Chinese |
| Chinese ↔ Japanese | Chinese → Japanese, Japanese → Chinese |
| Chinese ↔ Korean | Chinese → Korean, Korean → Chinese |
| English ↔ Japanese | English → Japanese, Japanese → English |
| English ↔ Korean | English → Korean, Korean → English |

Target language codes: `zh` (Chinese), `en` (English), `ja` (Japanese), `ko` (Korean).

## How to Use

### Download the Weights

This is a gated repository, so you need to request and be granted access first. Once approved, download the weights locally:

```bash
hf download tencent/LIVoice-Simul-4B --local-dir checkpoints/streaming_si_4b/merged
```

### Offline Sentence-Level Inference

The inference code and installation instructions are in the code repository: <https://github.com/Tencent/LIVoice-Simul>. After installing the dependencies as described in its README, run the following from the root of the code repository:

```bash
python scripts/infer_offline.py \
    --model_dir checkpoints/streaming_si_4b/merged \
    --audio source.wav --tgt_lang ja --out_dir out --chunk_ms 1920 --write_threshold 0.2
```


Default parameters: --chunk_ms defaults to 1920 (640ms/1280ms/1920ms/2560ms are supported). The recommended --write_threshold is no WRITE threshold for Chinese–English and 0.2 for other pairs (omit it to fall back to argmax decisions)

### Real-Time Service

The code repository provides a real-time WebSocket server. A single BF16-capable NVIDIA GPU uses these weights to serve one real-time interpretation session:

```bash
python -m inference.realtime_server --model-dir checkpoints/streaming_si_4b/merged
```

## Evaluation

The results below are for **LIVoice-Simul-4B** on the ten FLEURS directions across Chinese, English, Japanese, and Korean. The comparison systems are **Qwen3.8-LiveTranslate** (`qwen3.8-livetranslate-flash-realtime`), **GPT-Realtime-Translate** (OpenAI `gpt-realtime-translate`), and **Doubao Simultaneous Interpretation 2.0** (`Seed-LiveInterpret 2.0`).

4B uses 1920 ms chunks; no `--write_threshold` (argmax decisions) on the Chinese-English directions, and `--write_threshold 0.2` on the Japanese and Korean directions. First-audio latency is measured computation-aware locally for this model and end to end, including network and server time, for the comparison systems, so the two are not strictly equivalent. The comparison systems were evaluated on 2026-11-03.

### FLEURS ten-direction overview

<img src="assets/eval/fig1-fleurs-overview.png" alt="FLEURS overview: ASR-BLEU, ASR-COMET, median first-audio latency, and GAP averaged by target language" width="840" />

FLEURS overview. Panels (a)-(f) show mean quality scores and median first-audio latency; (a)-(c) cover only the two Chinese-English directions and (d)-(f) the other eight. Panels (g)-(j) show GAP (seconds / 100 characters, lower is better) on the FLEURS portion of FluentS2STBench, averaged by target language. Seed LiveInterpret 2.0 covers only Chinese-English, so its two GAP values (en→zh 2.4967, zh→en 0.7761) are excluded from the group means.

On the two Chinese-English directions, 4B starts earlier than Qwen3.8-LiveTranslate and Seed LiveInterpret 2.0 (4.369 s), while its ASR-BLEU and ASR-COMET are below the highest of the three. On the other eight directions, 4B has the lowest first-audio latency (4.808 s); its ASR-BLEU and ASR-COMET are above GPT-Realtime-Translate and below Qwen3.8-LiveTranslate. For GAP, Qwen3.8-LiveTranslate is lower for Chinese, English, and Japanese targets, and 4B is lowest for Korean targets (1.464).

### FLEURS by direction

<img src="assets/eval/fig4-fleurs-by-direction.png" alt="FLEURS bubble charts by direction: median first-audio latency on the x-axis, ASR-COMET on the y-axis, bubble area is GAP" width="840" />

FLEURS results by translation direction. Each panel is one direction: bubbles farther left have lower median first-audio latency, higher bubbles have higher ASR-COMET, and bubble area is proportional to GAP, so smaller bubbles mean less excess silence. All panels share the same scales. Seed LiveInterpret 2.0 covers only Chinese-English.

4B starts earlier than Qwen3.8-LiveTranslate, which achieves the highest ASR-COMET, on all ten directions. Compared with GPT-Realtime-Translate, 4B has higher ASR-COMET and lower GAP on all ten directions and starts earlier on seven of them.

## Limitations and Usage Notes

- The model covers only the 10 translation directions between Chinese, English, Japanese, and Korean. Its performance on other languages is not guaranteed.
- There is a trade-off between translation quality, latency, and fluency, and actual performance depends on inference parameters such as `--chunk_ms` and `--write_threshold`.
- The evaluation results above are measurements taken at a specific point in time against specific versions of the comparison systems, and do not represent the model's performance in every scenario.
- The model can generate translated speech in the source speaker's voice. Do not use it to imitate or clone someone's voice without the speaker's consent.
- Simultaneous speech translation output can be wrong. Please verify translations manually in high-stakes settings.

## License

The weights of this model are released under the **Apache License 2.0**, the same license as the `LICENSE` file in the inference code repository. As stated in that `LICENSE`, LIVoice-Simul (training code, inference code, parameters, and weights) **is not intended for use within the European Union**; the `extra_gated_eu_disallowed` metadata in this model card corresponds to that restriction.

This model is built on the following base models. Use of the base model weights is subject to their respective licenses and terms:

| Base model | Official page |
| :--- | :--- |
| Qwen3-0.6B | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) |
| Qwen3.5-4B | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |
| Voxtral-Mini-4B-Realtime-2602 | [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) |
| CosyVoice3 | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) |

## Contributors

LIVoice-Simul was built by:

Hao Guo, Wenqiang Liu, Zeyang Song, Haoming Li, Yangjing Zhou, Zihan Li, Zezhong Jin, Zaitian Wang, Jin Li, Aokai Hao, Junyao Yang, Zhaoyu Wang, Boyu Di, Zegao Yu, Xinyu Yang, Songqing Yang, Xiaoping Lei, Yuchen Song, Yucheng Huang, Junxuan Huang, Haiman Situ, Hao Fu, Liang Wang, Ruidong Wang, Zeng Zhao

## Citing LIVoice-Simul-4B

If you find LIVoice-Simul-4B useful, please cite:

```bibtex
@misc{LIVoice-Simul,
  title  = {LIVoice-Simul Technical Report: 0.6B and 4B End-to-End Streaming Speech-to-Speech Simultaneous Translation Models},
  author = {Hao Guo and Wenqiang Liu and Zeyang Song and Haoming Li and Yangjing Zhou and Zihan Li and Zezhong Jin and Zaitian Wang and Jin Li and Aokai Hao and Junyao Yang and Zhaoyu Wang and Boyu Di and Zegao Yu and Xinyu Yang and Songqing Yang and Xiaoping Lei and Yuchen Song and Yucheng Huang and Junxuan Huang and Haiman Situ and Hao Fu and Liang Wang and Ruidong Wang and Zeng Zhao},
  year   = {2026},
  month  = {Dec},
  url    = {https://arxiv.org/pdf/2612.26159}
}
```
