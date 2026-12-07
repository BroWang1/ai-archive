---
license: apache-2.0
language:
- en
- zh
base_model: Qwen/Qwen3-Omni-30B-A3B-Instruct
tags:
- speech-recognition
- audio
- tool-use
- search-asr
---

# Search-ASR

**Training Speech Agents to Search for Entity-Aware Speech Recognition**

[Code](https://github.com/QwenAudio/Search-ASR) · [Deployment](https://github.com/QwenAudio/Search-ASR/blob/main/examples/search_asr/README.md) · [Evaluation](https://github.com/QwenAudio/Search-ASR/blob/main/examples/search_asr/evaluation/PAPER_EVAL.md)

Search-ASR learns to search the Web, verify uncertain entity spellings, and
transcribe emerging and long-tail entities faithfully to the audio.

## Listen, search, verify

![Figure 1: Direct ASR, hotword retrieval, and Search-ASR](assets/figure1.png)

*Figure 1 from the paper: resolve entity spellings using acoustic cues, context,
and retrieved evidence.*

### Inference walkthrough

![Search-ASR inference trajectory](assets/trajectory-demo.gif)

*Paper trajectory replay: one Web query resolves “Quin 3.8 Max” to “Qwen 3.8-Max”.
Timing is illustrative. [Interactive audio demo](https://github.com/QwenAudio/Search-ASR/blob/main/examples/search_asr/docs/TRAJECTORY_DEMO.md).*

## Results

**53.1% lower English WER · 25.5% lower Chinese CER** relative to Qwen3-Omni,
as reported in the paper on 498 English and 395 Chinese utterances.

![Table 1: Entity-focused ASR results from the paper](assets/table1.png)

*Original paper results, not a new evaluation of this upload. Closed-source
systems were evaluated in September 2026.*

## Get started

From the [code repository](https://github.com/QwenAudio/Search-ASR) root:

```bash
python -m pip install huggingface_hub
hf download FunAudioLLM/Search-ASR --local-dir runtime/search-asr
```

Follow the
[deployment guide](https://github.com/QwenAudio/Search-ASR/blob/main/examples/search_asr/README.md)
to launch the model with search tools; weights alone do not enable Web search.
The code README provides a pinned model revision.

<details>
<summary>Evaluation and release notes</summary>

- Paper protocol: `MODE=legacy_empty_rag` on server and client; empty RAG,
  Serper Web search, 7 turns, up to 3 calls per tool. A Serper key is required;
  startup makes one billable preflight request.
- `entity_strict_recall`: case-insensitive exact substring matching after
  normalization, without fuzzy or semantic matching. See the
  [evaluation guide](https://github.com/QwenAudio/Search-ASR/blob/main/examples/search_asr/evaluation/PAPER_EVAL.md).
- Includes the final BF16 checkpoint, tokenizer, chat template, and configuration.
  Private training data, reward plugins, synthesis pipelines, and internal RAG
  are not included. Output is text; live search results can vary or be incorrect.

</details>

## License

Model weights: [Apache-2.0](LICENSE). Companion code: Apache-2.0;
benchmarks: CC BY 4.0. Bundled third-party components retain their own licenses.
