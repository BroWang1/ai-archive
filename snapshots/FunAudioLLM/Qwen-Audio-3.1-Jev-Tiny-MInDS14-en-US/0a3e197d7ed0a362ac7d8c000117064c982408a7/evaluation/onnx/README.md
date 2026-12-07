# Apply the MInDS-14 Choice head to Tiny INT8

Reuse the community Tiny INT8 graphs and supply the same compact head used with the native model. For one call, start at the SDK’s [ONNX CPU setup and banking example](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/30d29739297447b296665f1e62e609c4c075ee41/docs/tiny-onnx.md). The example includes the graph and runtime revisions, an audio download and the expected request format. FunASR trained the head on 397 en-US recordings. A separate set of 83 en-US recordings determined the training epoch. All en-GB and en-AU calls were reserved for evaluation.

## Compare all 1,329 held-out calls

| Source locale | Calls | INT8 original correct | INT8 tuned correct | Corrected / regressed by tuning | Tuned INT8 and BF16 chose the same intent |
| --- | ---: | ---: | ---: | ---: | ---: |
| en-US | 83 | 61 (73.5%) | 71 (85.5%) | 10 / 0 | 83 / 83 |
| en-GB | 592 | 413 (69.8%) | 472 (79.7%) | 66 / 7 | 572 / 592 |
| en-AU | 654 | 479 (73.2%) | 545 (83.3%) | 73 / 7 | 626 / 654 |
| All | 1,329 | 953 (71.7%) | 1,088 (81.9%) | 149 / 14 | 1,281 / 1,329 |

Run on one Apple M4 using ONNX Runtime 1.32.0, CPUExecutionProvider and four intra-op threads. Each pair used the same waveform, question ID, question text and ordered 14 candidates. The combined row weights each recording equally. Correctness means agreement with the MInDS-14 label. INT8 and BF16 can disagree on a recording. For example, on [this app_error call](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-MInDS14-Intent-Evaluation/viewer/runtime_disagreements/test?row=24), the tuned BF16 run chose `app_error` and the tuned INT8 run chose `balance`. The viewer plays the original audio and shows both sets of probabilities. [Listen to all 48 disagreements](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-MInDS14-Intent-Evaluation/viewer/runtime_disagreements/test). [INT8 per-call probabilities](paired.jsonl) · [INT8 metrics and probability differences](metrics.json) · [Source recordings and native results](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-MInDS14-Intent-Evaluation)

Among recordings labeled `latest_transactions`, the original INT8 head got 89 of 100 correct and the tuned head got 82. Per-intent counts for all 14 labels and each locale are included in [metrics.json](metrics.json).

## Reproduce

Start in a Qwen-Audio-Jev checkout at [the tested revision](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/30d29739297447b296665f1e62e609c4c075ee41). Complete the [ONNX CPU setup](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/30d29739297447b296665f1e62e609c4c075ee41/docs/tiny-onnx.md) in that checkout and keep the same shell, including the community runtime on `PYTHONPATH` and the pinned graph directory in `JEV_ONNX_MODEL`. Download this head, its question and the evaluation script. The script fetches only the three evaluation Parquet shards from the pinned listening dataset.

```sh
python -m pip install pyarrow==24.0.0
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-MInDS14-en-US decision-head.json choice.safetensors request.json evaluation/onnx/score_calls.py --local-dir minds14-head
PYTHONPATH="$PWD:$PYTHONPATH" python minds14-head/evaluation/onnx/score_calls.py --model-dir "$JEV_ONNX_MODEL" --head-dir minds14-head --output minds14-first3.jsonl --max-calls 3
PYTHONPATH="$PWD:$PYTHONPATH" python minds14-head/evaluation/onnx/score_calls.py --model-dir "$JEV_ONNX_MODEL" --head-dir minds14-head --output minds14-int8.jsonl
```

Each output row has the source recording ID, locale, reference intent and two named probability distributions. The script reports the number of correct decisions and agreements with the corresponding native head. The CPU, thread count and runtime version can affect individual decisions. No training examples or transcripts enter the model prompt. [Native training and split protocol](../README.md)
