# Rate a WAV file with audio.cpp

This self-contained Q8_0 GGUF combines the original Jev-Tiny model and its trained NISQA Live Score head. The C++ runtime reads the WAV and runs the model on CPU. The GGUF includes the tokenizer and weights. The extra model download is 1,259,887,872 bytes. The [portable head](../decision-head.json) remains available for people who already have the original Tiny checkpoint.

## Run one recording

Use the [audio.cpp CPU build instructions](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/7456ff511b828b415c03430fae5a5f4461b24c9c/docs/tiny-cpu-gguf.md#build-the-cpu-runtime) for the pinned runtime, or use `audiocpp_cli` already built from [audio.cpp revision 6f2aa49](https://github.com/0xShug0/audio.cpp/tree/6f2aa494b0a129401d0b853b51b318d697c8e9b3). Put the executable on `PATH`, or set `AUDIOCPP_CLI` to its full path. The following commands need a POSIX shell and curl.

```sh
model_url=https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/resolve/main
curl -fL --retry 2 "$model_url/gguf/qwen-audio-3.1-jev-tiny-nisqa-live-q8_0.gguf" -o nisqa-live.gguf
curl -fL --retry 2 "$model_url/gguf/score.sh" -o score.sh
curl -fL --retry 2 "$model_url/example.wav" -o example.wav
sh score.sh nisqa-live.gguf example.wav
```

The result is printed after `custom_schema_output=`. Read `data.answers.quality.mapped_score` for a rating from 1 to 5. The five probabilities are keyed by the zero-based level index. In the distributed noise-impaired sample, 24 listeners averaged **1.375**. On the tested Apple M4, the trained Q8 model returned **3.310**. The clean reference sample, rated **4.750** by listeners, returned **3.885**. Replace `example.wav` with your own WAV for a new prediction. [Listen to both recordings](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=nisqa-live-score)

The expected SHA-256 of `nisqa-live.gguf` is `10f8df1bd947bcce6f4f5c09c5044ee7d2f9cd003d57d8a5f50dc2df11f73579`. The weights retain the original Tiny CC BY-NC-SA 4.0 terms. [Weight license](../LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Encoder license](LICENSE_MEGATRON.txt)

## How close are the C++ predictions?

All 232 NISQA LiveTalk recordings, including 200 phone or VoIP clips and 32 reference-condition clips, used the same question and five ordered levels. The clips represent eight German speakers. The C++ runs used four CPU threads. The original and trained weights were tested on an Apple M4. The same trained GGUF was also tested on an Intel Xeon Platinum 8558 running Linux x86-64. The native BF16 results are from the [original NVIDIA L20Z evaluation](../study/README.md).

| Model and runtime | Mean absolute error in 1–5 rating points ↓ | RMSE ↓ | Recording Spearman ↑ |
| --- | ---: | ---: | ---: |
| Original Tiny · native BF16 | 1.748 | 1.916 | 0.328 |
| Trained Score · native BF16 | 0.438 | 0.564 | 0.782 |
| Original Tiny · published community Q8 | 1.767 | 1.932 | 0.331 |
| Original Tiny · same-converter Q8 | 1.767 | 1.932 | 0.331 |
| Trained Score · Apple M4 Q8 | 0.431 | 0.557 | 0.784 |
| Trained Score · Linux x86-64 Q8 | 0.430 | 0.555 | 0.783 |

Using the same C++ converter and original Tiny weights, adapting the head moved 213 of 232 predictions closer to listeners, 19 further away and left 0 at the same distance. Across the native and Q8 runs of the tuned head, the mean absolute difference between predictions was 0.047 rating points, with a maximum of 0.329 on `c27_m4.wav`. Host, backend and quantization differ between those two runs.

With identical weights, audio, question, runtime revision and thread count, the two CPU builds differed by 0.021 rating points on average. The largest difference was 0.100 on `c12_m1.wav`. Their most probable level agreed on 225 of 232 clips. On the noisy sample they returned 3.267 (Linux) and 3.310 (M4). On the clean sample they returned 3.888 and 3.885. These measurements cover the two tested builds and hosts.

The same-converter control and this GGUF have 390 tensors with identical names, shapes and storage types. Only the two Score tensors changed. The separately distributed community Tiny Q8 has different quantized bytes in one additional language-model matrix. Both original Q8 files produced identical probabilities at all 1,160 test levels on this machine. [Per-file scores](by-file.csv) · [All four C++ probability distributions](predictions.jsonl) · [Converter pins and checksums](protocol.json)

## Reproduce the conversion and metrics

To recompute the table, place `analyze.py` beside `by-file.csv` and run `python analyze.py`. The metric script uses Python 3.12’s standard library.

To rerun the C++ evaluation, download the four Parquet shards containing the original audio. The extractor verifies every recording against the study’s SHA-256 list. Batch mode loads the model once and writes the returned predictions to a JSON manifest.

```sh
python -m pip install pyarrow huggingface_hub
hf download FunAudioLLM/Jev-NISQA-LIVETALK-Evaluation --repo-type dataset --revision 4daf229487d596418314fba9aa1fbdc4bd763dc7 --include 'data/*.parquet' --local-dir recordings
curl -fL "$model_url/gguf/extract_calls.py" -o extract_calls.py
curl -fL "$model_url/gguf/predictions.jsonl" -o predictions.jsonl
python extract_calls.py recordings/data test-wavs
sh score.sh nisqa-live.gguf --batch test-wavs my-predictions.json
```

For a fresh conversion, use a Python 3.12 environment with matching PyTorch and TorchAudio builds and the [released SDK 0.4.3 with its HF dependencies](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.4.3). Clone and build the pinned audio.cpp source with the instructions above. Also build its converter target, `cmake --build "$build_dir" --target audiocpp_gguf`. Assign `src_dir` and `build_dir` to the source and build directories for that checkout.

```sh
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir original-tiny
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live --revision 44048dff53a161e25160577a0824bc8c2974e3dd decision-head.json score.safetensors --local-dir head
curl -fL "$model_url/gguf/convert_head.py" -o convert_head.py
python convert_head.py --base original-tiny --head head/decision-head.json --audio-cpp "$src_dir" --converter "$build_dir/bin/audiocpp_gguf" --output rebuilt.gguf
```

Pass `--original-control` and choose a different output file to convert the original Tiny with the same converter. The conversion checks the base receipt and head hash before using the weights. On the measured ARM64 build, independent conversions reproduced both GGUF checksums. Differences across converter revisions or architectures can change quantized bytes.
