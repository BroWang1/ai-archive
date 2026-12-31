# Integrated Token2wav

This package contains the Step-Audio2 FM/frontend, original HiFT for whole
utterances, and the trained CosyVoice3 causal vocoder for streaming. Routing is
fixed by API: `__call__` uses original HiFT; `stream` uses causal CV3.
It ships inside the MiniCPM-o model directory; no sibling source
checkout or minicpmo-utils/stepaudio2 wheel is required. Python dependencies
remain PyTorch, torchaudio, s3tokenizer, onnxruntime, numpy, scipy, librosa,
einops, PyYAML and hyperpyyaml.

`MiniCPMO.init_tts()` loads this package from the delivered model directory.
Hugging Face's flat dynamic-module copier does not copy package directories, so
checkpoint staging must retain the `token2wav/` directory alongside the model
Python files. The production benchmark and humaneval staging helpers do this.

## Sources And License

- Step-Audio2 commit: 76e272b56c3917a8d7188f18bbb5a65dfc8a0845.
- CosyVoice commit: 9559344eeaced1da2103c3ffa7d3bf82608bb107.
- `t2w_*.py` comes from Step-Audio2/cosyvoice2 and flashcosyvoice/utils/audio.py.
  `decoder_dit.py` and `upsample_encoder_v2.py` are named `t2w_dit.py` and
  `t2w_upsample_encoder.py` here.
- `cv3_*.py` comes from CosyVoice's hifigan/{generator,f0_predictor},
  transformer/{convolution,activation}, and utils/common.py.
- `bounded_vocoder.py` comes from the validated
  `CosyVoice-main/examples/bhht/cosyvoice3_hift/local/bounded_vocoder.py`.
  Only its imports are changed to use this package's CV3 modules.
- `original_hift.py` and `original_hift_layers.py` come from Step-Audio2's
  flashcosyvoice/modules/hifigan.py and hifigan_components/layers.py.
- Those modules retain their computations and copyright headers; import paths
  are relative to this package. The adapter resolves YAML object tags locally
  with a structured parser and skips training-only discriminator construction.
- Both upstream root LICENSE files are byte-identical Apache-2.0 texts. One
  copy is retained as `LICENSE` (SHA256
  c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4).
  The installed minicpmo-utils 1.0.6 metadata also declares Apache-2.0, but its
  RECORD contains no LICENSE/NOTICE entry. This package retains the upstream
  license text because the source itself is redistributed.

## Weights

All decoder weights are regular files in `../assets/token2wav_causal_vocoder/`.
`assets` is a tracked absolute symlink to
`/user/shangchuxiang/code/MiniCPM-o-4_6/local_assets`.
The `local_assets/` directory contains model weights and the original media
resources. `/local_assets/` is Git-ignored; Git stores only the symlink.
Other checkouts on the same filesystem can reuse this absolute target.
When relocating the resources, update the symlink to their new absolute path.
`SHA256SUMS` records each file's hash.

| File | Source |
| --- | --- |
| speech_tokenizer_v2_25hz.onnx, campplus.onnx, flow.yaml, flow.pt | Step-Audio2/Step-Audio-2-mini/token2wav |
| hift.pt, config.yaml | cv3_fmax8000_full_utterance_from135k/checkpoints/step_00190000 |
| hift_original.pt | Original assets/token2wav/hift.pt, byte-identical to Step-Audio2/Step-Audio-2-mini/token2wav/hift.pt |

The hift.pt SHA256 is
70997e384cb034fa9a33c875f357e4f3809defb46116fabed8ae31d57e9a02ec.
The config.yaml SHA256 is
0155f981b7c79c698addad540c2255ce6b7d3706c6467ed70e17456879d1cd39.
The hift_original.pt SHA256 is
3386cc880324d4e98e05987b99107f49e40ed925b8ecc87c1f4939432d429879.
The loader checks 80 mel bins, 24 kHz, 480 samples per frame and fmax=8000,
then loads FM and both vocoders strictly. Original HiFT is loaded on the first
whole-utterance call and is never used by `stream`.

## FM Cache

`estimator_att_cache` is the FM DiT estimator's attention KV cache, separately
stored for ODE timesteps. Official Step-Audio2 retains the prompt plus the
latest 100 generated mel frames (2 seconds). Git blame attributes this to
b1c7c9d6471b6903851218c3dfa0214dff380bf2, `added stream support`, 2025-09-04;
the commit does not describe it as a bug fix.

The adapter follows the wheel's `bug fix - 20260107` retention policy to prevent
unbounded Conformer cache growth and position-embedding mismatch: after each FM
call, retain the complete prompt plus the latest 100 generated mel frames (2 s).
A normal 50-frame call therefore uses at most prompt + 100 history + 50 current
frames, then stores at most prompt + 100 frames for the next call. Final chunks
consume every incoming token and apply the same cache limit.
`CONFORMER_HISTORY_FRAMES = 100` is the only adapter-level Conformer length
setting; there is no separate prompt or total-input length guard.

Official Step-Audio2 does not trim Conformer history; its streaming position
table is initially sized for 5000 frames and is not extended for accumulated
history. Before the first history trim, FM matches the unmodified official path.
Afterward, it uses the shorter local context and can differ from full-history FM.

The two cache layouts are trimmed separately: token-rate layers store two copies
of the token cache, while upsampled layers store mel-rate frames. The adapter
preserves the prompt and latest history in each layout, then repacks them.
Directly slicing the packed tensor as in the wheel does not preserve both copies.

The existing benchmark noise-offset correction is separate and remains in
duplex_runner.py. The FM modules here keep the official noise-offset calculation.

## Streaming

- Prompt-cache setup appends the prompt's first three tokens, as in Step-Audio2.
  Non-final blocks contain fresh tokens plus three real lookahead tokens.
  There is no synthetic 4218 prefix or minimum-length token padding.
- The first non-final waveform retains 3840 zero samples (160 ms), compensating
  the causal vocoder's eight delayed mel frames. A normal 25-token flush returns
  24000 samples. The duplex force-flush threshold remains 10 buffered tokens;
  a short non-final unit is left-padded to 24000 samples. For example, a first
  flush of 10 tokens has 7 fresh tokens: 120 ms of emitted speech, 160 ms of
  initial compensation, and 720 ms of additional duplex padding.
- Duplex retains the original scheduling order: consume normal/force-flush
  blocks, then finalize the remaining tokens in the same unit. Only one call
  has `last_chunk=True`; all resulting PCM is concatenated in that unit.
- Duplex TTS generates at most 25 new audio tokens per unit (one second at
  25 Hz). The normal 28-token decoder input includes three lookahead tokens
  retained from buffering. The adapter sends each input block to FM once;
  it does not repartition blocks using an output-sample budget.
- A final call immediately releases the vocoder's pending 160 ms, just as
  original HiFT stops withholding overlap on its final call. It does not wait
  for another block. The unit also consumes any retained lookahead tokens.
  With three retained tokens and 25 new final tokens, both paths return 30720
  samples (1.28 s): a normal 24000-sample block plus a final 6720-sample block,
  concatenated before the public return. The extra 280 ms is pending content
  from earlier units. A short final unit is not padded or followed by a separate
  tail-only return. A final-only decoder call adds no startup silence.
- MiniCPMO's simplex token producer is resumed after its final token yield to
  commit KV, text and turn state before returning final audio. A final token
  marker followed by the end sentinel does not trigger duplicate finalization.
- Whole-utterance non-stream synthesis uses the original HiFT in a single call;
  it does not use the trained causal vocoder or streaming fade/overlap.
- `return_waveform=True` retains `speech.cpu().numpy()` before clipping and
  quantization. Duplex retains its original int16 PCM-to-float conversion.

FM produces only the new mel block using its caches. The streaming CV3 vocoder
passes that block to `BoundedVocoder`; it no longer accumulates the whole mel
prefix. The learned generator and F0 layers and checkpoint remain unchanged.
The vocoder uses the same bounded algorithm evaluated on the 190k model's full
SeedTTS zh/en and BH-HT-202506 reconstruction sets:

- Retained mel: at most 39 frames; retained source: at most 36 frames.
- Internal blocks: at most 16 fresh mel frames. Temporary mel/source buffers:
  at most 55/52 frames; F0 input: at most 27 frames; decoder input: at most 52.
- F0 prediction remains FP64. Excitation uses FP64 cumsum over at most 16
  frames, carrying nine phases modulo one cycle; phase is not reset per block.
- Noise reads the original fixed table at the absolute sample offset, wrapping
  at its end. The table does not grow with duration.
- All state needed for continuation is in the tensor-only `hift_cache_dict`,
  including mel/source offsets, phase, emitted samples, final and first-chunk
  flags. Existing MiniCPM snapshot/restore and turn resets remain supported.

This replaces the previous full-prefix streaming path without an optional
switch. Public chunk boundaries, startup silence, same-call final tail and
float/PCM conversion stay as described above. Whole-utterance synthesis still
uses the original HiFT. The caller's input/output arrays and FM state are
separate from the bounded vocoder buffers.

## Validation

Tests and artifacts live outside this delivered model directory, in
`omni_TTS_Benchmark/tests/token2wav/` and its `claude_tmp/` directory.
From the benchmark root:

```bash
python -m unittest discover -s tests/token2wav -p test_token2wav_causal_vocoder.py -v
python -m unittest discover -s tests/token2wav -p test_bounded_vocoder.py -v
python tests/token2wav/validate_token2wav_integration.py \
  --official-root /path/to/Step-Audio2 \
  --data-root /path/to/seed_tts_testset \
  --out-dir claude_tmp/packaged_token2wav_validation
```

Set `MINICPM_O_ROOT` to validate a different delivered model directory.
