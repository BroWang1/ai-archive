---
license: apache-2.0
base_model: BAAI/Innata-0-WAM-RoboCasa365
base_model_relation: quantized
tags:
- robotics
- innata-0
- robocasa365
- quantized
- fp8
paper: 2611.30254
---

# Innata-0-WAM-RoboCasa365-FP8-SmoothQuant

A three-tower world action model for command-only manipulation in RoboCasa365,
quantized from the step 29,000 EMA weights. It takes a three-camera observation,
State16 and a task instruction, then predicts 16 native Control12 actions at
20 Hz. [Base checkpoint](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365) ·
[Project page](https://baai-eai.github.io/innata-0/) ·
[Technical report](https://arxiv.org/abs/2611.30254)

This recipe quantizes 324 feed-forward linear layers across the Understanding,
Video and Action towers. It uses E4M3 weights and activations, per-row weight
scales, dynamic per-row activation scaling and fast accumulation in TorchAO.
SmoothQuant uses `alpha = 0.75` and statistics collected from 96 Human300
inputs. Other layers retain their source precision.

## Serve the packed checkpoint

Check out the inference revision below, then set up the CUDA environment
and download the checkpoint and Wan2.2 VAE. The tested environment uses an
NVIDIA H100 80 GB, PyTorch 2.10.0 with CUDA 13 and TorchAO 0.16.0.
[Inference repository](https://github.com/baai-eai/innata-framework-inference) ·
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
git clone https://github.com/baai-eai/innata-framework-inference.git
cd innata-framework-inference
git checkout 0316af8e3efefcf91bbc82d45c94f3a37d9b31c4
uv sync --no-dev --group cu130
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cu130 'torchao==0.16.0+cu130'

MODEL=BAAI/Innata-0-WAM-RoboCasa365-FP8-SmoothQuant
MODEL_DIR="checkpoints/${MODEL##*/}"
hf download "$MODEL" --local-dir "$MODEL_DIR"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir checkpoints/wan22
WAN_VAE="$PWD/checkpoints/wan22/Wan2.2_VAE.pth"

CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cosmos_framework.scripts.serve_release_wam \
  --checkpoint-path "$MODEL_DIR" --vae-path "$WAN_VAE" \
  --output-dir outputs/robocasa-fp8-packed --port 8000 \
  --sampling-mode dmd2-euler-1v1a --cuda-graphs
```

The runtime uses `innata_quantization.json` to load the packed weights and
scales. The `/generate` request requires `num_steps: 1` and `guidance: 1.0`
in this mode. Read the action chunk from `outputs[0].content.action`.
[Request example](https://github.com/baai-eai/innata-framework-inference/blob/0316af8e3efefcf91bbc82d45c94f3a37d9b31c4/docs/quantization.md#send-an-action-request)

## Quantize from BF16 at service startup

To reproduce the evaluated recipe, start a separate service from the base
checkpoint and point it to the bundled calibration statistics.

```bash
BASE=checkpoints/Innata-0-WAM-RoboCasa365
hf download BAAI/Innata-0-WAM-RoboCasa365 \
  --revision b5fbe70a7647cdcee071cc9ee545232ec9b92879 --local-dir "$BASE"

CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cosmos_framework.scripts.serve_release_wam \
  --checkpoint-path "$BASE" --vae-path "$WAN_VAE" \
  --output-dir outputs/robocasa-fp8-runtime --port 8000 \
  --sampling-mode dmd2-euler-1v1a --cuda-graphs \
  --quantization-method fp8 --fp8-granularity per_row \
  --fp8-weight-dtype e4m3 --fp8-activation-dtype e4m3 --fp8-fast-accum \
  --smoothquant-statistics "$MODEL_DIR/calibration/mixed96-1v1a.stats.json" \
  --smoothquant-alpha 0.75
```

## Evaluation

The runtime recipe achieved **57.00% (1,425/2,500)** on the frozen RoboCasa365
Target50 closed-loop benchmark. The 29k BF16 archive achieved 57.32%
(1,433/2,500) under the same protocol. Evaluation used one joint Euler
forward per action chunk, CFG 1, video shift 5 for Atomic-Seen and 8 for both
Composite groups, and action shift 3.

| Policy | Atomic-Seen /900 | Composite-Seen /800 | Composite-Unseen /800 | Overall |
| --- | ---: | ---: | ---: | ---: |
| BF16 archive | 773 | 410 | 250 | 57.32% |
| FP8 SmoothQuant | 773 | 399 | 253 | 57.00% |

On a matched request replay with one request in flight per H100, the
BF16-to-FP8 conversion service peaked at **34,405 MiB at startup** and
**25,501 MiB in steady state**, compared with 33,717 and 34,923 MiB for BF16.
Warm throughput was **3.38 action chunks/s**, compared with 3.09 for BF16.
The replay used 12 held-out requests with one warmup pass and two measured
passes, CUDA Graphs enabled and no simulator. These figures measure the
service that converts BF16 at startup. [Measurement details](https://github.com/baai-eai/innata-framework-inference/blob/0316af8e3efefcf91bbc82d45c94f3a37d9b31c4/docs/quantization.md#h100-replay-measurements)

### Packed checkpoint replay

On the same 12-input H100 replay, the packed checkpoint matched all
6,912 action values from 36 request pairs with the startup-conversion
recipe. Peak startup device memory was 22,775 MiB for packed loading
and 34,405 MiB for startup conversion. [Aggregate receipt](evaluation/robocasa-target50.json)

The package includes an [aggregate evaluation receipt](evaluation/robocasa-target50.json) and file checksums in [SHA256SUMS](SHA256SUMS).

## License and use

The checkpoint weights use Apache License 2.0. The inference code, data,
tokenizer, simulator and VAE have separate terms. Use the benchmark's camera,
state and controller conventions when evaluating this policy.
[Base checkpoint and license](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365)
