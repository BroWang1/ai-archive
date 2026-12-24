---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
language:
- en
- zh
tags:
- ncp
- next-concept-prediction
- custom_code
- blender
- code-generation
- 3dcodebench
---

# Sage-NCP-Preview-9B-Blender

[Base](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base) · [Instruct](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Instruct) · [Agent](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Agent) · **[Blender](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Blender)** · [All checkpoints](https://huggingface.co/collections/internlm/sage-ncp-preview-9b-6b2b82c737ef6b5d09c34811)

[Overview](#model-overview) · [Text to 3D](#text-to-3d-with-blender-50) · [LMDeploy](#inference-with-lmdeploy) · [vLLM](#inference-with-vllm) · [Run 3DCodeBench](#run-3dcodebench) · [Architecture](#architecture) · [Single-GPU inference](#single-gpu-inference) · [Training data](#training-data) · [3DCodeBench](#benchmark-results) · [Additional runs](#additional-runs) · [Citation](#citation) · [License](#license)

## Model Overview

**Sage-NCP-Preview-9B-Blender** turns a description of an object into a standalone Python script for the **Blender 5.0 API**. To construct the geometry, review the script and run it in a fresh Blender scene. The [quick start](#quick-start) uses the 3DCodeBench system prompt with thinking disabled.

In the original [3DCodeBench evaluation](#3dcodebench) with vLLM Ascend, scripts ran successfully on **173 of 212 tasks (81.60%)**. Of those, **172** produced valid geometry. See [sampling and retries](#main-comparison) for the evaluation conditions.

All four models share the same dense [Next Concept Prediction (NCP) architecture](#architecture), with **8.9 billion parameters** and BF16 weights.

| Model | Main use | Prompt and thinking mode | Context (tokens) |
|---|---|---|---:|
| [Base](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base) | Text generation and further training | Plain text without a chat template | 8,192 |
| [Instruct](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Instruct) | Chat, mathematics, coding, and tool use | Direct answers by default, optional thinking | 262,144 |
| [Agent](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Agent) | Multi-step tasks that involve tools | Thinking enabled by default | 262,144 |
| **[Blender](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Blender)** | Python scripts for Blender 5.0 | 3DCodeBench system prompt with thinking disabled | 262,144 |

## Text to 3D with Blender 5.0

Describe **one object or a coherent assembly** in the user message. Include its shape, proportions, and details such as the number of slats, the curvature of a handle, or the taper of a leg. Keep the original [3DCodeBench system prompt](./text_to_3d_system_prompt.txt) in the system message and **disable thinking**. The expected output is plain Python without Markdown fences or commentary.

### Quick start

After [installing LMDeploy](#inference-with-lmdeploy), run the following command from this model directory. Change only the description to create a different object.

```bash
python examples/run_lmdeploy.py \
  --prompt "A wooden dining chair with a slightly curved backrest, five narrow vertical slats, a rounded rectangular seat, and four tapered legs." \
  --output object.py
```

The example reads the bundled system prompt, generates one response, checks its Python syntax, and writes the unmodified response to a new file. **Review the script before running it.** The syntax check cannot verify Blender compatibility or behavior. In a fresh Blender 5.0 scene, open `object.py` in the Text Editor and choose **Run Script**. The script may clear the current scene. It should leave the untextured object at the origin without rendering or saving a file.

### Recommended settings

| Setting | Value |
|---|---|
| Target | Blender 5.0 Python API |
| Thinking | `enable_thinking=False` |
| Sampling | `do_sample=True`, `temperature=0.3`, `top_p=1.0`, `top_k=0` |
| Maximum new tokens | 32,768 |
| Chat turn terminator | <code>&lt;&#124;im_end&#124;&gt;</code> (token ID `248046`) |
| Context budget for 3DCodeBench | 34,048 tokens, including the formatted input |

The benchmark budget leaves **1,280 tokens** for the system prompt, description, and chat template when reserving all 32,768 output tokens. For longer descriptions, increase `--session-len` if memory permits or reduce `--max-new-tokens`. The checkpoint supports up to 262,144 tokens.

### Prompt format

The [bundled prompt](./text_to_3d_system_prompt.txt) contains the full [3DCodeBench instructions](https://github.com/gaoypeng/3dcodebench/blob/ed9b49432de0b9c0ef3cadcb242f121edfc5acb4/prompts/text_to_3d_system_prompt.txt). For the Transformers example, run the following snippets in order from the model directory. If you already have `tokenizer` and `model`, start with the prompt below.

<details>
<summary>Load the local checkpoint with Transformers</summary>

The optional Transformers reference implementation requires a separate Python 3.12 environment with a BF16-capable CUDA GPU. Install `torch==2.9.1 transformers==5.18.0 accelerate==1.12.0 flash-linear-attention==0.5.1 fla-core==0.5.1` with pip in that environment. Use the [LMDeploy setup](#inference-with-lmdeploy) for benchmarking. Review the bundled Python files before enabling `trust_remote_code=True`, which runs the checkpoint's custom model code.

The reference model enables Transformer Engine and FlashAttention 3 by default. If you installed only the listed dependencies, run these commands in the same shell before starting Python to use the PyTorch alternatives.

```bash
export SAGE_NCP_GDN_TE_OUT_NORM=0 SAGE_NCP_MLA_TE_INPUT_NORM=0
export SAGE_NCP_TE_MLA_PROJ=0 SAGE_NCP_TE_MLP_FC1=0 SAGE_NCP_TE_FINAL_NORM=0
export SAGE_NCP_FA3=0 SAGE_NCP_TE_RMS=0 SAGE_NCP_COMPILE_CROSS_ROUTER=0
```

```python
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = str(Path.cwd())
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    trust_remote_code=True,
    local_files_only=True,
    dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
).eval()
```

Transformers may report `model.concept_vq_pred_norm.weight` as an unexpected key. This tensor is used only during training. Both inference implementations omit it.

</details>

Read the system prompt from disk and change only `description` for a new object.

```python
from pathlib import Path

system_prompt = Path("text_to_3d_system_prompt.txt").read_text(encoding="utf-8").strip()
description = (
    "A wooden dining chair with a slightly curved backrest, five narrow vertical "
    "slats, a rounded rectangular seat, and four tapered legs."
)
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": description},
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
stop_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
assert stop_id == 248046
```

<details>
<summary>Full 3DCodeBench system prompt for Blender 5.0</summary>

To embed the prompt directly, replace the line that reads `text_to_3d_system_prompt.txt` with this assignment.

````python
system_prompt = """You are a procedural 3D modeling expert. Given a natural-language description of a 3D object, you produce a single self-contained Python script that constructs the described object in Blender 5.0.

# Output format (HARD constraint — read carefully)

Your entire response will be saved verbatim into a `.py` file and executed by Blender 5.0. ANY non-Python content anywhere in the response will break that file. Treat this as a strict machine-to-machine contract, not a chat reply.

Your response MUST consist of nothing but Python source code. Specifically:

- Do NOT emit Markdown code fences anywhere — no opening ```python, no opening ```py, no opening ```, no closing ``` at the end. Not even one. Not even on a single line by itself.
- Do NOT prepend any prose ("Here is the code", "I will create", "This script generates", "Sure", etc.).
- Do NOT append any prose ("Hope this helps", "Let me know if", "Note that…", etc.).
- Do NOT include HTML/XML tags, bullet points, headings, or any formatting other than plain Python.
- The very first character of your response must be the first character of valid Python source (typically `i` of `import bpy`, or `#` of a top-level comment, or `"` of a module docstring).
- The very last character of your response must be the last character of the Python script (a closing parenthesis, a bare newline at end of file, etc.) — never a backtick.

Self-check before answering: if I save your response to `out.py` and run `python -c "import ast; ast.parse(open('out.py').read())"`, it must succeed without modification.

# Target environment

- Blender version: **5.0**. Use the Blender 5.0 Python API (`bpy`, `bmesh`, `mathutils`).
- The script will be executed via `blender --background --python <file>` or pasted into the Blender Text Editor.
- Allowed libraries (these are the ONLY libraries you may import):
  - Blender-bundled: `bpy`, `bmesh`, `mathutils`
  - Python stdlib: `math`, `random`, `itertools`, `collections`, `functools`, `dataclasses`, `enum`, `typing`
  - Numerical: `numpy`, `scipy`
- Do NOT import anything that requires network access, GUI interaction, or external file reads (no `os`, `sys.path` hacks, `requests`, `PIL`, `cv2`, etc.).

# Code requirements

- Produce ONE final 3D object (or coherent assembly) that corresponds to the description.
- Generate ONLY the described object — NO ground plane, NO backdrop, NO skybox, NO environmental props, NO decorative context. No grass under the chair, no pedestal beneath the figurine, no "studio floor" plane. After your script finishes, the scene must contain only your geometry, sitting at the origin.
- Push for as much geometric detail as the description warrants. If the prompt mentions ribs, slats, vents, handles, fins, scales, leaves, rivets, pleating, segmentation, or ornament, model them as real geometry rather than as flat surfaces with a label. Use subdivision surface, bevel, array, mirror, and screw modifiers when they are the right tool, and drop into `bmesh` for finer features. Aim for high fidelity but keep meshes within a few hundred thousand vertices — the renderer has a 240s budget per script.
- Prefer procedural construction: parametric loops, `bmesh` operators, modifiers, and array/mirror operations. Avoid hard-coded long vertex lists.
- At the start of the script, clear the default scene (delete the default cube, camera, and light if present) so that the output scene contains only your generated geometry.
- Leave geometry untextured.
- No need to save the `.blend` file. Do NOT trigger a render. Do NOT call `sys.exit` or `bpy.ops.wm.quit_blender`.
- If the description is ambiguous on dimensions, proportions, or stylistic details, choose reasonable defaults silently and proceed. Never ask clarifying questions.
- The script must terminate normally; final geometry must exist in `bpy.data.objects` when execution completes."""
````

</details>

### Generate a script with Transformers

Use the chat turn terminator as the stop token and decode only the generated continuation. The reference Transformers implementation processes a single unpadded prompt and recomputes the full prefix at each step. Long outputs can be slow.

```python
import ast

model.eval()
output = model.generate(
    **inputs,
    do_sample=True,
    temperature=0.3,
    top_p=1.0,
    top_k=0,
    max_new_tokens=32768,
    eos_token_id=stop_id,
    pad_token_id=tokenizer.pad_token_id,
    use_cache=False,
)
continuation = output[0, inputs.input_ids.shape[1]:]
script = tokenizer.decode(continuation, skip_special_tokens=True)
if not script.strip():
    raise ValueError("The model returned an empty script.")
ast.parse(script)
with Path("object.py").open("x", encoding="utf-8", newline="") as file:
    file.write(script)
```

Both examples make one attempt and leave any existing `object.py` untouched. The NCP evaluation on 3DCodeBench allowed up to three retries only for Python syntax errors. See the [reported retries](#main-comparison) for the actual counts.

## Inference with LMDeploy

Use the PyTorch backend from [InternLM/LMDeploy at `ac53d180`](https://github.com/InternLM/lmdeploy/tree/ac53d180ee4ada3cd349023b9f6814e8c3b1ae0e) on one BF16-capable CUDA GPU. The [bundled example](./examples/run_lmdeploy.py) uses TP 1, a batch size of one, and a prefill budget of 4,096 tokens per step. LMDeploy keeps the Gated DeltaNet recurrent state in FP32 by default.

### Installation

Use Linux x86-64, Git, Python 3.12, a CUDA 12.8 environment, and one BF16-capable GPU such as an H200. Start in the downloaded `Sage-NCP-Preview-9B-Blender` directory. For a Git LFS clone, run `git lfs pull` here first. Keep `tokenizer.json`, `model.safetensors.index.json`, and all five shards (`model-00001-of-00005.safetensors` through `model-00005-of-00005.safetensors`) together.

[requirements.txt](./requirements.txt) installs LMDeploy directly from the pinned Git commit along with PyTorch, FlashAttention 3 and the local evaluation dependencies. The benchmark uses the same environment. The commands below build the PyTorch backend only.

```bash
MODEL_DIR="$PWD"
WORK="$(dirname "$MODEL_DIR")"
python3.12 -m venv "$WORK/.venv-sage"
source "$WORK/.venv-sage/bin/activate"
python -m pip install --upgrade pip
GIT_LFS_SKIP_SMUDGE=1 DISABLE_TURBOMIND=1 python -m pip install -r "$MODEL_DIR/requirements.txt"
python -m pip check
python -c 'import torch; from flash_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache, get_scheduler_metadata'
```

LMDeploy is installed from source by the command above. Inference reads the local model directory directly with `trust_remote_code=False`. For compact KV caching on Hopper, the [pinned kernel guide](https://github.com/InternLM/lmdeploy/blob/ac53d180ee4ada3cd349023b9f6814e8c3b1ae0e/docs/en/advance/ncp.md#hopper-scaled-flashmla) explains how to obtain the optional NCP FlashMLA wheel. Without it the expanded KV cache needs more GPU memory. CuTe DSL is also optional.

### Load the Blender checkpoint

Run the preflight check without allocating GPU memory. The second command uses the GPU to generate the [dining chair](#quick-start).

```bash
cd "$MODEL_DIR"
python examples/run_lmdeploy.py --check-only
python examples/run_lmdeploy.py --output chair.py
```

The [example](./examples/run_lmdeploy.py) accepts an optional checkpoint directory as its first argument. It applies the chat template once and sends the result to LMDeploy with `do_preprocess=False`. It sets `<|im_end|>` as the explicit stop token. LMDeploy also honors the tokenizer's end-of-text token. The first sampling seed defaults to 42. Without `--output`, the example prints the response. It never executes generated code.

### Using the Python API

[LMDeploy at `ac53d180`](https://github.com/InternLM/lmdeploy/commit/ac53d180ee4ada3cd349023b9f6814e8c3b1ae0e) registers `model_type="sage_ncp"` and resolves `SageNCPForCausalLM` directly. Save the following example as a Python file in the model directory and run it there. The tokenizer applies the chat template once. Set `do_preprocess=False` to keep the formatted prompt unchanged.

```python
from pathlib import Path

from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline
from transformers import AutoTokenizer


def main():
    model_dir = str(Path.cwd())
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    system = Path("text_to_3d_system_prompt.txt").read_text(encoding="utf-8").strip()
    description = "A wooden chair with a curved back, five vertical slats and four tapered legs."
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": description}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    backend = PytorchEngineConfig(
        dtype="bfloat16", tp=1, max_batch_size=1, session_len=34048,
        max_prefill_token_num=4096, enable_prefix_caching=False,
    )
    sampling = GenerationConfig(
        do_sample=True, temperature=0.3, top_p=1.0, top_k=0,
        max_new_tokens=32768, random_seed=42, stop_token_ids=[248046],
    )
    with pipeline(model_dir, backend_config=backend, trust_remote_code=False) as pipe:
        response = pipe(prompt, gen_config=sampling, do_preprocess=False)
        print(response.text)


if __name__ == "__main__":
    main()
```

## Inference with vLLM

Sage-NCP support is under [upstream review in vLLM #77392](https://github.com/vllm-project/vllm/pull/77392). The [`feat/sage-ncp` branch](https://github.com/Nictheboy/vllm/tree/feat/sage-ncp) includes the changes from [#77389](https://github.com/vllm-project/vllm/pull/77389), [#77390](https://github.com/vllm-project/vllm/pull/77390), and [#77391](https://github.com/vllm-project/vllm/pull/77391). Choose one of the two installation commands below.

Use a separate Python 3.12 environment on Linux with Git and an NVIDIA Hopper GPU (H100 or H200) or newer. The [Sage-NCP implementation](https://github.com/Nictheboy/vllm/blob/feat/sage-ncp/vllm/models/sage_ncp/README.md) targets CUDA 12.8 or later. The [official precompiled wheel](https://wheels.vllm.ai/3392ed8b167c9afae37b7325d24c8cb2b3eb9206/cu132/vllm/) used here is built for **CUDA 13.2** (`cu132`). Check that your driver and PyTorch environment support this build. No local C++ or CUDA compilation is required.

We verified configuration loading with Transformers 5.27.1. If Transformers 5.18.0 reports a missing `shift_tokens` value, install `transformers==5.27.1` in the vLLM environment. Keep the original checkpoint configuration.

**Install with pip**

```bash
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=3392ed8b167c9afae37b7325d24c8cb2b3eb9206 \
python -m pip install "git+https://github.com/Nictheboy/vllm.git@feat/sage-ncp"
```

**Or install with uv**

```bash
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=3392ed8b167c9afae37b7325d24c8cb2b3eb9206 \
uv pip install "git+https://github.com/Nictheboy/vllm.git@feat/sage-ncp"
```

**Offline inference in Python**

Use the bundled 3DCodeBench system prompt and turn thinking off. This example reserves 1,280 tokens for the formatted input and up to 32,768 for the Blender 5.0 script. Review the generated code before running it in Blender.

```python
from pathlib import Path

from huggingface_hub import hf_hub_download
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    model_id = "internlm/Sage-NCP-Preview-9B-Blender"
    prompt_file = hf_hub_download(model_id, "text_to_3d_system_prompt.txt")
    system = Path(prompt_file).read_text(encoding="utf-8").strip()
    description = "A wooden chair with a curved back, five vertical slats and four tapered legs."
    llm = LLM(model=model_id, dtype="bfloat16", max_model_len=34048)
    outputs = llm.chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": description},
        ],
        chat_template_kwargs={"enable_thinking": False},
        sampling_params=SamplingParams(
            temperature=0.3, top_p=1.0, top_k=0, seed=42,
            max_tokens=32768, stop_token_ids=[248046],
        ),
    )
    result = outputs[0].outputs[0]
    if result.finish_reason == "length":
        raise RuntimeError("The script reached the token limit.")
    print(result.text)
```

For long generations, you can keep the GDN recurrent state in FP32 by passing `mamba_ssm_cache_dtype="float32"` to `LLM` or adding `--mamba-ssm-cache-dtype float32` to the server command. This uses more memory for the recurrent state and keeps model inference in BF16.

**OpenAI-compatible server**

Start this server after the offline script exits. Send the same system and user messages to `/v1/chat/completions`. Include `"chat_template_kwargs": {"enable_thinking": false}` and the sampling settings above in the JSON request. Use `internlm/Sage-NCP-Preview-9B-Blender` as the request’s `model`.

```bash
vllm serve internlm/Sage-NCP-Preview-9B-Blender \
    --dtype bfloat16 \
    --max-model-len 34048 \
    --host 127.0.0.1 \
    --port 8000
```

## Run 3DCodeBench

The [local adapter](./examples/run_3dcodebench.py) connects LMDeploy to the official [3DCodeBench runner](https://github.com/gaoypeng/3dcodebench/blob/ed9b49432de0b9c0ef3cadcb242f121edfc5acb4/core/runner.py). It uses the single-turn `text_to_3d` task and the `description` prompt. The model receives only the original system message and the category description. The benchmark checkout and its scoring code stay unmodified.

### Prepare the benchmark and Blender

Continue in the Python 3.12 environment above. Install [Blender 5.0](https://download.blender.org/release/Blender5.0/) separately and set `BLENDER` to its executable. The commands below assume the official Linux Blender archive. Blender runs scripts with its own Python 3.11. Install the same requirements file a second time with that interpreter. Its version markers select the geometry dependencies, including SciPy, Shapely, scikit-image and trimesh. The separate module directory keeps them out of the Blender installation.

```bash
cd "$MODEL_DIR"
export BLENDER=/path/to/blender-5.0.1-linux-x64/blender
export BLENDER_USER_SCRIPTS="$WORK/blender-sage-scripts"
BLENDER_PY="$(dirname "$BLENDER")/5.0/python/bin/python3.11"
mkdir -p "$BLENDER_USER_SCRIPTS/addons/modules"
"$BLENDER_PY" -m pip install --only-binary=:all: \
  --target "$BLENDER_USER_SCRIPTS/addons/modules" -r "$MODEL_DIR/requirements.txt"

BENCH="$WORK/3dcodebench"
git clone https://github.com/gaoypeng/3dcodebench.git "$BENCH"
git -C "$BENCH" checkout --detach ed9b49432de0b9c0ef3cadcb242f121edfc5acb4
python examples/run_3dcodebench.py --bench "$BENCH" download
python examples/run_3dcodebench.py --bench "$BENCH" check
```

`download` fetches only the [pinned 212 categories](https://huggingface.co/datasets/YipengGao/3DCodeBench/tree/b9ebb354234efcec00573e31917a07fe11603742/3DCodeBench) into `benchmark/categories/`. It verifies all 636 files and can resume missing downloads. `check` verifies the system prompt, the dataset digest, the weight headers and the token budget for every description. With `BLENDER` set, it also checks imports inside Blender. Keep both Blender environment variables set for scoring.

### Generate and score

Try one category first. The generation step loads the checkpoint once and saves Python scripts without running them. **Review the scripts before evaluating.** The evaluation step runs both generated and reference Python in Blender. Use an isolated worker without credentials or access to sensitive files. Some generated scripts write to `/workspace/run`. Give each Blender process a private writable scratch directory at that path. Cold CUDA kernel initialization can consume the render timeout, so warm up Cycles before a full GPU run.

```bash
SMOKE="$WORK/sage-foodbox"
python examples/run_3dcodebench.py --bench "$BENCH" generate --run "$SMOKE" --instances FoodBox_seed0
# Review the generated script before running the next command.
python examples/run_3dcodebench.py --bench "$BENCH" evaluate --run "$SMOKE"
```

Use a separate output directory for all 212 tasks. The full example below opts into the original Ascend scoring setup's **reference-only** fix for `FanCoral` and `ElkhornCoral`. The unmodified reference scripts can fail during geometry export. The flag replaces unit Gaussian disk jitter with uniform jitter in [−0.005, 0.005] in the two verified reference copies. It leaves the original dataset, generated scripts and executability score unchanged. The run records affected IDs in `evaluation.json` and `summary.json`. To use the untouched upstream references, omit `--fix-coral-references` on every evaluation command for that run. Choose the reference policy before the first evaluation. Rerun the same generation command to resume a partial run. The adapter checks the task list and settings before resuming. Use a new directory when changing the model or render settings.

```bash
RUN="$WORK/sage-3dcodebench-212"
python examples/run_3dcodebench.py --bench "$BENCH" generate --run "$RUN"
# Review the scripts before running Blender.
python examples/run_3dcodebench.py --bench "$BENCH" evaluate --run "$RUN" --workers 1 --fix-coral-references
cat "$RUN/summary.json"
```

- **Generation** uses a single local worker, thinking off, temperature 0.3, top-p 1.0, top-k 0, a 34,048-token session and at most 32,768 new tokens. The official runner cleans the response and parses it with Python's AST. Only syntax errors trigger up to three resamples. The adapter starts each task at seed 42 and increments it on each retry. It disables extra sweeps, render feedback and best-of selection.
- **Execution** uses the official renderer with four Cycles views, 512 × 512 pixels, 64 samples per view and a 240-second timeout per script. The official executability score counts `OK` render logs over all selected tasks, including tasks with no parseable output in the denominator.
- **Geometry** uses the official GLB exporter on both generated and reference scripts. The Chamfer scorer samples 8,192 surface points per mesh with seed 0 and reports fixed orientation and the minimum over four yaw rotations. `valid_geometry` counts valid mesh pairs. Reports include conditional and penalized means. A missing reference GLB stops scoring.

### Optional similarity metrics

To include all image and 3D embedding scores, enable `--vision` and `--uni3d` on the same run. The adapter reuses existing renders and GLBs. It renders reference views and exposes them under the `images/` directory expected by the vision scorers.

```bash
export UNI3D_REPO="$BENCH/external/Uni3D"
git clone --filter=blob:none --no-checkout https://github.com/baaivision/Uni3D.git "$UNI3D_REPO"
git -C "$UNI3D_REPO" sparse-checkout init --no-cone
git -C "$UNI3D_REPO" sparse-checkout set --no-cone '/models/' '/LICENSE'
git -C "$UNI3D_REPO" checkout --detach 64e03c3c42c196e8cb5ed03857810af9fc9ac39c
python examples/run_3dcodebench.py --bench "$BENCH" evaluate --run "$RUN" --fix-coral-references --vision --uni3d
```

These scorers need a GPU and separately downloaded encoder weights. Arrange access to [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and cache weights on a trusted machine before running offline. The other encoders are DINOv2 Large, SigLIP 2 SO400M NaFlex, Uni3D-Giant and OpenCLIP EVA02-E-14-plus. You can run either flag independently.

### Output files

| Path under the run directory | Contents |
|---|---|
| `run.json`, `generation.jsonl` | Source revisions, settings, selected categories and per-task records |
| `Sage-NCP-Preview-9B-Blender/<category>/` | Prompt, raw attempts, actual seeds, final script if parseable, runner log, renders and GLB |
| `references/` | Reference scripts, GLBs and optional reference views |
| `evaluation.json`, `steps.jsonl`, `summary.json` | Render settings, executed commands, execution rate, valid geometry and Chamfer scores |
| `Sage-NCP-Preview-9B-Blender/_metrics/` | Official per-metric JSON reports, including optional similarity scores |

We used vLLM Ascend for the [reported benchmark scores](#benchmark-results).

## Architecture

Sage learns to predict both the next token and a concept representation of the next four tokens. We call this second objective **Next Concept Prediction (NCP)**.

The encoder averages the hidden states of tokens 1–4 to form a concept. The predictor uses it to estimate the concept for tokens 5–8. The decoder uses that prediction to generate tokens 5–8 one at a time.

![The encoder pools four token states into one concept. The predictor estimates the next concept, which guides the decoder as it generates the next four tokens.](./assets/ncp-architecture.png)

For a 4,096-token prompt, each of the 16 concept predictor layers processes **1,024 positions**, 75% fewer than a token-level layer. The encoder and decoder still process every token.

| Module | Layers | Input |
|---|---:|---|
| Token encoder | 8 | One embedding per token |
| Concept predictor | 16 | One pooled state per four tokens |
| Token decoder | 8 | Token states and causally aligned concept predictions |

Each group of four layers contains three Gated DeltaNet layers followed by one Multi-head Latent Attention (MLA) layer. Learned residual connections mix states across layers and pass information from the encoder and predictor to the decoder.

The predictor uses 32 codebooks, each containing 128 vectors of dimension 128. A separate head scores the vectors in each codebook. The predictor uses the raw scores as weights and concatenates the 32 weighted sums to form a 4,096-dimensional concept vector.

| Property | Value |
|---|---|
| Parameters | 8.90B |
| Hidden / feed-forward dimensions | 4,096 / 12,288 |
| Gated DeltaNet | 16 query/key heads, 32 value heads, 128 dimensions per head |
| MLA | 24 heads, query rank 1,536, key/value rank 512 |
| Token embedding rows | 248,320 |
| Context window | 262,144 tokens |
| Position encoding | YaRN, 32× scaling from 8,192 tokens |
| Model class | `SageNCPForCausalLM` |
| Configuration class | `SageNCPConfig` |
| Model type | `sage_ncp` |

## Single-GPU Inference

The [LMDeploy example](#inference-with-lmdeploy) runs the Blender checkpoint in BF16 on one NVIDIA H200. For 3DCodeBench, it uses a **34,048-token session** within the model’s 262,144-token context window. It reserves 32,768 tokens for the script and 1,280 for the system prompt, description, and chat template.

For reference, the [Base checkpoint](https://huggingface.co/internlm/Sage-NCP-Preview-9B-Base#single-gpu-inference) decoded **2.60×** as fast as Qwen3.5-9B-Base and used **42.8 GiB** of peak GPU memory with 16 concurrent requests of 192K input tokens each. This H200 stress test extended the runtime limits for both base models. Throughput and memory use for Blender depend on the workload and serving configuration.

## Training Data

We fine-tuned the model on examples that pair natural language descriptions of objects, materials, and scenes with Blender Python scripts. The training data also included Blender API and add-on code, general Python examples, and other programming tasks.

## Benchmark Results

### 3DCodeBench

We evaluated all **212 tasks** with the description prompt in the original 3DCodeBench run on vLLM Ascend. **NCP** in the tables refers to Sage-NCP-Preview-9B-Blender. A task counts toward the execution rate if its final script ran successfully. We report valid geometry separately. The [LMDeploy instructions](#run-3dcodebench) describe how to run the benchmark with the released checkpoint.

#### Main comparison

With thinking off and a 32,768-token output limit, NCP produced scripts that ran successfully on **17 more tasks** than Qwen4-35B-A3B and **48 more** than Qwen3.8-27B. With xHigh thinking and a 131,072-token limit, Qwen4-35B-A3B produced 164 scripts that ran successfully. Temperatures and retry procedures varied across runs.

| Model | Thinking | Output cap (tokens) | Temp. | Passed / total | Execution rate ↑ | Valid geometries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **NCP** | Off | 32,768 | 0.3 | **173 / 212** | **81.60%** | **172** |
| Qwen3.8-27B | Off | 32,768 | 0 | 125 / 212 | 58.96% | 124 |
| Qwen4-35B-A3B | Off | 32,768 | 0 | 156 / 212 | 73.58% | 156 |
| Qwen3.8-27B | xHigh | 131,072 | 0 | 136 / 212 | 64.15% | 136 |
| Qwen4-35B-A3B | xHigh | 131,072 | 0 | 164 / 212 | 77.36% | 164 |

**Sampling and retries.** All five runs used the original system prompt, first-round seed 42, and `top_p=1`. The records leave `top_k` and `presence_penalty` unspecified. Temperatures in the tables are the requested values.

- **NCP** ran locally on vLLM Ascend. Two tasks had syntax errors and required three retries in total. We counted one final answer per task.
- We evaluated **Qwen3.8-27B** and **Qwen4-35B-A3B** via API calls.

#### Rendered views, geometry, and text alignment

NCP scored highest on both SigLIP 2 view comparisons and had the lowest CD at a fixed orientation and across four orientations. Qwen4-35B-A3B at xHigh scored highest on DINOv2, DINOv3, Uni3D, and both SigLIP 2 text–image measures. The four-orientation CD values were close for these two runs (0.191636 and 0.192221).

The columns follow the same order as the execution table. The 27B columns refer to Qwen3.8-27B and the 35B-A3B columns to Qwen4-35B-A3B. **Bold** marks the best score in each row within this group only. ↑ means higher is better and ↓ means lower is better. We display quality scores to six decimal places.

| Metric | NCP (Off) | 27B (Off) | 35B-A3B (Off) | 27B (xHigh) | 35B-A3B (xHigh) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINOv2, corresponding views ↑ | 0.336767 | 0.252051 | 0.348352 | 0.310236 | **0.378879** |
| DINOv2, best match ↑ | 0.346199 | 0.257648 | 0.357411 | 0.317989 | **0.388907** |
| DINOv3, corresponding views ↑ | 0.384108 | 0.284552 | 0.389484 | 0.352864 | **0.427364** |
| DINOv3, best match ↑ | 0.394303 | 0.290014 | 0.397932 | 0.360271 | **0.436749** |
| SigLIP 2, corresponding views ↑ | **0.650657** | 0.475521 | 0.599634 | 0.527865 | 0.636370 |
| SigLIP 2, best match ↑ | **0.655015** | 0.478228 | 0.603013 | 0.530946 | 0.640519 |
| CD, fixed orientation ↓ | **0.227761** | 0.414502 | 0.270448 | 0.358369 | 0.289805 |
| CD, minimum of four orientations ↓ | **0.191636** | 0.401133 | 0.244519 | 0.275200 | 0.192221 |
| Uni3D, shape similarity ↑ | 0.341353 | 0.238245 | 0.360936 | 0.319256 | **0.416056** |
| Uni3D, text–shape similarity ↑ | 0.185504 | 0.129764 | 0.182015 | 0.160947 | **0.210177** |
| SigLIP 2, mean text–image similarity ↑ | 0.128740 | 0.089816 | 0.125201 | 0.109464 | **0.141156** |
| SigLIP 2, maximum text–image similarity ↑ | 0.139141 | 0.098005 | 0.133859 | 0.118127 | **0.150421** |

- **Rendered views.** Corresponding-view scores compare matching camera views. Best-match scores use the closest matching views.
- **Geometry.** Fixed-orientation CD keeps the orientation unchanged. Four-orientation CD takes the minimum across four orientations. Interpret both alongside the number of valid geometries.
- **Text alignment.** Uni3D compares shapes with each other and with the text description. SigLIP 2 reports the mean and maximum text–image similarity across views.

### Additional runs

These **16 historical runs** used the same 212 tasks, original system prompt, and first-round seed 42. We disabled syntax-error retries for all 16. We report them separately because the retry policy and sampling settings differ from the main comparison.

Qwen3.8-27B reached its highest execution rate at Low with temperature 0 (163/212, 76.89%). Qwen4-35B-A3B at xHigh passed 164 tasks at both temperature 0 in the main comparison and temperature 1.0 here. The two runs yielded 164 and 163 valid geometries, respectively.

| Model | Thinking | Output cap (tokens) | Temp. | Passed / total | Execution rate ↑ | Valid geometries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | Off | 32,768 | 0 | 1 / 212 | 0.47% | 1 |
| Qwen3.5-9B | On | 131,072 | 0 | 3 / 212 | 1.42% | 3 |
| Qwen3.8-27B | Low | 131,072 | 0 | 163 / 212 | 76.89% | 163 |
| Qwen3.8-27B | Medium | 131,072 | 0 | 158 / 212 | 74.53% | 157 |
| Qwen4-35B-A3B | Low | 131,072 | 0 | 152 / 212 | 71.70% | 152 |
| Qwen4-35B-A3B | High | 131,072 | 0 | 162 / 212 | 76.42% | 162 |
| Qwen3.5-9B | Off | 131,072 | 0.7 | 1 / 212 | 0.47% | 1 |
| Qwen3.5-9B | On | 131,072 | 0.6 | 1 / 212 | 0.47% | 1 |
| Qwen3.8-27B | Off | 131,072 | 0.7 | 106 / 212 | 50.00% | 104 |
| Qwen3.8-27B | Low | 131,072 | 1.0 | 137 / 212 | 64.62% | 136 |
| Qwen3.8-27B | Medium | 131,072 | 1.0 | 126 / 212 | 59.43% | 125 |
| Qwen3.8-27B | xHigh | 131,072 | 1.0 | 128 / 212 | 60.38% | 128 |
| Qwen4-35B-A3B | Off | 131,072 | 0.7 | 137 / 212 | 64.62% | 137 |
| Qwen4-35B-A3B | Low | 131,072 | 1.0 | 147 / 212 | 69.34% | 147 |
| Qwen4-35B-A3B | High | 131,072 | 1.0 | 154 / 212 | 72.64% | 153 |
| Qwen4-35B-A3B | xHigh | 131,072 | 1.0 | 164 / 212 | 77.36% | 163 |

#### Sampling and completion notes

| Temperature | `top_p` | `top_k` | `presence_penalty` |
| ---: | ---: | ---: | ---: |
| 0 | 1 | — | — |
| 0.6 | 0.95 | 20 | 0.0 |
| 0.7 | 0.8 | 20 | 1.5 |
| 1.0 | 0.95 | 20 | 0.0 |

The table groups runs by requested temperature. A dash in either table in this section means the value was unreported. We used API calls for all supplemental Qwen runs.

The following counts show how many tasks reached the output limit or stopped early because of repetition, where reported.

| Model | Thinking | Temp. | Truncated at output limit | Stopped for repetition |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-9B | Off | 0 | 90 | — |
| Qwen3.5-9B | On | 0 | 77 | 7 |
| Qwen3.8-27B | Medium | 0 | 1 | — |
| Qwen3.5-9B | Off | 0.7 | — | 1 |
| Qwen3.5-9B | On | 0.6 | — | 65 |

A separate Qwen3.5-9B trial with thinking off, temperature 0, and a 131,072-token cap completed only 69 tasks. We excluded it from all tables.

#### Additional quality scores

Each row uses the same model, thinking setting, and requested temperature as the corresponding execution result above. The same metric definitions and directions apply.

<details>
<summary>DINOv2 and DINOv3 view similarity</summary>

| Model | Thinking | Temp. | DINOv2 corresponding ↑ | DINOv2 best ↑ | DINOv3 corresponding ↑ | DINOv3 best ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | Off | 0 | 0.001302 | 0.001339 | 0.001884 | 0.001911 |
| Qwen3.5-9B | On | 0 | 0.003410 | 0.003450 | 0.003497 | 0.003547 |
| Qwen3.8-27B | Low | 0 | 0.358013 | 0.365910 | 0.406215 | 0.414573 |
| Qwen3.8-27B | Medium | 0 | 0.338593 | 0.346551 | 0.385636 | 0.394323 |
| Qwen4-35B-A3B | Low | 0 | 0.348948 | 0.358885 | 0.386420 | 0.396669 |
| Qwen4-35B-A3B | High | 0 | 0.378887 | 0.388175 | 0.424393 | 0.435008 |
| Qwen3.5-9B | Off | 0.7 | 0.001306 | 0.001306 | 0.001447 | 0.001455 |
| Qwen3.5-9B | On | 0.6 | 0.001005 | 0.001019 | 0.001225 | 0.001230 |
| Qwen3.8-27B | Off | 0.7 | 0.220017 | 0.225023 | 0.248479 | 0.254380 |
| Qwen3.8-27B | Low | 1.0 | 0.283305 | 0.289926 | 0.319706 | 0.326982 |
| Qwen3.8-27B | Medium | 1.0 | 0.268529 | 0.273886 | 0.303699 | 0.310081 |
| Qwen3.8-27B | xHigh | 1.0 | 0.292520 | 0.297859 | 0.332660 | 0.339317 |
| Qwen4-35B-A3B | Off | 0.7 | 0.303692 | 0.311464 | 0.339579 | 0.347433 |
| Qwen4-35B-A3B | Low | 1.0 | 0.326140 | 0.334326 | 0.371377 | 0.380904 |
| Qwen4-35B-A3B | High | 1.0 | 0.360379 | 0.371749 | 0.396726 | 0.408041 |
| Qwen4-35B-A3B | xHigh | 1.0 | 0.374226 | 0.383990 | 0.413206 | 0.423358 |

</details>

<details>
<summary>SigLIP 2 view and text–image similarity</summary>

| Model | Thinking | Temp. | Corresponding views ↑ | Best match ↑ | Text–image mean ↑ | Text–image max ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | Off | 0 | 0.003423 | 0.003439 | 0.000518 | 0.000555 |
| Qwen3.5-9B | On | 0 | 0.010769 | 0.010815 | 0.001890 | 0.001958 |
| Qwen3.8-27B | Low | 0 | 0.631086 | 0.634924 | 0.122067 | 0.132486 |
| Qwen3.8-27B | Medium | 0 | 0.609018 | 0.612935 | 0.119759 | 0.130056 |
| Qwen4-35B-A3B | Low | 0 | 0.589298 | 0.593155 | 0.128175 | 0.136730 |
| Qwen4-35B-A3B | High | 0 | 0.631462 | 0.635264 | 0.139156 | 0.148099 |
| Qwen3.5-9B | Off | 0.7 | 0.003282 | 0.003293 | 0.000421 | 0.000438 |
| Qwen3.5-9B | On | 0.6 | 0.003406 | 0.003411 | 0.000389 | 0.000394 |
| Qwen3.8-27B | Off | 0.7 | 0.404125 | 0.406477 | 0.080424 | 0.087304 |
| Qwen3.8-27B | Low | 1.0 | 0.524751 | 0.527808 | 0.100456 | 0.109250 |
| Qwen3.8-27B | Medium | 1.0 | 0.484466 | 0.487417 | 0.094018 | 0.102270 |
| Qwen3.8-27B | xHigh | 1.0 | 0.497262 | 0.500391 | 0.107566 | 0.116059 |
| Qwen4-35B-A3B | Off | 0.7 | 0.527621 | 0.531241 | 0.111037 | 0.119626 |
| Qwen4-35B-A3B | Low | 1.0 | 0.569087 | 0.572238 | 0.122375 | 0.131180 |
| Qwen4-35B-A3B | High | 1.0 | 0.599029 | 0.603172 | 0.129627 | 0.138105 |
| Qwen4-35B-A3B | xHigh | 1.0 | 0.634939 | 0.638463 | 0.140041 | 0.149829 |

</details>

<details>
<summary>CD and Uni3D scores with valid geometry counts</summary>

**Coverage matters for CD.** Each Qwen3.5-9B run yielded valid geometry for only one or three of the 212 tasks. A low CD on so few outputs says little about performance across the full benchmark.

| Model | Thinking | Temp. | Valid geometries | Fixed CD ↓ | Min CD (4) ↓ | Uni3D shape ↑ | Uni3D text–shape ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | Off | 0 | 1 | 0.330335 | 0.329140 | 0.001098 | 0.000918 |
| Qwen3.5-9B | On | 0 | 3 | 0.094271 | 0.093020 | 0.003190 | 0.001969 |
| Qwen3.8-27B | Low | 0 | 163 | 0.325616 | 0.254868 | 0.352752 | 0.186511 |
| Qwen3.8-27B | Medium | 0 | 157 | 0.294426 | 0.271475 | 0.343143 | 0.178705 |
| Qwen4-35B-A3B | Low | 0 | 152 | 0.343966 | 0.237042 | 0.372816 | 0.193416 |
| Qwen4-35B-A3B | High | 0 | 162 | 0.266771 | 0.192165 | 0.410459 | 0.209133 |
| Qwen3.5-9B | Off | 0.7 | 1 | 0.166334 | 0.119564 | 0.000506 | 0.000868 |
| Qwen3.5-9B | On | 0.6 | 1 | 0.119737 | 0.119353 | 0.000965 | 0.000468 |
| Qwen3.8-27B | Off | 0.7 | 104 | 0.612285 | 0.602233 | 0.208168 | 0.114168 |
| Qwen3.8-27B | Low | 1.0 | 136 | 0.808401 | 0.781529 | 0.287547 | 0.156833 |
| Qwen3.8-27B | Medium | 1.0 | 125 | 0.589865 | 0.568763 | 0.262151 | 0.138398 |
| Qwen3.8-27B | xHigh | 1.0 | 128 | 0.382795 | 0.293741 | 0.311479 | 0.156360 |
| Qwen4-35B-A3B | Off | 0.7 | 137 | 0.385870 | 0.312457 | 0.318928 | 0.164031 |
| Qwen4-35B-A3B | Low | 1.0 | 147 | 0.391515 | 0.362784 | 0.348357 | 0.179239 |
| Qwen4-35B-A3B | High | 1.0 | 153 | 0.328809 | 0.227347 | 0.392693 | 0.196329 |
| Qwen4-35B-A3B | xHigh | 1.0 | 163 | 0.329062 | 0.218772 | 0.399578 | 0.205276 |

</details>

## Citation

For details on Next Concept Prediction, see the [NCP-ArchPreview technical report](https://arxiv.org/abs/2609.10715). Include the model revision when reporting results.

```bibtex
@misc{sage_ncp_preview_9b_blender,
  title = {{Sage-NCP-Preview-9B-Blender}},
  note  = {A Next Concept Prediction model for Blender Python generation}
}
```

## License

The model weights and bundled code are released under the [Apache License 2.0](./LICENSE).
