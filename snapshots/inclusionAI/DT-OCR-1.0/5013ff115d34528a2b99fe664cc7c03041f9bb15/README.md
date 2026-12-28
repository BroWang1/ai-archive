---
license: apache-2.0
pipeline_tag: image-text-to-text
language: [en, zh]
tags: [ocr, document-parsing, table-recognition, formula-recognition, qwen3.5]
---

# DT-OCR-1.0

[GitHub](https://github.com/ant-research/DT-OCR) · [Hugging Face](https://huggingface.co/inclusionAI/DT-OCR-1.0) · Technical Report *(Coming Soon)*

**A lightweight 0.8B document OCR model for text, tables, and formulas.** DT-OCR-1.0 is developed by **Ant Digital Technologies** and fine-tuned from **Qwen3.5** to recognize printed text, transcribe mathematical formulas into LaTeX, and reconstruct complex table structures.

- **Direct element-level recognition:** Run this 0.8B checkpoint directly on cropped `text`, `table`, or `formula` images using **Hugging Face `transformers`** or **vLLM**.
- **Full-page document parsing:** Pair this checkpoint with **PP-DocLayoutV4** in the companion [GitHub repository](https://github.com/ant-research/DT-OCR) to detect page regions and reading order, recognize each block, and export **Markdown** (HTML tables and LaTeX formulas) and structured **JSON**.

## Benchmark Results

### OmniDocBench v1.6

DT-OCR-1.0 achieves **97.83** overall on OmniDocBench v1.6 (1,651 pages), ranking **first** in the comparison.

| Model | Overall ↑ | Text Edit ↓ | Formula CDM ↑ | Table TEDS ↑ | Table TEDS-S ↑ |
|:---|---:|---:|---:|---:|---:|
| DT-OCR-1.0 | 97.83 | 0.0251 | 98.90 | 97.11 | 98.75 |

![OmniDocBench v1.6 comparison](docs/assets/omnidocbench-v1.6-comparison.png)

> Text Edit is normalized edit distance (lower is better; equivalent to a 97.49 text score in the chart); all other metrics are higher-is-better.

### Real5-OmniDocBench

DT-OCR-1.0 achieves **94.07** overall on Real5-OmniDocBench, ranking **second** among the 18 compared models.

| Model | Overall ↑ | Text ↑ | Formula CDM ↑ | Table TEDS ↑ | Table TEDS-S ↑ |
|:---|---:|---:|---:|---:|---:|
| DT-OCR-1.0 | 94.07 | 96.18 | 91.20 | 94.81 | 97.14 |

![Real5-OmniDocBench comparison](docs/assets/real5-omnidocbench-comparison.png)

> DT-OCR-1.0 and PaddleOCR-VL-1.8 were evaluated under our evaluation setup; scores for the other 16 models come from the Real5-OmniDocBench results in the [PaddleOCR-VL-1.8 model card](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8).

### Throughput and Accuracy

DT-OCR-1.0 achieves a **95.95** two-benchmark mean score (OmniDocBench v1.6 and Real5-OmniDocBench) at **4.09 pages/s** (concurrency 160), leading all compared models in both accuracy and throughput. With **HPS** (PaddleX's High Stability Serving framework), DT-OCR-1.0 further reaches **6.77 pages/s** at a **95.94** mean score. Throughput is measured on a single A800 GPU using synchronous inference (rather than asynchronous inference).

![Throughput and accuracy comparison](docs/assets/throughput-comparison.png)

## Usage

### Supported Element Tasks & Prompts

When calling the recognition model directly via `transformers` or `vLLM`, use one of the following task prompts:

| Task | Prompt | Raw Output Format |
|---|---|---|
| `text` | `Extract the text in the image.` | Plain / Markdown text |
| `table` | `Parse the table in the image into OTSL.` | OTSL table markup (convertible to HTML via the `dtocr` toolkit) |
| `formula` | `Identify the formula in the image and represent it using LATEX format.` | LaTeX formula |

### 1. Element-Level Inference with `transformers`

For single cropped regions (`text`, `table`, or `formula`) without layout detection, load the checkpoint directly with Hugging Face `transformers` (tested with `transformers==5.9.0`, `torch==2.10.0`, `torchvision==0.25.0`, and `pillow>=10.4`):

```bash
python -m pip install "transformers==5.9.0" "torch==2.10.0" "torchvision==0.25.0" "pillow>=10.4"
```

> Adjust the `torch` / `torchvision` versions if your CUDA driver or CPU-only environment requires a different PyTorch build.

```python
import os

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

model_path = os.environ.get("DTOCR_MODEL_PATH", "inclusionAI/DT-OCR-1.0")
image_path = "test.png"
task = "text"  # Options: text, table, formula

image = Image.open(image_path).convert("RGB")
if image.width > 2048 or image.height > 2048:
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = (
    torch.bfloat16
    if device == "cuda" and torch.cuda.is_bf16_supported()
    else torch.float32
)

prompts = {
    "text": "Extract the text in the image.",
    "table": "Parse the table in the image into OTSL.",
    "formula": "Identify the formula in the image and represent it using LATEX format.",
}

model = AutoModelForImageTextToText.from_pretrained(
    model_path,
    dtype=dtype,
).to(device).eval()
processor = AutoProcessor.from_pretrained(model_path)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": prompts[task]},
            {"type": "image", "image": image},
        ],
    }
]

prompt = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=16384, do_sample=False)

generated_ids = outputs[:, inputs["input_ids"].shape[1]:]
result = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
print(result)
```

> For `task = "table"`, the model emits OTSL table markup (`<fcel>`, `<ecel>`, `<lcel>`, `<ucel>`, `<xcel>`, `<nl>`). If you need HTML tables or full-page multi-region document parsing, use the `dtocr` pipeline in Section 3 (which includes `dtocr.postprocess.otsl.convert_otsl_to_html`).

### 2. High-Concurrency Serving with vLLM

To serve the model with **vLLM** (tested with `vllm==0.17.0`, `transformers==5.9.0`, and `mistral_common==1.10.0`), install vLLM and then upgrade `transformers` and `mistral_common` in a second step (required because `vllm==0.17.0` pins `transformers<5` in its metadata, whereas Qwen3.5 requires `transformers>=5`):

```bash
python -m pip install "vllm==0.17.0"
python -m pip install "transformers==5.9.0" "mistral_common==1.10.0"
```

Then launch the OpenAI-compatible server directly from the Hugging Face repo ID or a local checkpoint directory (downloaded from Hugging Face or ModelScope):

```bash
vllm serve inclusionAI/DT-OCR-1.0 \
  --served-model-name dtocr-1.0 \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --kv-cache-memory-bytes 6442450944 \
  --trust-remote-code
```

> `--kv-cache-memory-bytes 6442450944` reserves a fixed 6 GiB KV cache (suitable for 16 GB+ GPUs alongside the ~1.7 GiB model weights). On smaller GPUs, lower this value or replace it with `--gpu-memory-utilization` (e.g., `0.8`).

Then query the server on a cropped element image with the standard `openai` Python SDK:

```python
import base64
from io import BytesIO

from openai import OpenAI
from PIL import Image

image_path = "test.png"
task = "text"  # Options: text, table, formula
prompts = {
    "text": "Extract the text in the image.",
    "table": "Parse the table in the image into OTSL.",
    "formula": "Identify the formula in the image and represent it using LATEX format.",
}

image = Image.open(image_path).convert("RGB")
if image.width > 2048 or image.height > 2048:
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)

buf = BytesIO()
image.save(buf, format="PNG")
image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="dtocr-1.0",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompts[task]},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ],
        }
    ],
    temperature=0.0,
    top_p=0.8,
    max_tokens=16384,
    extra_body={
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    },
)

print((response.choices[0].message.content or "").strip())
```

> Under high-concurrency bursts against `vllm==0.17.0`, vLLM's async tokenizer can occasionally return HTTP `400` (`RuntimeError: Already borrowed`) due to a shared Rust tokenizer race. The `dtocr` client in Section 3 retries this transient error automatically; custom high-concurrency clients calling vLLM directly should retry `400` responses containing `Already borrowed` with short backoff (or reduce per-replica concurrency).

### 3. Full-Page Document Parsing (GitHub Pipeline: CLI, Python SDK & HTTP API)

For multi-page PDFs and full-page images (PNG, JPEG, WebP, BMP, TIFF) with mixed Chinese/English text, multi-column layouts, HTML tables, and LaTeX formulas, use the two-stage `dtocr` pipeline from the companion [GitHub repository](https://github.com/ant-research/DT-OCR). It combines [PP-DocLayoutV4](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-DocLayoutV4_infer.tar) layout analysis (GPU recommended, CPU supported) with the vLLM server from Section 2.

#### Step 1: Clone the GitHub repository and install `dtocr`

```bash
git clone https://github.com/ant-research/DT-OCR.git
cd DT-OCR
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all]'

# Recommended: install GPU PaddlePaddle (CUDA 12.6+) for ~10x faster layout detection
python -m pip uninstall -y paddlepaddle
python -m pip install "paddlepaddle-gpu==3.3.0" \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ \
  --extra-index-url https://pypi.org/simple
```

Download and verify the PP-DocLayoutV4 layout model from the cloned repository root:

```bash
mkdir -p assets
bash scripts/download_layout.sh assets/layout
```

#### Step 2: Parse via CLI

With the vLLM server from Section 2 running at `http://127.0.0.1:8000/v1`:

```bash
export DTOCR_VLLM_URL=http://127.0.0.1:8000/v1
export DTOCR_MODEL=dtocr-1.0
export DTOCR_LAYOUT_MODEL="$PWD/assets/layout"

# Full-page PDF or image parsing
dtocr parse document.pdf -o output --visualize

# Cropped single-region recognition (skips layout detection; task: text | table | formula)
dtocr parse test.png --task table -o output/table
```

Outputs are written under `<output>/<stem>/` (e.g., `output/document/document.md`, `output/document/document.json` with structured blocks, pixel coordinates, and reading order, and `output/document/visualization/`; for the cropped example above, `output/table/test/test.md`).

#### Step 3: Parse via Python SDK

```python
from dtocr import DTOCR, DTOCRConfig

config = DTOCRConfig(
    vllm_url="http://127.0.0.1:8000/v1",
    model="dtocr-1.0",
    layout_model="assets/layout",
    concurrency=64,
    dpi=200,
)

with DTOCR(config) as ocr:
    ocr.check_ready()

    # Full-page document parsing
    doc = ocr.parse("document.pdf", visualize=True)
    print(doc.pages[0].markdown)
    doc.save("output/document")

    # Cropped single-element recognition (task: "text", "table", or "formula")
    table = ocr.parse("test.png", task="table")
    print(table.markdown)
```

#### Step 4: Serve via HTTP API

```bash
dtocr serve \
  --host 127.0.0.1 \
  --port 8080 \
  --vllm-url http://127.0.0.1:8000/v1 \
  --model dtocr-1.0 \
  --layout-model assets/layout
```

> `--layout-model` (or `DTOCR_LAYOUT_MODEL`) is required for `/parse`; omit it only if you need `/recognize` for pre-cropped elements.

```bash
# Full-page parsing
curl -fsS http://127.0.0.1:8080/parse -F file=@document.pdf

# Cropped element recognition (task: text | table | formula)
curl -fsS http://127.0.0.1:8080/recognize -F file=@test.png -F task=table
```

## Model Details

| Property | Details |
|---|---|
| **Base model** | Qwen3.5 |
| **Recognition parameters** | 0.8B (BF16) |
| **Architecture** | Vision-language model with 24 language layers and 12 vision layers |
| **Layout model** | PP-DocLayoutV4 (GPU recommended / CPU fallback, downloaded separately for full-page parsing) |
| **Supported inputs** | Multi-page PDF, PNG, JPEG, WebP, BMP, TIFF |
| **Supported outputs** | Markdown (HTML tables, LaTeX formulas) and structured JSON with coordinates and reading order |
| **License** | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) (third-party dependencies and materials remain subject to their respective licenses) |

Training data composition and full training parameters are not specified in the available project documentation.

## Limitations

OCR may omit characters, split digits, misread formulas, or place regions in the wrong reading order. Multi-page files are processed page by page; cross-page table stitching and chart question answering are not included. Check important values, formulas, and scanned documents against the source.
