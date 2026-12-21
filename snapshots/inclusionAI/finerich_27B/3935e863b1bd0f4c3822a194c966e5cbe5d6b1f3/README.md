---
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- finerich
- document-understanding
- optical-character-recognition
- visual-grounding
- visual-question-answering
- grpo
---

# FineRich-27B

<p align="center">
  📄 <a href="https://arxiv.org/abs/2612.11339">Paper</a> · 🏠 <a href="https://github.com/inclusionAI/FineRich">Project</a> · 🤗 <a href="https://huggingface.co/datasets/inclusionAI/finerich">FRBench</a>
</p>

## ✨ Model Summary

**FineRich-27B** is a vision-language model for reading text-rich images. It can read a small label in a chart, locate the line that supports an answer, or reconstruct a table from a document. It works with documents, infographics, charts, tables, slides, and webpages.

## ⚙️ Method and Data

FineRich uses HTML to make small visual details traceable. The synthesis pipeline identifies the elements that support an answer, edits their content, and renders the page again. This lets the training data pair a question with both an answer and its location.

The [paper](https://arxiv.org/abs/2612.11339) describes two training stages. In prefix-guided region-to-image self-distillation, a frozen teacher sees a crop while the student sees the full image. Multi-task GRPO then uses task-specific rewards for reading, locating, and parsing evidence.

[FRBench](https://huggingface.co/datasets/inclusionAI/finerich) is the evaluation benchmark. Its 2,190 examples cover all 90 combinations of six image types, five tasks, and three levels of detail.

## 📊 Performance in the FineRich Paper

[![FRBench results from the FineRich paper](https://raw.githubusercontent.com/inclusionAI/FineRich/main/assets/results.png)](https://github.com/inclusionAI/FineRich/blob/main/assets/results.png)

## 🚀 Quickstart

Install PyTorch for your accelerator, then install the inference dependencies.

```bash
python -m pip install "transformers>=5.2.0,<6" accelerate pillow
```

Save a document image as `page.png` and run the following example. Replace the question with one that fits your document.

```python
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

model_id = "inclusionAI/finerich_27B"
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
).eval()

image = Image.open("page.png").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "What is the invoice number? Return only the number."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

with torch.inference_mode():
    ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)

reply = ids[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(reply, skip_special_tokens=True)[0])
```

For longer outputs such as tables, increase `max_new_tokens`. The example uses greedy decoding for a short answer. For benchmark evaluation, follow the [FRBench evaluation instructions](https://github.com/inclusionAI/FineRich#-quick-start).

### Example prompts

| Task | Input | Prompt |
|---|---|---|
| Understanding | Chart | Which month had the largest increase in sales? |
| Grounding | Receipt | Locate the total amount. Return the box as `<box>x0, y0, x1, y1</box>` with coordinates normalized to 0–1000. |
| Recognition | Page with a red box | Transcribe the text inside the red box exactly. |
| Referring | Unmarked page | Read the text in the box [120, 240, 680, 310]. Coordinates are normalized to 0–1000. |
| Parsing | Table image | Convert the table to HTML. Preserve merged cells and row order. |

## 🤗 Models and Data

[FineRich-4B](https://huggingface.co/inclusionAI/finerich_4B) · [FineRich-8B](https://huggingface.co/inclusionAI/finerich_8B) · [FineRich-27B](https://huggingface.co/inclusionAI/finerich_27B) · [FRBench evaluation data](https://huggingface.co/datasets/inclusionAI/finerich)

## 📄 Citation

```bibtex
@misc{zhang2026finerich,
  title={FineRich: Towards Holistic Fine-grained Text-rich Image Understanding via Versatile HTML-based Synthesis},
  author={Beibei Zhang and Zongyi Li and Jun Lan and Zhiheng Li and Huijia Zhu and Weiqiang Wang},
  year={2026},
  eprint={2612.11339},
  archivePrefix={arXiv},
  url={https://arxiv.org/html/2612.11339v1}
}
```
