---
license: apache-2.0
library_name: sentence-transformers
pipeline_tag: feature-extraction
tags:
- fp8
- quantized
- sentence-transformers
- transformers
- multimodal
- embedding
- mrl
- multimodal-embedding
- audio-embedding
base_model: tencent/WeMM-Embedding-Omni-35B-A3B
---

# WeMM-Embedding-Omni-35B-A3B-FP8

[![Hugging Face model collection](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow)](https://huggingface.co/collections/tencent/wemm-embedding) [![Technical Report](https://img.shields.io/badge/%F0%9F%93%84-Technical%20Report-red)](https://arxiv.org/abs/2612.15097) [![WeMM-Embedding on GitHub](https://img.shields.io/badge/GitHub-WeMM--Embedding-black?logo=github)](https://github.com/Tencent/WeMM-Embedding) [![Benchmark results](https://img.shields.io/badge/MMEB--v3-Evaluation-5865F2)](#evaluation)

[**WeMM-Embedding-Omni**](https://github.com/Tencent/WeMM-Embedding) is a family of universal omnimodal embedding models developed by the WeChat Vision Team at Tencent. Each model maps text, images, visual documents, audio, and video into a shared vector space. It can encode a video together with its soundtrack and process inputs that interleave multiple modalities.

This repository provides the **FP8-quantized checkpoint for WeMM-Embedding-Omni-35B-A3B**. Other versions: [BF16](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B) · [GGUF](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-GGUF).

| Language backbone | Full embedding | Supported Matryoshka dimensions |
| --- | ---: | --- |
| Mixture of experts with about 3B active parameters per token | 2048 | 64, 128, 256, 512, 1024, 2048 |

The model derives each input embedding from the L2-normalized final-layer hidden state of a dedicated `<embedding>` token. By default, this token is placed at the end of the input sequence. Choose one dimension for both the query and the index, then rank candidates by cosine similarity.

## Quantization

Weights use E4M3FN with 128×128 blocks and FP32 scales for the routed experts and selected language projections. Routers, media encoders and protected language weights retain their source precision. The model uses the tokenizer shipped with this checkpoint and BF16 prefix normalization.

## Quick start

Install a CUDA-compatible PyTorch stack (including TorchVision and TorchAudio) and the dependencies for this checkpoint. The model uses Transformers 5.11.0 and the Sentence Transformers adapter uses 5.7.0.

```bash
python -m pip install -r https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-FP8/resolve/main/requirements-inference.txt
python -m pip install "sentence-transformers==5.7.0" accelerate
```

Install CUDA-compatible builds of `flash-linear-attention==0.5.2` and `causal-conv1d==1.7.0` for fused GDN. The FP8 loader places the full model on one device. On a multi-GPU host, `device_map={"": "cuda:0"}` selects the first visible GPU.

### Retrieve with Sentence Transformers

Each query is scored against four documents in list order. The fourth document is a standalone speech recording. The example uses a text passage and three media files from the [Sentence Transformers example dataset](https://huggingface.co/datasets/sentence-transformers/example-documents).

```python
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("tencent/WeMM-Embedding-Omni-35B-A3B-FP8", trust_remote_code=True, model_kwargs={"device_map": {"": "cuda:0"}})

base_url = "https://huggingface.co/datasets/sentence-transformers/example-documents/resolve/main"
queries = [
    "Which graphic shows the Llama 4 models?",
    "How do you cook mapo tofu?",
    "Which recording contains people talking?",
]
documents = [
    "Mapo tofu is a Sichuan dish made with tofu and chili bean paste.",
    {"image": f"{base_url}/llama4_hgf.png"},
    {"video": f"{base_url}/mapo_tofu.mp4"},
    {"audio": f"{base_url}/conversation3.mp3"},
]

query_embeddings = encoder.encode_query(queries, dimension=256)
document_embeddings = encoder.encode_document(documents, dimension=256, batch_size=1)
print(query_embeddings.shape, document_embeddings.shape)  # (3, 256) (4, 256)
print(encoder.similarity(query_embeddings, document_embeddings))  # (3, 4)
```

Omit `dimension` for the full vector. Pass `dimension=256` for the model's native MRL pooling and normalization. The Sentence Transformers option `truncate_dim` slices an already computed embedding.

The adapter can batch equal-length text inputs and processes media examples individually.

### Use Transformers directly

```python
import torch
from transformers import AutoModel, AutoProcessor

model_id = "tencent/WeMM-Embedding-Omni-35B-A3B-FP8"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModel.from_pretrained(
    model_id, trust_remote_code=True, dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map={"": "cuda:0"},
).eval()

base_url = "https://huggingface.co/datasets/sentence-transformers/example-documents/resolve/main"
device = model.get_input_embeddings().weight.device

@torch.inference_mode()
def embed(**sample):
    inputs = processor(**sample)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    return model(**inputs, dimension=256).embeddings

query = embed(text="Which recording contains people talking?")
image = embed(image=f"{base_url}/llama4_hgf.png")
video = embed(video=f"{base_url}/mapo_tofu.mp4")
audio = embed(audio=f"{base_url}/conversation3.mp3")
print(audio.shape)  # torch.Size([1, 256])

documents = torch.cat([image, video, audio])
print(query.float() @ documents.float().T)  # cosine similarities, shape (1, 3)
```

The MP3 produces one audio-only embedding. The video example uses its frames. To include its original soundtrack, pass `use_audio_in_video=True` with the video URL. For an external soundtrack, pass its URL with `audio=` alongside `video=`. For a captioned image, pass `text=` alongside `image=`.

For frozen inference models, `save_pretrained()` preserves the packed weights and quantization scales.

## Serving with vLLM and SGLang

See [Native serving with Docker](https://github.com/Tencent/WeMM-Embedding/blob/main/README.md#native-serving-with-docker) for vLLM and SGLang setup and client examples.

## Evaluation

![MMEB-v3 scores by active parameter count and comparisons on public and in-house benchmarks.](assets/omni-performance-overview.png)

The figure shows results for the BF16 checkpoints.

### MMEB-v3

All results in this table were obtained using BF16 checkpoints. The overall MMEB-v3 score is the average across all 190 tasks. Please refer to our [technical report](https://arxiv.org/abs/2612.15097) for results on more benchmarks and details of the evaluation protocols.

| BF16 checkpoint | Overall | Image (37) | Video (18) | Visual document (24) | Audio (11) | Text (53) | Agent (47) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9B | 58.1 | 73.0 | 66.5 | 78.5 | 49.9 | 45.6 | 48.8 |
| 3B | 61.8 | 78.2 | 70.8 | 80.8 | 54.3 | 49.2 | 51.7 |
| 5B | 63.8 | 79.4 | 72.8 | 82.2 | 56.6 | 52.5 | 52.9 |
| 9B | 64.7 | 81.1 | 74.5 | 82.9 | 57.0 | 52.9 | 54.1 |
| **35B-A3B** | **65.4** | **80.8** | **75.1** | **82.7** | **54.1** | **54.8** | **55.2** |

On **MVEB**, which evaluates video with its audio track, the 35B-A3B BF16 model scores **71.3**.

## Citation

```bibtex
@techreport{wemm-embedding-omni,
  title = {WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales},
  author = {Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Qijie Wei and Guanyou He and Jinjing Huang and Chen Ling and Rihong Qiu and Feng Lin and Fengyun Rao and Jing Lyu},
  institution = {WeChat Vision, Tencent},
  year = {2026},
  eprint = {2612.15097},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.15097}
}

@article{wemm-embedding,
  title = {WeMM-Embedding: WeChat Multi-Modal Embedding Technical Report},
  author = {Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Fengyun Rao and Jing Lyu},
  year = {2026},
  eprint = {2608.24053},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2608.24053}
}
```

## License

Tencent releases the WeMM-Embedding-Omni model weights under [Apache License 2.0](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-FP8/blob/main/LICENSE). Third-party components listed in that file retain their original licenses.

Tencent-authored code is covered by the Apache License 2.0.
