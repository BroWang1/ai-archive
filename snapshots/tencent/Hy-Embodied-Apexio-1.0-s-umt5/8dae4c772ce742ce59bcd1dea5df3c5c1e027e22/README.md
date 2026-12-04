---
license: apache-2.0
pipeline_tag: robotics
tags:
- robotics
- embodied-ai
- world-model
- flow-matching
- pose100
- pre-trained
- text-only
pretty_name: Hy-Apexio-1.0-s-umt5
---

<div align="center">
<h1>Hy-Embodied-Apexio-1.0</h1>
<p><b>Always-On Perceptual Embodied X-agent for Interactive Operations</b></p>
<p><i>Tencent Robotics X × Futian Laboratory × Tencent Hy Team</i></p>

<a href="https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0/blob/main/docs/Hy-Embodied-Apexio-1.0.pdf"><img src="https://img.shields.io/badge/Technical_Report-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white" alt="Technical Report"></a>
<a href="https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0"><img src="https://img.shields.io/badge/Code-GitHub-black?logo=github" alt="Code"></a>
<a href="https://huggingface.co/collections/tencent/hy-embodied-apexio-10"><img src="https://img.shields.io/badge/Models-HuggingFace-yellow?logo=huggingface" alt="Models"></a>
</div>

## Overview

`Hy-Embodied-Apexio-1.0-s-umt5` is a **pre-trained** PerAction core of Hy-Embodied-Apexio-1.0 (Hy-Apexio), the Cognition-Sys1 interface reference with a co-trained text encoder (technical report, Table 5): the `s` tier with
UMT5-small-trim32k as Cognition-Sys1. It is trained from scratch on the 100-D whole-body `pose100` state–action space shared by
every pre-training embodiment, and serves as a **starting point for post-training** on a target robot: slice it to the
robot's body with `apexio-peraction checkpoint init`, then post-train on the robot's LeRobot v3 demonstrations.

## Architecture

<div align="center">
<img src="assets/architecture.png" alt="Hy-Embodied-Apexio-1.0 architecture" width="85%">
</div>

- **PerAction core**: Mixture-of-Transformers, width 1024 x depth 28 (16 heads), Perception /
  Action / Prediction experts with FFN multipliers 4 / 6 / 2; **1.46B** PerAction parameters
- **Cognition-Sys1**: UMT5-small encoder with a 32k-token trimmed vocabulary (35M), read out by a depth-2 Perceiver pool over the bare instruction; trained (vocabulary embedding frozen, 0.1x learning rate); its goal tokens are cached outside the control loop

## Model Family

| Checkpoint | Tier | Cognition-Sys1 | PerAction Params (Action Latency) |
|---|:---:|---|:---:|
| [`Hy-Embodied-Apexio-1.0-nano-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-nano-hy05) | `nano` | HY-Embodied-0.5 (trained) | 0.47B (7.8 ms) |
| [`Hy-Embodied-Apexio-1.0-s-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-hy05) | `s` | HY-Embodied-0.5 (trained) | 1.46B (17.5 ms) |
| [`Hy-Embodied-Apexio-1.0-m-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-hy05) | `m` | HY-Embodied-0.5 (trained) | 3.26B (28.1 ms) |
| [`Hy-Embodied-Apexio-1.0-s-rynn1.1`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-rynn1.1) | `s` | RynnBrain1.1-2B (trained) | 1.46B (17.5 ms) |
| [`Hy-Embodied-Apexio-1.0-nano-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-nano-umt5) | `nano` | UMT5-small-trim32k (frozen) | 0.47B (7.8 ms) |
| **`Hy-Embodied-Apexio-1.0-s-umt5`** (this) | `s` | UMT5-small-trim32k (trained) | 1.46B (17.5 ms) |
| [`Hy-Embodied-Apexio-1.0-m-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-umt5) | `m` | UMT5-small-trim32k (frozen) | 3.26B (28.1 ms) |
| [`Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin) (post-trained) | `m` | HY-Embodied-0.5 (trained) | 3.26B (28.1 ms) |

## Contents

```
tencent/Hy-Embodied-Apexio-1.0-s-umt5/
├── model.safetensors          # PerAction weights incl. Cognition-Sys1 (bf16, format_version 4)
├── model/Hy-Embodied-Apexio-1.0-s-umt5.yaml   # the model config post-training builds (the RoboTwin 2.0 recipe)
├── umt5-small-trim32k/        # the trimmed UMT5 encoder, tokenizer and vocab_map.npy (cognition_sys1.model_path, found inside this directory)
├── assets/architecture.png    # the architecture figure of this card
├── manifest.json              # provenance, external assets and SHA256 of every file
├── LICENSE                    # Apache-2.0
└── README.md
```

## Usage

Install `apexio-peraction` from [Hy-Embodied-Apexio-1.0](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0) (`bash scripts/setup_env.sh`, or
`pip install -e "packages/apexio-peraction[train]"`). The DINOv3 encoder is a gated repository: log in with
`hf auth login` from an account Meta has granted access.

### Loading

```python
import torch
from apexio_peraction.model import PerActionCore

# The model/Hy-Embodied-Apexio-1.0-s-umt5.yaml model on the pose100 body, the pretrained weights loaded strictly; its readout heads start
# fresh, as post-training starts them.
model = PerActionCore.from_pretrained("tencent/Hy-Embodied-Apexio-1.0-s-umt5", device="cuda", dtype=torch.bfloat16)
```

### Post-Training

Slice the 100-D projections to the robot (`--embodiment`: a packaged name or your embodiment yaml), then post-train
(RoboTwin 2.0 shown):

```bash
hf download tencent/Hy-Embodied-Apexio-1.0-s-umt5 --local-dir PRE
apexio-peraction checkpoint init PRE/model.safetensors init.safetensors --embodiment robotwin_joint14
torchrun --nproc_per_node 8 -m apexio_peraction.cli train --config-dir PRE model=Hy-Embodied-Apexio-1.0-s-umt5 \
  embodiment=robotwin_joint14 data=robotwin data.data_root=DATA data.normalization_stats_path=stats.safetensors \
  training.init_weights_path=init.safetensors 'training.init_weights_new_prefixes=[readout.]'
```

Your own robot: [Post-train](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0/blob/main/docs/agent/post_train.md) in the repository.

## 📚 Citation

```bibtex
@techreport{hyembodiedapexio2026,
  title       = {Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations},
  author      = {Weijie Zhou and Yuyang Zhang and Zibo Zhang and Chengwei Zhu and Yufei Huang and Zeyu Huang and
                 Yuchun Guo and Haitao Lin and Minghui Wang and Yubo Dong and Kaixuan Wang and Xingyu Zhou and
                 Mingming Yu and Lingzhu Xiang and Lingchen and Yajuan Zhu and Yueyu Long and Yuchen Si and Zisheng Lu and
                 He Zhang and Zhengyou Zhang},
  institution = {Tencent Robotics X, Futian Laboratory, Tencent Hy Team},
  year        = {2026},
  url         = {https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0},
}
```

Corresponding authors: He Zhang and Zhengyou Zhang.

## License

This model is released under [Apache-2.0](LICENSE), as the code of [Hy-Embodied-Apexio-1.0](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0). **Built with DINOv3**: its vision encoder is DINOv3, so the weights are derived from it and Meta's [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) applies to them as well. Its Cognition-Sys1 is a trimmed [UMT5-small](https://huggingface.co/google/umt5-small) (Apache-2.0).
