---
license: apache-2.0
pipeline_tag: robotics
tags:
- robotics
- embodied-ai
- world-model
- flow-matching
- bimanual
- RoboTwin
- fine-tuned
pretty_name: Hy-Apexio-1.0-m-hy05-RoboTwin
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

`Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin` is the PerAction core of Hy-Embodied-Apexio-1.0 **post-trained on RoboTwin 2.0** (aloha-agilex, 50 tasks):
the `m` tier with HY-Embodied-0.5 as Cognition-Sys1, in bimanual joint space. It is **ready to serve**.

## Architecture

<div align="center">
<img src="assets/architecture.png" alt="Hy-Embodied-Apexio-1.0 architecture" width="85%">
</div>

- **PerAction core**: Mixture-of-Transformers, width 1664 x depth 28 (26 heads), Perception / Action / Prediction experts;
  **3.26B** PerAction parameters
- **Cognition-Sys1**: HY-Embodied-0.5 MoT VLM (4B total, 2.2B active), 32 register tokens, trained; goal tokens cached
  per subgoal

## Model Family

| Checkpoint | Tier | Cognition-Sys1 | PerAction Params (Action Latency) |
|---|:---:|---|:---:|
| [`Hy-Embodied-Apexio-1.0-nano-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-nano-hy05) | `nano` | HY-Embodied-0.5 (trained) | 0.47B (7.8 ms) |
| [`Hy-Embodied-Apexio-1.0-s-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-hy05) | `s` | HY-Embodied-0.5 (trained) | 1.46B (17.5 ms) |
| [`Hy-Embodied-Apexio-1.0-m-hy05`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-hy05) | `m` | HY-Embodied-0.5 (trained) | 3.26B (28.1 ms) |
| [`Hy-Embodied-Apexio-1.0-s-rynn1.1`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-rynn1.1) | `s` | RynnBrain1.1-2B (trained) | 1.46B (17.5 ms) |
| [`Hy-Embodied-Apexio-1.0-nano-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-nano-umt5) | `nano` | UMT5-small-trim32k (frozen) | 0.47B (7.8 ms) |
| [`Hy-Embodied-Apexio-1.0-s-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-s-umt5) | `s` | UMT5-small-trim32k (trained) | 1.46B (17.5 ms) |
| [`Hy-Embodied-Apexio-1.0-m-umt5`](https://huggingface.co/tencent/Hy-Embodied-Apexio-1.0-m-umt5) | `m` | UMT5-small-trim32k (frozen) | 3.26B (28.1 ms) |
| **`Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin`** (this) (post-trained) | `m` | HY-Embodied-0.5 (trained) | 3.26B (28.1 ms) |

## Contents

```
tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin/
├── checkpoint_step_20000.safetensors  # PerAction weights incl. Cognition-Sys1 (bf16, format_version 4)
├── config.yaml                          # the run's config: embodiment robotwin_joint14 and the model
├── normalization_stats.safetensors      # the training data's z-score statistics (group robotwin_joint14)
├── cognition_sys1_processor/            # Cognition-Sys1's tokenizer, chat template and image processor as trained
├── assets/architecture.png              # the architecture figure of this card
├── manifest.json                        # provenance, external assets and SHA256 of every file
├── LICENSE                              # Apache-2.0
├── LICENSE_Tencent_HY                   # the Tencent HY Community License (derived from HY-Embodied-0.5)
├── NOTICE                               # the notice the Tencent HY Community License requires
└── README.md
```

## Usage

Install `apexio-peraction` from [Hy-Embodied-Apexio-1.0](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0) (`bash scripts/setup_env.sh`). The DINOv3 encoder is
a gated repository: log in with `hf auth login` from an account Meta has granted access.

### Serving

```bash
# fp32 weights under bf16 autocast, no CUDA graphs: the RoboTwin 2.0 evaluation settings
apexio-peraction serve core --checkpoint-dir tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin --port 8848 \
  --num-denoise-steps 10 --compile-enabled=false optimization.bf16_weights=false
```

```python
from apexio.wire.policy import PolicyClient

client = PolicyClient("127.0.0.1:8848")
pong = client.handshake()          # layout, cameras, image_size of the checkpoint
client.send({"type": "reset"})     # a new episode: Cognition-Sys1 encodes its first frame
reply = client.send({
    "type": "obs",
    "instruction": "Pick the bottle with ridges near base head-up using the right arm",
    "state": qpos.tolist(),        # 14-D: left arm 6, left gripper, right arm 6, right gripper (raw units)
    "count": 15,
    "images": {"head_camera": head, "left_wrist_camera": left, "right_wrist_camera": right},  # RGB uint8
})
actions = reply["actions"]         # 15 x 14, raw joint targets
```

### RoboTwin 2.0 Evaluation

Closed loop through XPolicyLab with the adapter in the repository:
[examples/benchmarks/robotwin](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0/tree/main/examples/benchmarks/robotwin) (`denoise_steps` 10, `replan_steps` 15,
`compile` false, `bf16_weights` false).

## Normalization Statistics

`normalization_stats.safetensors` holds the z-score statistics (`mean`, `std`, `min`, `max`, `q01`, `q99`, `count`) of the
RoboTwin training data under the group `robotwin_joint14`; the server normalizes the state and unnormalizes the actions
with them, so a client sends and receives raw joint values. To post-train on other data, build new statistics with
`apexio-peraction data stats --embodiment <robot> --data-root <dataset> --stats-out stats.safetensors`.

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

This model is released under [Apache-2.0](LICENSE), as the code of [Hy-Embodied-Apexio-1.0](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0). **Built with DINOv3**: its vision encoder is DINOv3, so the weights are derived from it and Meta's [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) applies to them as well. Its Cognition-Sys1 is trained from [HY-Embodied-0.5](https://huggingface.co/tencent/HY-Embodied-0.5), so it carries parameters derived from it and is also subject to the Tencent HY Community License (a copy: [LICENSE_Tencent_HY](LICENSE_Tencent_HY); the notice it requires: [NOTICE](NOTICE)), which does not apply in the European Union, the United Kingdom and South Korea.
