---
license: other
license_name: minimax-h3-community-license
license_link: LICENSE
library_name: duo-world-model
tags:
- video-generation
- audio-generation
- world-model
---

<div align="center">

<img src="./assets/duo-logo.svg" width="38%" alt="Duo" />

# Duo-1.2-distill-quant

**A Reciprocal World Model for Full-Duplex Interaction**

[![Homepage](https://img.shields.io/badge/-Homepage-0A66C2?logo=googlechrome&logoColor=white&labelColor=555)](https://duo-v1.github.io/)
[![Models](https://img.shields.io/badge/-Model%20Collection-FFD21E?logo=huggingface&logoColor=white&labelColor=555)](https://huggingface.co/collections/inclusionAI/duo-v1)
[![Code](https://img.shields.io/badge/-Code-181717?logo=github&logoColor=white&labelColor=555)](https://github.com/inclusionAI/Duo)
[![Technical Report](https://img.shields.io/badge/-TechReport-526A78?logo=readthedocs&logoColor=white&labelColor=555)](https://github.com/inclusionAI/Duo/blob/main/assets/Duo_Technical_Report.pdf)

</div>

## Model Overview

Duo is a full-duplex multimodal world model for real-time audio-visual interaction. This repository contains the FP8-quantized four-step distilled Realization weights for Duo 1.2.

| Field | Value |
| --- | --- |
| Version | Duo 1.2 |
| Variant | FP8-quantized four-step distilled Realization |
| Package | Realization overlay |
| Realization format | ModelOpt FP8, per-channel scaling |
| Base dependency | `inclusionAI/Duo-1.2-causal-base` |
| Default sampler | Euler, 4 steps, flow shift 5.0 |

## Usage

Download both packages into separate directories for vLLM-Omni. The base provides Intent v2.1.3 and the shared components.

```bash
hf download inclusionAI/Duo-1.2-causal-base --local-dir weights/Duo-1.2-causal-base
hf download inclusionAI/Duo-1.2-distill-quant --local-dir weights/Duo-1.2-distill-quant
```

The shared Intent, codecs, speech models, and Realization backbone are supplied by the causal-base bundle. The consuming runtime must support the packaged ModelOpt FP8 format or an equivalent conversion path.

Use `--model-root weights/Duo-1.2-causal-base` and `--fp8-transformer weights/Duo-1.2-distill-quant` with the Duo runtime preparation script.

For code, configuration, and runtime-specific integration instructions, see [inclusionAI/Duo](https://github.com/inclusionAI/Duo).

## License

These weights were initialized from MiniMax H3 and subsequently trained by the Duo team. See [LICENSE](./LICENSE) and [NOTICE](./NOTICE) for the applicable terms.
