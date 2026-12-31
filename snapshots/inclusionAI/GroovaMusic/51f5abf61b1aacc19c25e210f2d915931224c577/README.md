---
license: other
license_name: groovamusic-academic-research-license
license_link: https://huggingface.co/inclusionAI/GroovaMusic/blob/main/LICENSE.txt
library_name: pytorch
pipeline_tag: text-to-audio
tags:
- music
- music-generation
- text-to-music
- lyrics-to-song
- groovamusic
---

# GroovaMusic

<p align="left">
  <a href="https://github.com/inclusionAI/GroovaMusic"><img src="https://img.shields.io/badge/GitHub-Repository-181717?logo=github" alt="GitHub repository"></a>
  <a href="https://www.inclusion-ai.org/GroovaMusic/"><img src="https://img.shields.io/badge/Web%20Demo-Listen-2ea44f" alt="Web demo"></a>
  <a href="https://arxiv.org/pdf/2612.48515"><img src="https://img.shields.io/badge/arXiv-2612.48515-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv: 2612.48515"></a>
</p>

## Model Summary

GroovaMusic is an end-to-end music generation agent that transforms multimodal user requests (text, images, or both) into coherent, full-length songs. It comprises two components, Composer and Producer, which respectively translate user intent into structured musical conditions and synthesize high-fidelity audio from these conditions.

We release the inference code and pretrained weights for **Producer**, an autoregressive model that operates on continuous music representations to generate complete 48 kHz stereo songs from style prompts and structured lyrics.

## Highlights

- Style- and lyric-conditioned music generation
- Long-form song generation with section-level structure
- Continuous autoregressive acoustic representations
- 48 kHz stereo waveform output
- Optional intermediate ABC planning through the inference interface

## Model Architecture

The Producer contains three inference stages:

1. A language model conditions generation on a style prompt and lyrics.
2. An autoregressive model generates continuous acoustic representations.
3. The Msvae decoder converts the representations into a 48 kHz stereo waveform.

The complete GroovaMusic system adds planning and agent orchestration around
this Producer. Those components are not included in this model release.

<!-- Add the final architecture figure here, for example assets/architecture.png. -->

## Checkpoint Files

The checkpoint is organized as follows:

```text
checkpoint/
|-- config.json
|-- groova/
|   |-- config.json
|   |-- model.safetensors
|   |-- tokenizer.json
|   `-- tokenizer_config.json
`-- msvae/
    |-- bigvgan_v2_48khz_25hz_base_vae64.json
    `-- model.safetensors
```

The `groova/` directory contains the autoregressive Producer checkpoint and
tokenizer files. The `msvae/` directory contains the waveform decoder.

## Quick Start

Install the inference code and dependencies from the source repository:

```bash
git clone https://github.com/inclusionAI/GroovaMusic.git
cd GroovaMusic
python -m pip install -r requirements.txt
```

Use the Hugging Face CLI to download the full [model repository](https://huggingface.co/inclusionAI/GroovaMusic), including the root `config.json`, and run the example.

```bash
export MODEL_DIR="$PWD/../GroovaMusic-checkpoint"
hf download inclusionAI/GroovaMusic --local-dir "$MODEL_DIR"
python infer.py --model-dir "$MODEL_DIR" --output-dir outputs/demo
```

The final waveform is written to `outputs/demo/song.wav`.

To enable the optional intermediate ABC planning mode:

```bash
python infer.py --model-dir "$MODEL_DIR" --cot --output-dir outputs/cot
```

## Input

The inference request contains a style prompt and lyrics. Section tags such as
`[intro]`, `[verse]`, `[chorus]`, `[bridge]`, and `[outro]` can be used in the
lyrics to describe song structure.

```json
{
  "style_prompt": "Mandarin acoustic folk ballad with fingerpicked guitar and warm male vocals",
  "lyrics": "[verse]\\nYour lyrics here\\n[chorus]\\nYour chorus here"
}
```

## Output

The Producer returns a 48 kHz stereo waveform. The command-line inference
example saves the complete result as `song.wav`.

<!--
## Evaluation

Benchmark results will be added after the evaluation protocol and comparison
settings are finalized.

| Evaluation suite | Metric | GroovaMusic | Baselines |
| --- | --- | ---: | ---: |
| GroovaScore | Overall | TBD | TBD |
| SongBench | Average | TBD | TBD |
| SongEval | Average | TBD | TBD |
| MuQ-MuLan | Text alignment | TBD | TBD |
| AudioBox | PQ | TBD | TBD |
-->

<!-- Add the final benchmark radar chart here. -->

## Limitations

- Generated content can vary across hardware, dependency versions, attention kernels, and inference backends.
- The model does not guarantee factual, stylistic, lyric, or copyright correctness.
- Users are responsible for the prompts, lyrics, references, and generated audio they use or distribute.
- The released checkpoint is intended for non-commercial academic research under `LICENSE.txt`.

## Acknowledgements

We thank the teams behind [VoxCPM](https://github.com/OpenBMB/VoxCPM),
[Qwen2.5](https://github.com/QwenLM/Qwen3/tree/v2.5), and
[Transformers](https://github.com/huggingface/transformers).

We also thank the [MSVAE](https://github.com/ASLP-lab/MSVAE) team for their
work on continuous music representations. Producer uses the MSVAE decoder
to turn acoustic patches into 48 kHz stereo audio.

## License

This model is released under the [GroovaMusic Academic Research License](./LICENSE.txt). Commercial use and production deployment are prohibited. Third-party components retain their respective upstream licenses.

## Citation

If you use GroovaMusic or its Producer model in your research, please cite
the [GroovaMusic technical report](https://arxiv.org/abs/2612.48515).
If your work also builds on [GroovaScore](https://arxiv.org/abs/2612.11348)
or [MSVAE](https://arxiv.org/abs/2610.17187), please cite the corresponding
papers below.

```bibtex
@misc{cui2026groovamusic,
  title         = {{GroovaMusic}: An End-to-End Music Generation Agent Built Around a Stable Autoregressive Text-to-Music Model with Continuous Representations},
  author        = {Zhiyu Cui and Guobin Ma and Yiyuan Peng and Ruian Tie and Lifang Wang and Xinda Wu and Haoyu Wang and Fangqing Teng and Huan Wang and Guochen Yu and Yuan Zhou and Jinjie Gu and Wei Cai and Xie Chen and Shuai Wang and Lei Xie and Pengcheng Zhu},
  year          = {2026},
  eprint        = {2612.48515},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  doi           = {10.48550/arXiv.2612.48515},
  url           = {https://arxiv.org/abs/2612.48515}
}

@misc{wu2026groovascore,
  title         = {{GroovaScore}: A Benchmark for Music Aesthetic Evaluation of Human-Created and {AI}-Generated Vocal and Instrumental Music},
  author        = {Xinda Wu and Haoyu Wang and Fangqing Teng and Zhiyu Cui and Chenyang Yang and Yiyuan Peng and Lifang Wang and Guobin Ma and Guochen Yu and Yuan Zhou and Jinjie Gu and Huan Wang and Pengcheng Zhu},
  year          = {2026},
  eprint        = {2612.11348},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  doi           = {10.48550/arXiv.2612.11348},
  url           = {https://arxiv.org/abs/2612.11348}
}

@misc{ma2026msvae,
  title         = {{MSVAE}: Rethinking Musical Semantics in Continuous Latent Spaces},
  author        = {Guobin Ma and Yuepeng Jiang and Dake Guo and Huakang Chen and Yuan Zhou and Lingxin Xiong and Wenkai Cheng and Jingbin Hu and Hanke Xie and Chunbo Hao and Wenhao Li and Ziqian Ning and Jixun Yao and Jian Zhao and Zhonglin Jiang and Yong Chen and Lei Xie and Pengcheng Zhu},
  year          = {2026},
  eprint        = {2610.17187},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  doi           = {10.48550/arXiv.2610.17187},
  url           = {https://arxiv.org/abs/2610.17187}
}
```

## 📫 Contact

Share your tracks, compare prompts, and swap tips with other creators in our **GroovaMusic WeChat group**.

We welcome your questions, comments, and suggestions for improving GroovaMusic.

Scan the QR code below with WeChat to join.

<p align="center">
  <img src="./assets/wechat-group.png" width="360" alt="QR code to join the GroovaMusic WeChat group">
</p>
