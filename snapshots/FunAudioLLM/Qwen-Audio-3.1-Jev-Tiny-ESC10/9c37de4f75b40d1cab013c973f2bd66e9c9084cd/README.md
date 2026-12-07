---
library_name: transformers
pipeline_tag: audio-classification
license: cc-by-nc-sa-4.0
base_model: FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny
base_model_relation: finetune
tags:
- audio
- environmental-sound-classification
- esc-10
- qwen-audio-jev
---

# Qwen-Audio-3.1-Jev-Tiny-ESC10

This checkpoint classifies a five-second recording into one of ten environmental sound categories. It uses the Choice head of Qwen-Audio-3.1-Jev-Tiny. On ESC-10 fold 5, it classified 76 of 80 clips correctly, compared with 59 for the original Tiny checkpoint. [Reproduce the run in the ESC-10 notebook](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/esc10.ipynb)

## Classify a clip

[Open the ESC-10 classifier with a sea-waves recording](https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev?demo=esc10-waves), then select **Classify sound**. You can replace the sample with your own short recording.

### Use Transformers on a CPU

Install PyTorch, Transformers 5.3.0 and FFmpeg. The standard audio classification pipeline accepts a file path, a URL or a mono 16 kHz NumPy waveform. The fixed question and ten label names are stored with this checkpoint.

```python
from transformers import pipeline

classify = pipeline(
    "audio-classification",
    model="FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10",
    trust_remote_code=True,
    device=-1,
    dtype="float32",
)
clip = (
    "https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev/resolve/"
    "81e4fe343709edfd92ea80f16a1062a1e7148887/examples/esc10/5-200461-A-11.wav"
)
print(classify(clip, top_k=1))
```

The sample returns `sea waves` with a score of about 0.914. Replace `clip` with your own file path, or set `top_k=None` to return all ten probabilities. The checkpoint includes the Python model and feature extractor loaded by `trust_remote_code=True`. [Recording credit](https://freesound.org/s/200461/)

### Use the Jev SDK

For local inference, install the Jev SDK and its audio dependencies. The example below uses a Linux CPU. Set `gpus=1` for a single BF16-capable CUDA GPU. For your own recording, set `audio` to its local path. Keep the question and option order shown below. [Native CPU setup](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/0ffde358c60f7a5dde17968639e57a50ad3f4acd/docs/environment.md#run-jev-tiny-on-cpu) · [Q8 weights and C++ instructions](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10-GGUF) · [Clip attribution](https://freesound.org/s/200461/)

```python
from urllib.request import urlretrieve

from huggingface_hub import snapshot_download
from qwen_audio_jev import JevModel

checkpoint = snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10")
audio, _ = urlretrieve(
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/"
    "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/audio/5-200461-A-11.wav",
    "5-200461-A-11.wav",
)
labels = [
    "chainsaw", "clock tick", "crackling fire", "crying baby", "dog",
    "helicopter", "rain", "rooster", "sea waves", "sneezing",
]
result = JevModel(checkpoint=checkpoint, gpus=0).predict(
    audio=audio,
    question="Which sound is most prominent in audio_0?",
    task="choice",
    criteria=labels,
)
answer = result["answers"]["q1"]
print(answer["choice"], answer["probabilities"][answer["choice"]])
```

## Training and evaluation

The run used ESC-10's 400 clips and its original source-grouped folds. Folds 1–3 supplied 240 training clips, fold 4 supplied 80 validation clips, and fold 5 supplied 80 test clips with eight per category. Each source recording appeared in a single split. The FunASR recipe ran for two epochs with a learning rate of `0.0001` and seed `42`. It exported the checkpoint with the lowest validation loss. Only the Choice head's weight and bias changed. [FunASR recipe](https://github.com/modelscope/FunASR/tree/f8895a94579f2aa1f1048e740b95f6c13eaae21b/examples/qwen_audio_jev/finetune) · [Jev SDK revision](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/d26fb1c0de7ab24f44f146932f8ce49e627ba843) · [Original Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

| Model | Correct / total | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Original Tiny | 59 / 80 | 73.75% | 0.7006 |
| ESC-10 fine-tune | 76 / 80 | 95.00% | 0.9488 |

Listen to all 80 held-out clips and compare each reference label with the original and fine-tuned Tiny predictions in the [fold 5 evaluation dataset](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-ESC10-Fold5-Predictions).

The [five-fold evaluation](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-ESC10-CrossValidation) repeats the training recipe with each official fold held out in turn. It includes all 400 out-of-fold predictions and the ten class probabilities from each model. Each fold has its own trained head. This downloadable checkpoint is the one trained for the fold-5 experiment.

These results cover one fixed fold, one seed and the exact ten-option request above. Three rain clips and one crackling fire clip account for the four remaining errors. Performance with other prompts, option orders, acoustic domains and categories is unmeasured.

## Post-SFT probability calibration on fold 5

One optional RLCD run started with this released ESC-10 checkpoint. It trained the Choice head on 40 recordings (four per class), selected the first of two epochs on 20 separate validation recordings, and evaluated all 80 recordings in test fold 5. All 80 predicted labels stayed the same, including the four errors. The probabilities changed, and both calibration metrics were worse on this test fold.

| Test metric | Supervised checkpoint | After RLCD |
|---|---:|---:|
| Correct recordings | 76 / 80 | 76 / 80 |
| Multiclass Brier, lower is better | 0.07137 | 0.07273 |
| Ten-bin top-label calibration error, lower is better | 3.16% | 3.53% |

On a rain recording that both runs classified as crackling fire, the probability for the wrong answer rose from 60.62% to 62.82%. [Listen to the recording](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-ESC10-Fold5-Predictions/viewer/default/test?row=18) · [All 1,600 before-and-after probabilities](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10/resolve/main/evaluation/rlcd-fold5/predictions.csv)

The run used one NVIDIA L20Z, BF16 weights, learning rate 0.00005 and seed 42. Each forward sampled 32 actions with 5% uniform exploration. Validation used the exact multiclass Brier score. The released model at the root of this repository is the supervised checkpoint. The experiment folder contains the selected Choice head, the split IDs and both code revisions. [Reproduce this run with the same manifests](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10/blob/main/evaluation/rlcd-fold5/README.md) · [Run details and revisions](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10/blob/main/evaluation/rlcd-fold5/run.json) · [Training guide](https://github.com/modelscope/FunASR/blob/d7379ad0beb1cbfb848a084b04a27337ac3a943c/examples/qwen_audio_jev/finetune/README.md#calibrate-after-supervised-training)

## Attribution and licensing

The adapted weights build on FunAudioLLM's Qwen-Audio-3.1-Jev-Tiny and carry the same CC BY-NC-SA 4.0 license. Bundled code and third-party assets carry their original notices. [Weight license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10/blob/main/LICENSE) · [Third-party notices](./THIRD_PARTY_NOTICES.md)

Karol J. Piczak compiled ESC-50 from recordings contributed by Freesound creators. This run used the ESC-10 subset distributed under CC BY. The dataset license lists credits for each clip. [ESC dataset and license](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6#license) · [Recording credits](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) · [Piczak, ACM Multimedia 2015](https://doi.org/10.1145/2733373.2806390)
