# Reproduce the NISQA Live Score head

## Check the published metrics

Download the `study` directory and run the following command from inside it. Python 3.12’s standard library is sufficient. It recomputes all metrics from the three prediction files and the split manifest, fits the median and affine controls using only the training rows and writes the per-recording CSV.

```sh
python metrics.py
```

The primary metric is the mean absolute difference between a model’s mapped 1–5 rating and the file-level NISQA listener mean. A positive signed error means the model rated the clip more highly than listeners did. Spearman correlation compares ranks and uses average ranks for ties. The condition-level version compares the means of the four recordings in each of 58 test conditions. A constant prediction has undefined correlation.

## Fit the head with FunASR

Use a fresh Python 3.12 environment with compatible CUDA builds of PyTorch and TorchAudio, FFmpeg and one BF16-capable GPU. The training and benchmark scripts use the same frozen Tiny revision. The study used three epochs, seed 42, learning rate 0.0001, a 2,048-token limit and the training recipe’s default batch settings. Only validation losses selected the exported epoch. [FunASR environment and training options](https://github.com/modelscope/FunASR/blob/4b967b149c597d7ae898288e0f50bb11453bb400/examples/qwen_audio_jev/finetune/README.md)

Start in an empty directory. Download the original `NISQA_Corpus.zip` (approximately 14.85 GiB) from the [publisher’s record](https://zenodo.org/records/4728081) and set `NISQA_ZIP` to its absolute path. The extractor verifies the archive digest and picks the degraded recordings and metadata for the three study splits.

```sh
git clone https://github.com/modelscope/FunASR.git
git -C FunASR checkout --detach 4b967b149c597d7ae898288e0f50bb11453bb400
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git
git -C Qwen-Audio-Jev checkout --detach 6dfc5d75b87f6128a3ad528db5fdb7e3d7a234bb
python -m pip install -e ./FunASR
python -m pip install -e './Qwen-Audio-Jev[hf]' soundfile
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir original-tiny
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live --include 'study/*.py' 'study/protocol.json' 'study/base-blobs.json' --local-dir recipe
mkdir work
cp recipe/study/*.py recipe/study/protocol.json recipe/study/base-blobs.json work/
cd work
python extract.py "$NISQA_ZIP" data
python experiment.py --jev ../Qwen-Audio-Jev --funasr ../FunASR --base ../original-tiny
python tensor_audit.py --base ../original-tiny
python metrics.py
```

`prepare.py` writes one Jev manifest per split. For each WAV it uses the same question and five ordered levels. The target is the file MOS minus one. `experiment.py` validates the input manifests, runs the FunASR trainer, selects the validation checkpoint, exports the Score head, then runs the official benchmark entry point on training and test recordings. `head/decision-head.json` records the original Tiny receipt and the learned weights’ SHA-256. See the recorded [environment](environment.json), [validation losses](selected.json) and [split checks](input-proof.json).

FunASR saves all six decision-head tensors in the training checkpoint. The `learned_tensors` field in `selected.json` lists those saved keys. A direct elementwise comparison against the original Tiny checkpoint identifies changes in the Score weight and bias. Both exported tensors match the selected epoch. [Elementwise check for all three heads](tensor-changes.json)
