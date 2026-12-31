# LLaDA3.0-Live Talker

Use a complete local copy of this directory. Review the Python files before loading. With Python 3.12 and a CUDA build of PyTorch installed, run `python -m pip install -r requirements.txt` here. The separate text normalization dependency is optional for basic synthesis.

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "./talker", trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16
).cuda().eval()
audio = model.generate_audio("你好，这是语音合成验证。", language="zh", seed=43)
audio.save("reply.wav")
print(audio.stats)
```

Run the Python example from the parent of this directory. For the streaming command, run `python infer_demo.py --model_dir . --text "你好" --stream --out reply.wav` inside the Talker directory. The output is mono 24 kHz audio. Each frame holds 1,920 samples. Use only spoken text as input. With the same seed, processing choices and kernels can still change the waveform.

The single safetensors file contains the Talker, temporal MTP, feedback layers and speech decoder. The speaker table and decoder configuration are in config.json.

Use the matching Python files when updating the snapshot. Transformers 5.2 restores the waveform decoder's non-persistent rotary frequencies after loading on the meta device. If upgrading an earlier local copy, restart Python after replacing the modeling files. The weights are unchanged.
