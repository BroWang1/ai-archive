# Tac-VLA

Tac-VLA 是一个融合视觉、触觉和语言信息的机器人动作预测模型。

## 快速开始

使用 Python 3.11 或 3.12，在项目根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python -m tac_vla.demo
python -m unittest discover -s tests -v
```

## 门控融合

每次规划时，[点云编码器](./tac_vla/fusion.py)只对指尖的三维触觉点云编码一次。生成动作时，门控根据当前动作特征和触觉特征，逐通道调节触觉信号的强度。无效或过期的观测不会改变原有预测。

```python
import torch
from tac_vla import TacVLAConfig, TactileFusion, Touch

cfg = TacVLAConfig.load()
fusion = TactileFusion(width=32, max_age_ms=cfg.max_age_ms)
h = torch.randn(1, 8, 32)
frame = Touch(
    xyz=torch.randn(1, 128, 3),
    mask=torch.ones(1, 128, dtype=torch.bool),
    valid=torch.tensor([True]),
    age_ms=torch.tensor([8.0]),
)
encoded = fusion.encode(frame)
fused, gate = fusion(h, encoded, mode=cfg.fusion_mode, return_gate=True)
torch.testing.assert_close(fused, h + gate * encoded.z[:, None, :])
```
