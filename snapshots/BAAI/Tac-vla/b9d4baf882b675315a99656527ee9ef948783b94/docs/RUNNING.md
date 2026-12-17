# Tac-VLA 运行指南

Python 3.11 或 3.12。下列命令适用于 macOS 或 Linux，从项目根目录执行。

演示、训练和采样默认读取项目根目录的 `config.json`。复制该文件后可用 `--config custom.json` 指定另一份完整配置。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `tactile_input` | `point_cloud_xyz` | 三维触觉点云，形状为 B × N × 3 |
| `fusion_mode` | `gated` | 新训练和演示用的融合方式，可选 `gated` 或 `add` |
| `max_age_ms` | 100 | 触觉帧最大有效延迟，单位为毫秒 |
| `num_steps` | 10 | 动作采样步数 |
| `seed` | 47 | 随机种子 |

训练和采样时，`--max-age-ms` 和 `--seed` 可覆盖配置值。采样步数可用 `--steps` 覆盖。新训练可用 `--mode` 指定融合方式。加载已有适配器时，默认沿用它保存的融合方式，续训时不能更改。

## 1. 无权重演示

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tac_vla.demo
python -m unittest discover -s tests -v
```

示例以同一组随机动作特征和合成点云比较三种模式。输出中的 `readout_delta` 是所选模式与关闭触觉时的平均绝对输出差。`mean_gate` 是第一条样本所有动作位置和通道的平均权重。`mean_abs_change` 是融合前后的平均绝对特征差。`stale_max_change` 是过期样本的最大绝对特征差，预期为 0。它们只刻画数值行为，不能用于估计抓取成功率。

## 2. 用小尺寸模型检查 openpi 接口

以下命令在新的独立环境中安装 [openpi 官方 PyTorch 实现](https://github.com/Physical-Intelligence/openpi#pytorch-support)需要的 Transformers 替换文件，仅用于缩小尺寸的测试。执行前请确认当前环境是上一步新建的虚拟环境。这些命令会改写该环境中的部分 Transformers 文件。

```bash
set -e
python -m pip install transformers==4.53.2 pillow==11.3.0
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/Physical-Intelligence/openpi.git openpi-src
GIT_LFS_SKIP_SMUDGE=1 git -C openpi-src checkout --detach 215abfb217dbac7d5f1273282331b9b1866c0479
git -C openpi-src apply --check "$PWD/integration/tactile.patch"
git -C openpi-src apply "$PWD/integration/tactile.patch"
TX=$(python -c 'import sys, pathlib, transformers as t; p=pathlib.Path(t.__file__).resolve().parent; assert sys.prefix != sys.base_prefix and p.is_relative_to(sys.prefix) and t.__version__=="4.53.2"; print(p)')
cp -R openpi-src/src/openpi/models_pytorch/transformers_replace/. "$TX/"
PYTHONPATH="$PWD/openpi-src/src:$PWD" python tests/check_openpi.py --torch-only
```

该测试使用随机初始化的视觉塔、语言主干和动作专家，保留 openpi 的 PyTorch 前向传播、流匹配损失、缓存和去噪循环。测试把两个 Transformer 的宽度设为 64、深度设为 2，使用尺寸为 224 × 224 的合成图像、模拟词元和触觉点。它隔离了 JAX 配置和图像缩放依赖。该测试没有载入完整预训练模型，也没有验证实际传感器、真实任务或硬件时延。

## 3. 准备真实模型和输入

本项目的参考实现接入 Physical Intelligence 的 [π₀.₅](https://arxiv.org/abs/2504.16054)。使用真实数据训练时，需要配置[指定版本的完整 openpi 环境](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)，包括其 JAX 依赖、官方 Transformers 替换文件，以及本项目的接入补丁。安装 openpi 时可设置 `UV_LINK_MODE=copy`，避免补丁影响共享依赖缓存。使用已应用补丁的 openpi 源码。官方 PyTorch 类的原始权重键保持不变，运行入口为 `python -m tac_vla.cli`。直接运行原仓库的默认训练或服务脚本不会加入触觉。

命令行默认采用 [Pi0Config(pi05=True)](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py#L18-L51)，关闭自动编译。基座文件应为匹配配置的 openpi PyTorch 单文件 `model.safetensors`。其他动作维度或时域请在 Python 中将匹配的配置传给 `load_pi05(config=...)`，并设置 `pytorch_compile_mode=None`。

每个输入文件是一批已经过基座预处理的张量，采用 Safetensors 格式。B 表示批大小，N 为补齐后的点数，L 为词元数，H 为动作序列长度，A 为动作维度。默认 H=50、A=32。

| 字段 | 形状与类型 | 要求 |
| --- | --- | --- |
| `images.<camera>` | B × 3 × 224 × 224，float32 | 三路图像，范围为 −1 到 1 |
| `image_masks.<camera>` | B，bool | 相机有效标志。缺失相机填零图并设为 false |
| `state` | B × A，float32 | 与基座一致的归一化状态 |
| `tokenized_prompt` | B × L，int64 | 用基座分词器编码指令和离散状态 |
| `tokenized_prompt_mask` | B × L，bool | 有效词元 |
| `actions` | B × H × A，float32 | 训练用的归一化示范动作，采样时可省略 |
| `touch.xyz` | B × N × 3，float32 | 固定传感器坐标系中的三维点 |
| `touch.mask` | B × N，bool | 有效点为 true，补齐点为 false |
| `touch.valid` | B，bool | 传感器在线、观测已到达且标定有效 |
| `touch.age_ms` | B，float32 | 决策时间减去采集时间，单位为毫秒 |
| `touch.no_contact` | B，bool，可选 | 明确观测到无接触时为 true，优先于点掩码 |

三路相机名称为 `base_0_rgb`、`left_wrist_0_rgb` 和 `right_wrist_0_rgb`。输入张量用 `safetensors.torch.save_file` 保存。默认 π₀.₅ 配置需要把状态写入提示词，仅更新 `state` 张量不会改变动作专家接收的状态信息。

触觉数据应先在相同时间基准下对齐，每次决策选择截至当时已收到的最新有效帧。不要使用未来观测。多指点云应先转换至共同坐标系。使用训练集确定的固定尺度，避免逐帧居中导致接触位置丢失。空点集默认视作缺失。对传感器确认的无接触状态，显式设置 `touch.no_contact` 和 `touch.valid`。数据缺失整批会跳过更新。

## 4. 训练与采样

以下路径是示例。训练目录只放已经处理好的批次文件。适配器文件独立保存，不包含 π₀.₅ 基座。实例化时先严格加载基座，再载入适配器。

```bash
python -m tac_vla.cli train --base weights/model.safetensors \
  --data batches/train --output results/tactile.safetensors \
  --epochs 1 --lr 0.0001

python -m tac_vla.cli sample --base weights/model.safetensors \
  --adapter results/tactile.safetensors --data batches/test/001.safetensors \
  --output results/prediction.safetensors
```

对照实验用 `--mode add` 单独训练固定相加版本。关闭触觉可使用 `--mode off`，此时不需要适配器。对照采样使用相同的输入、种子和步数。阈值必须与保存适配器时一致。已有输出文件不会被覆盖。

采样文件只有 `actions_normalized`。在真实机器人上使用前，还需要完成本体适配、动作反归一化和独立的实机验证。这里没有机器人控制接口。
