# LemonJev 4B 快速开始

**Model ID:** `lemonjev-4b-decision-20261202-v1`

本目录是完整的本地推理包：复制整个目录即可使用，不需要额外下载基座、adapter 或
外部代码。只接受文本/JSON 状态，输出 choice、noul、score 三类决策；不生成聊天文本，
不支持图片或视频。

## 1. 环境

- 推荐 Python 3.12；安装与硬件匹配的 PyTorch（本包已在 PyTorch 2.10 + Transformers 5.8 验证）。
- 建议至少 16 GB 显存；权重约 8.5 GiB，长输入还需要额外运行内存。CPU 可用但较慢。
- PPU/其他厂商环境须保留厂商 PyTorch，**不要用通用 CUDA wheel 覆盖**。
- 在已有 PyTorch 环境中安装其余依赖：

```bash
# 在本目录内运行
python -m pip install -r requirements.txt
python verify.py
```

模型加载和推理只访问本目录。请保留随包 tokenizer，不要根据通用 tokenizer 警告
自动替换正则或词表，这会改变输入编码。

## 2. 一条命令推理

```bash
python model.py --device cuda:0 --input example.json
# 自动选择设备：
python model.py --input example.json
# CPU：
python model.py --device cpu --input example.json
```

`example.json` 是可直接运行的中文示例，包含三种题型。也支持从任意工作目录调用：

```bash
python /path/to/model-folder/model.py --device cuda:0 --input /path/to/request.json
```

输入格式：

```json
{"state":"客户希望申请退款","questions":{"intent":{"type":"choice","instructions":"判断主要诉求","criteria":{"refund":"退款","delivery":"物流"}}}}
```

- `state`：字符串、列表或 JSON 对象。
- `questions`：以问题名为 key 的对象，一次最多 256 个问题；每个问题独立处理。
- `choice`：`criteria` 是 1–255 个选项的对象；返回选项概率、`choice` 和 `confidence`。
- `noul`：返回 `noul`，范围 0–1，表示肯定答案的概率；可选
  `criteria={"false":"否的含义","true":"是的含义"}`。
- `score`：`criteria` 是 2–255 个有序描述；返回**从 0 开始的等级期望值**及分布，
  不保证为整数。

温度和输入渲染由运行配置自动应用，**不要再次除以温度或自行套聊天模板**。
输入上限 8192 tokens（包含模板）；超限会明确报错，不会静默截断。

## 3. Python

```python
from model import DecisionModel

model = DecisionModel(".", device="cuda:0")   # device="auto" / "cpu" 亦可
result = model.predict({
    "state": "订单已经收到，但商品损坏。客户希望退货并退款。",
    "questions": {
        "intent": {
            "type": "choice",
            "instructions": "客户的主要诉求是什么？",
            "criteria": {"refund": "退货退款", "delivery": "查询物流"},
        },
        "damaged": {"type": "noul", "instructions": "客户是否表示商品损坏？"},
    },
})
print(result["answers"]["intent"])
```

批量或多问题场景：把每个问题放进 `questions` 一次请求，运行时会为每个问题单独渲染
并批量前向、取最后一个有效 token 的读数；不同问题之间互不影响。

## 4. 常见问题

| 现象 | 处理 |
|---|---|
| `Input exceeds the context limit` | 缩短 state 或选项描述；本包不会截断输入 |
| 加载时报 `trust_remote_code` | 保持本目录完整，不要删除 `modeling_lemondecider.py` / `configuration_lemondecider.py` |
| 显存不足 | 改用 `--device cpu`，或减少单次请求中的问题数量 |
| 校验失败 | 不要手工修改权重或 JSON；重新解压/复制完整目录后运行 `python verify.py` |

## 5. 许可

- Backbone：Qwen3.5，Copyright 2026 Alibaba Cloud，Apache License 2.0（`LICENSE`）。
- 决策协议组件：Copyright (c) 2026 Denis Yarats，MIT License（`LICENSE.code`）。
- 完整归属见 `NOTICE`。本包不含训练数据或训练日志。