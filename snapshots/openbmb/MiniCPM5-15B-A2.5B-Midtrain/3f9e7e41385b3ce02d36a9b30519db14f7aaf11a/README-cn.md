---
license: apache-2.0
language:
  - zh
  - en
library_name: transformers
pipeline_tag: text-generation
tags:
  - minicpm
  - minicpm5
  - moe
  - text-generation
  - long-context
  - tool-calling
  - on-device
  - edge-ai
datasets:
  - openbmb/Ultra-FineWeb
  - openbmb/UltraX-Preview
  - openbmb/Ultra-FineWeb-L3
  - openbmb/UltraData-Math
  - openbmb/UltraData-Code
  - openbmb/UltraData-SFT-2605
  - openbmb/UltraData-SFT-Agent-2609
  - openbmb/UltraData-RL-2609
---

![](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/assets/minicpm_logo.png)

[MiniCPM 技术报告](https://arxiv.org/pdf/2506.07900) | [MiniCPM 知识库](https://modelbest.feishu.cn/wiki/UtWxwcERfiRIpIkBOjuc3h9tn1D) | [GitHub 仓库](https://github.com/OpenBMB/MiniCPM) | [UltraData](https://openbmb.cn/ultradata/) | [在线 Demo](https://huggingface.co/spaces/openbmb/MiniCPM5-15B-A2.5B-Demo)

[English](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Midtrain/blob/main/README.md) | 中文

## ✨亮点

MiniCPM5-15B-A2.5B 是 MiniCPM5 系列的一款稀疏混合专家（MoE）模型，面向端侧智能体设计。

- 📱 **高效的端侧智能体基座**：面向端侧智能体设计，MiniCPM5-15B-A2.5B 在手机与 PC 上本地提供高效推理。模型兼容 Codex、Claude Code、DeepSeek Harness、WorkBuddy 等 Agent Harness，具备通用的工作智能体与代码智能体能力，在提供可靠智能体服务的同时，确保用户隐私数据全程留在端侧。
- ⚡ **端侧推理速度**：在 iPhone 18 Pro Max 上，无内存限制情况下，MiniCPM5-15B-A2.5B 的解码速度可达 52 tokens/s。在 LES 1.0 的基础上，MiniCPM5-15B-A2.5B 进一步引入原生预取路由训练，将专家预取预测准确率平均提升约 11%，在内存占用约 3 GB 的条件下，其在 iPhone 18 Pro Max 上的解码速度可达 30 tokens/s。
- 🏆 **20B 以下最强模型**：MiniCPM5-15B-A2.5B 展现出极高的能力密度，在仅使用不到一半参数量的情况下，综合能力超越 Qwen3.6-35B-A3B。在权威评测 AA-Index 榜单上取得 11 分，位列 20B 以下模型第一。
- 🧠 **达到 IMO/CMO 金牌水准的推理能力**：MiniCPM5-15B-A2.5B 正式参加 2026 年中国数学奥林匹克竞赛（CMO 2026）决赛，在 126 分满分的比赛中拿到 123 分并获得官方金牌认证。该模型在 2026 年国际数学奥林匹克（IMO 2026）的自测中取得 32 分，超过 29 分的金牌分数线。MiniCPM5-15B-A2.5B 是首个达到 IMO 金牌水平的端侧模型。

<div style="margin-top:18px"><svg viewBox="0 0 950 570" xmlns="http://www.w3.org/2000/svg">
<text x="16" y="28" font-size="16" font-weight="600" fill="currentColor">各能力维度雷达图</text>
<g class="radar-legend" font-size="13" fill="currentColor" stroke-width="1.7">
<line x1="154" x2="182" y1="62" y2="62" stroke="#1D6FD0" stroke-width="2.4"/>
<text x="190" y="67" font-weight="700">MiniCPM5-15B-A2.5B</text>
<line x1="365" x2="393" y1="62" y2="62" stroke="#d35727" stroke-dasharray="8 4"/>
<text x="401" y="67">Qwen3.6-35B-A3B</text>
<line x1="576" x2="604" y1="62" y2="62" stroke="#7750ab" stroke-dasharray="3 3"/>
<text x="612" y="67">Qwen3.5-35B-A3B</text>
<line x1="154" x2="182" y1="86" y2="86" stroke="#168361" stroke-dasharray="11 4"/>
<text x="190" y="91">Gemma-4-26B-A4B-it</text>
<line x1="365" x2="393" y1="86" y2="86" stroke="#b13e69" stroke-dasharray="7 3 2 3"/>
<text x="401" y="91">LFM2.5-24B-A2B</text>
<line x1="576" x2="604" y1="86" y2="86" stroke="#8796a8" stroke-dasharray="2 4"/>
<text x="612" y="91">Nemotron-Lightning-30B-A3B</text>
</g>
<g class="radar-plot" transform="translate(135 40)">
<polygon points="340.0,255.0 364.7,265.3 375.0,290.0 364.7,314.7 340.0,325.0 315.3,314.7 305.0,290.0 315.3,265.3" fill="none" stroke="rgba(128,128,128,0.18)" stroke-width="0.8"/>
<polygon points="340.0,220.0 389.5,240.5 410.0,290.0 389.5,339.5 340.0,360.0 290.5,339.5 270.0,290.0 290.5,240.5" fill="none" stroke="rgba(128,128,128,0.18)" stroke-width="0.8"/>
<polygon points="340.0,185.0 414.2,215.8 445.0,290.0 414.2,364.2 340.0,395.0 265.8,364.2 235.0,290.0 265.8,215.8" fill="none" stroke="rgba(128,128,128,0.18)" stroke-width="0.8"/>
<polygon points="340.0,150.0 439.0,191.0 480.0,290.0 439.0,389.0 340.0,430.0 241.0,389.0 200.0,290.0 241.0,191.0" fill="none" stroke="rgba(128,128,128,0.18)" stroke-width="0.8"/>
<polygon points="340.0,115.0 463.7,166.3 515.0,290.0 463.7,413.7 340.0,465.0 216.3,413.7 165.0,290.0 216.3,166.3" fill="none" stroke="rgba(29,111,208,0.28)" stroke-width="1"/>
<g stroke="rgba(128,128,128,0.25)" stroke-width="0.8">
<line x1="340.0" y1="255.0" x2="340.0" y2="115.0"/>
<line x1="364.7" y1="265.3" x2="463.7" y2="166.3"/>
<line x1="375.0" y1="290.0" x2="515.0" y2="290.0"/>
<line x1="364.7" y1="314.7" x2="463.7" y2="413.7"/>
<line x1="340.0" y1="325.0" x2="340.0" y2="465.0"/>
<line x1="315.3" y1="314.7" x2="216.3" y2="413.7"/>
<line x1="305.0" y1="290.0" x2="165.0" y2="290.0"/>
<line x1="315.3" y1="265.3" x2="216.3" y2="166.3"/>
</g>
<g font-size="12" font-weight="600" fill="currentColor">
<text x="340.0" y="83.5" text-anchor="middle">通用知识<tspan class="radar-range" x="340.0" dy="15">分值范围：15-75</tspan></text>
<text x="486.0" y="144.0">数学推理<tspan class="radar-range" x="486.0" dy="15">分值范围：25-85</tspan></text>
<text x="546.5" y="287.0">代码推理<tspan class="radar-range" x="546.5" dy="15">分值范围：15-75</tspan></text>
<text x="486.0" y="436.0">指令遵循<tspan class="radar-range" x="486.0" dy="15">分值范围：25-85</tspan></text>
<text x="340.0" y="496.5" text-anchor="middle">长文本理解<tspan class="radar-range" x="340.0" dy="15">分值范围：25-85</tspan></text>
<text x="194.0" y="436.0" text-anchor="end">工具调用<tspan class="radar-range" x="194.0" dy="15">分值范围：10-70</tspan></text>
<text x="133.5" y="287.0" text-anchor="end">代码智能体<tspan class="radar-range" x="133.5" dy="15">分值范围：0-60</tspan></text>
<text x="194.0" y="144.0" text-anchor="end">通用智能体<tspan class="radar-range" x="194.0" dy="15">分值范围：0-60</tspan></text>
</g>
<g class="radar-series" fill="none" stroke-width="1.7" stroke-linejoin="round">
<polygon points="340.0,127.9 433.6,196.4 469.0,290.0 434.8,384.8 340.0,443.3 237.8,392.2 194.6,290.0 248.8,198.8" stroke="#d35727" stroke-dasharray="8 4"><title>Qwen3.6-35B-A3B</title></polygon>
<polygon points="340.0,127.7 432.6,197.4 465.9,290.0 440.4,390.4 340.0,444.0 241.8,388.2 203.2,290.0 255.9,205.9" stroke="#7750ab" stroke-dasharray="3 3"><title>Qwen3.5-35B-A3B</title></polygon>
<polygon points="340.0,130.4 426.0,204.0 468.6,290.0 447.6,397.6 340.0,416.9 253.5,376.5 223.0,290.0 256.9,206.9" stroke="#168361" stroke-dasharray="11 4"><title>Gemma-4-26B-A4B-it</title></polygon>
<polygon points="340.0,142.8 421.2,208.8 438.5,290.0 430.6,380.6 340.0,353.7 248.2,381.8 238.3,290.0 256.2,206.2" stroke="#b13e69" stroke-dasharray="7 3 2 3"><title>LFM2.5-24B-A2B</title></polygon>
<polygon points="340.0,174.4 415.1,214.9 441.2,290.0 432.1,382.1 340.0,392.8 255.6,374.4 228.7,290.0 254.7,204.7" stroke="#8796a8" stroke-dasharray="2 4"><title>Nemotron-Lightning-30B-A3B</title></polygon>
<polygon points="340.0,129.2 450.1,179.9 491.8,290.0 432.7,382.7 340.0,437.3 226.3,403.7 189.4,290.0 242.4,192.4" fill="#1D6FD0" fill-opacity="0.10" stroke="#1D6FD0" stroke-width="2.4"><title>MiniCPM5-15B-A2.5B</title></polygon>
</g>
<circle cx="340.0" cy="129.2" r="3" fill="#1D6FD0"/>
<circle cx="450.1" cy="179.9" r="3" fill="#1D6FD0"/>
<circle cx="491.8" cy="290.0" r="3" fill="#1D6FD0"/>
<circle cx="432.7" cy="382.7" r="3" fill="#1D6FD0"/>
<circle cx="340.0" cy="437.3" r="3" fill="#1D6FD0"/>
<circle cx="226.3" cy="403.7" r="3" fill="#1D6FD0"/>
<circle cx="189.4" cy="290.0" r="3" fill="#1D6FD0"/>
<circle cx="242.4" cy="192.4" r="3" fill="#1D6FD0"/>
</g>
</svg></div>

## 🎬 效果展示

MiniCPM5-15B-A2.5B 在本地独立完成多个 Agent 任务：自主规划、调用工具、逐步推进直到任务完成。

<p align="center">
<a href="https://youtu.be/wLtfCsiK6BQ"><img src="https://img.youtube.com/vi/wLtfCsiK6BQ/maxresdefault.jpg" alt="MiniCPM5-15B-A2.5B 效果展示" width="720"></a>
</p>

## 模型列表

你可以按运行环境选择对应模型格式：

**MiniCPM5-15B-A2.5B**

- **[MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B) · BF16 正式版（经 RL + OPD 后训练）
- **[MiniCPM5-15B-A2.5B-SFT](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-SFT)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-SFT) · BF16 SFT 单独 checkpoint（RL / OPD 之前）
- **[MiniCPM5-15B-A2.5B-Midtrain](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Midtrain)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-Midtrain) · BF16 mid-training checkpoint（SFT 之前） **👈 当前页面**
- **[MiniCPM5-15B-A2.5B-Base](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Base)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-Base) · BF16 base checkpoint（仅预训练）
- **[MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF) · GGUF，适用于 llama.cpp / Ollama / LM Studio
- **[MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF) · Q3_gud 量化的 GGUF 版本，适用于  [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)
- **[MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF) · Q4_K_M 量化的 GGUF 版本，适用于  [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)
- **[MiniCPM5-15B-A2.5B-MLX](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-MLX) · MLX 4-bit，适用于 Apple Silicon 上的 MLX-VLM
- **[MiniCPM5-15B-A2.5B-GPTQ](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GPTQ)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GPTQ) · GPTQ / 4bit 量化模型
- **[MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-DSpark) · DSpark 草稿模型，用于推理加速
- **[MiniCPM5-15B-A2.5B-DSpark-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-DSpark-GGUF) · GGUF 版本的 DSpark 草稿模型
- **[MiniCPM5-15B-A2.5B-LiteRT](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-LiteRT)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-LiteRT) · MiniCPM5-15B-A2.5B 的 LiteRT-LM 版本

**MiniCPM5 系列的其他模型：**

<details>
<summary>MiniCPM5-2B</summary>

- **[MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B) · BF16 正式版（经 RL + OPD 后训练）
- **[MiniCPM5-2B-SFT](https://huggingface.co/openbmb/MiniCPM5-2B-SFT)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-SFT) · BF16 SFT 单独 checkpoint（RL / OPD 之前）
- **[MiniCPM5-2B-Midtrain](https://huggingface.co/openbmb/MiniCPM5-2B-Midtrain)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-Midtrain) · BF16 mid-training checkpoint（SFT 之前）
- **[MiniCPM5-2B-Base](https://huggingface.co/openbmb/MiniCPM5-2B-Base)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-Base) · BF16 base checkpoint（仅预训练）
- **[MiniCPM5-2B-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-GGUF) · GGUF，适用于 llama.cpp / Ollama / LM Studio
- **[MiniCPM5-2B-MLX](https://huggingface.co/openbmb/MiniCPM5-2B-MLX)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-MLX) · MLX / 4bit，适用于 Apple Silicon
- **[MiniCPM5-2B-GPTQ](https://huggingface.co/openbmb/MiniCPM5-2B-GPTQ)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-GPTQ) · GPTQ / 4bit 量化模型
- **[MiniCPM5-2B-DSpark](https://huggingface.co/openbmb/MiniCPM5-2B-DSpark)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-DSpark) · DSpark 草稿模型，用于推理加速
- **[MiniCPM5-2B-DSpark-GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-DSpark-GGUF)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-DSpark-GGUF) · GGUF 版本的 DSpark 草稿模型
- **[MiniCPM5-2B-LiteRT](https://huggingface.co/litert-community/MiniCPM5-2B)** · [ModelScope](https://www.modelscope.cn/models/litert-community/MiniCPM5-2B) · MiniCPM5-2B 的 LiteRT-LM 版本

</details>

<details>
<summary>MiniCPM5-1B</summary>

- **[MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B) · BF16 正式版（经 RL + OPD 后训练）
- **[MiniCPM5-1B-SFT](https://huggingface.co/openbmb/MiniCPM5-1B-SFT)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-SFT) · BF16 SFT 单独 checkpoint（RL / OPD 之前）
- **[MiniCPM5-1B-Base](https://huggingface.co/openbmb/MiniCPM5-1B-Base)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-Base) · BF16 base checkpoint（仅预训练）
- **[MiniCPM5-1B-GGUF](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-GGUF) · GGUF，适用于 llama.cpp / Ollama / LM Studio
- **[MiniCPM5-1B-MLX](https://huggingface.co/openbmb/MiniCPM5-1B-MLX)** · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-MLX) · MLX / 4bit，适用于 Apple Silicon

</details>

## 模型信息

MiniCPM5-15B-A2.5B 具有以下特性：

- **类型**：Causal Language Model
- **架构**：`MiniCPM5MoEForCausalLM`
- **参数数量**：总参数量 15B，激活参数 2.5B
- **隐藏维度**：2,048
- **词表大小**：130,560
- **层数**：28
- **门控注意力（Gated Attention）**：
  - **注意力头（GQA）**：32 个 Q heads / 2 个 KV heads
  - **Head Dimension**：128
- **前馈网络**：
  - **Layer 0**：Dense MLP，中间维度 8,192
  - **Layer 1–27**：MoE
    - **路由专家数量**：160
    - **激活专家数量**：**16 Routed + 1 Shared**
    - **专家中间维度**：512
- **上下文长度**：524,288

## 简介

MiniCPM5-15B-A2.5B 是稀疏混合专家（MoE）模型，面向原生端侧智能体设计。模型可在手机、PC 等本地设备上运行，在有限资源下提供通用工作、代码开发、工具调用与复杂推理能力；支持混合思考模式和长上下文，能够融入真实的个人工作流，并让数据与执行过程留在用户设备上。

## 评测结果

在总参数 15B、激活参数 2.5B 的规模下，MiniCPM5-15B-A2.5B 取得了出色的表现，超越 30B 级 MoE 模型与 10B 级 Dense 模型。在全部参与对比的 MoE 模型中，它在 36 项基准中有 22 项排名第一，覆盖通用知识、数学、代码、长文本、工具调用与智能体任务。即便与部分 30B 级 Dense 模型相比，其表现依然具有竞争力，展现出极高的能力密度。

<div style="margin-top:18px">
<svg viewBox="0 0 1010 1570" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'PingFang SC','Microsoft YaHei',sans-serif">
<text x="4" y="30" font-size="24" font-weight="700" fill="#1D6FD0">MiniCPM5-15B-A2.5B 评测对比</text>
<g transform="translate(0,44)">
<rect x="200" y="4" width="92" height="1398" fill="#1D6FD0" fill-opacity="0.08"/>
<text x="467.0" y="21" text-anchor="middle" font-size="13" font-weight="600" fill="#1D6FD0">MoE 模型</text>
<line x1="296" x2="638" y1="29.5" y2="29.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="712.0" y="21" text-anchor="middle" font-size="13" font-weight="600" fill="#1D6FD0">10B 级 Dense 模型</text>
<line x1="646" x2="778" y1="29.5" y2="29.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="894.0" y="21" text-anchor="middle" font-size="13" font-weight="600" fill="#1D6FD0">30B 级 Dense 模型</text>
<line x1="786" x2="1002" y1="29.5" y2="29.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="246.0" y="40.1" text-anchor="middle" font-size="14" font-weight="600" fill="#1D6FD0">MiniCPM5-</text>
<text x="246.0" y="57.6" text-anchor="middle" font-size="14" font-weight="600" fill="#1D6FD0">15B-A2.5B</text>
<text x="327.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Qwen3.6-</text>
<text x="327.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">35B-A3B</text>
<text x="397.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Qwen3.5-</text>
<text x="397.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">35B-A3B</text>
<text x="467.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Gemma-4-</text>
<text x="467.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">26B-A4B-it</text>
<text x="537.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">LFM2.5-</text>
<text x="537.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">24B-A2B</text>
<text x="607.0" y="45.8" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Nemotron-</text>
<text x="607.0" y="61.4" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Lightning-</text>
<text x="607.0" y="77.0" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">30B-A3B</text>
<text x="677.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Qwen3.5-</text>
<text x="677.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">9B</text>
<text x="747.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Gemma-4-</text>
<text x="747.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">12B-it</text>
<text x="817.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Qwen3.6-</text>
<text x="817.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">27B</text>
<text x="887.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Qwen3.5-</text>
<text x="887.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">27B</text>
<text x="964.0" y="53.6" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Muse-</text>
<text x="964.0" y="69.2" text-anchor="middle" font-size="12.5" font-weight="500" fill="#1D6FD0">Glimmer-30B</text>
<line x1="4" x2="1006" y1="83" y2="83" stroke="#1D6FD0" stroke-width="2"/>
<rect x="4" y="84" width="1002" height="30" fill="#1D6FD0" fill-opacity="0.03"/>
<text x="18" y="104.0" font-size="13" font-weight="600" fill="currentColor">平均分</text>
<text x="246.0" y="104.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">64.4</text>
<text x="327.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">59.9</text>
<text x="397.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">58.7</text>
<text x="467.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">55.1</text>
<text x="537.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">49.5</text>
<text x="607.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">47.9</text>
<text x="677.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">53.7</text>
<text x="747.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">51.9</text>
<text x="817.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">63.0</text>
<text x="887.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">63.2</text>
<text x="964.0" y="104.0" text-anchor="middle" font-size="14" fill="currentColor">61.5</text>
<line x1="4" x2="1006" y1="113.5" y2="113.5" stroke="#808080" stroke-opacity="0.15"/>
<rect x="4" y="114" width="1002" height="26" fill="#1D6FD0" fill-opacity="0.14"/>
<text x="14" y="131.5" font-size="13" font-weight="600" fill="#1D6FD0">通用知识</text>
<line x1="4" x2="1006" y1="139.5" y2="139.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="18" y="160.0" font-size="13" font-weight="600" fill="currentColor">MMLU-Pro</text>
<text x="246.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">83.5</text>
<text x="327.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">84.7</text>
<text x="397.0" y="160.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">85.0</text>
<text x="467.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">83.9</text>
<text x="537.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">75.8</text>
<text x="607.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">80.6</text>
<text x="677.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">81.6</text>
<text x="747.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">77.2</text>
<text x="817.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">85.7</text>
<text x="887.0" y="160.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">85.8</text>
<text x="964.0" y="160.0" text-anchor="middle" font-size="14" fill="currentColor">83.4</text>
<line x1="4" x2="1006" y1="169.5" y2="169.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="190.0" font-size="13" font-weight="600" fill="currentColor">MMLU-Redux</text>
<text x="246.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">92.5</text>
<text x="327.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">93.0</text>
<text x="397.0" y="190.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">93.3</text>
<text x="467.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">91.9</text>
<text x="537.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">87.6</text>
<text x="607.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">38.7</text>
<text x="677.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">90.9</text>
<text x="747.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">90.4</text>
<text x="817.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">93.3</text>
<text x="887.0" y="190.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">93.6</text>
<text x="964.0" y="190.0" text-anchor="middle" font-size="14" fill="currentColor">85.6</text>
<line x1="4" x2="1006" y1="199.5" y2="199.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="220.0" font-size="13" font-weight="600" fill="currentColor">AA-HLE-Diamond</text>
<text x="246.0" y="220.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">8.0</text>
<text x="259.6" y="215.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="327.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">6.9</text>
<text x="340.6" y="215.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="397.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">4.9</text>
<text x="467.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">6.2</text>
<text x="480.6" y="215.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="537.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">5.2</text>
<text x="607.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">4.0</text>
<text x="677.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">4.8</text>
<text x="690.6" y="215.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="747.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">4.4</text>
<text x="817.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">6.6</text>
<text x="887.0" y="220.0" text-anchor="middle" font-size="14" fill="currentColor">6.2</text>
<text x="964.0" y="220.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">8.3</text>
<line x1="4" x2="1006" y1="229.5" y2="229.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="250.0" font-size="13" font-weight="600" fill="currentColor">GPQA-Diamond</text>
<text x="246.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">84.4</text>
<text x="327.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">84.1</text>
<text x="397.0" y="250.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">84.5</text>
<text x="467.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">79.2</text>
<text x="537.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">77.1</text>
<text x="607.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">72.7</text>
<text x="677.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">80.6</text>
<text x="747.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">75.3</text>
<text x="817.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">84.2</text>
<text x="887.0" y="250.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">85.8</text>
<text x="964.0" y="250.0" text-anchor="middle" font-size="14" fill="currentColor">82.9</text>
<line x1="4" x2="1006" y1="259.5" y2="259.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="280.0" font-size="13" font-weight="600" fill="currentColor">RBench</text>
<text x="246.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">76.2</text>
<text x="327.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">78.7</text>
<text x="397.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">80.1</text>
<text x="467.0" y="280.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">80.8</text>
<text x="537.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">69.8</text>
<text x="607.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">51.8</text>
<text x="677.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">76.2</text>
<text x="747.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">75.8</text>
<text x="817.0" y="280.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">82.8</text>
<text x="887.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">82.2</text>
<text x="964.0" y="280.0" text-anchor="middle" font-size="14" fill="currentColor">76.4</text>
<line x1="4" x2="1006" y1="289.5" y2="289.5" stroke="#808080" stroke-opacity="0.15"/>
<rect x="4" y="290" width="1002" height="26" fill="#1D6FD0" fill-opacity="0.14"/>
<text x="14" y="307.5" font-size="13" font-weight="600" fill="#1D6FD0">数学推理</text>
<line x1="4" x2="1006" y1="315.5" y2="315.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="18" y="336.0" font-size="13" font-weight="600" fill="currentColor">AIME 2025</text>
<text x="246.0" y="336.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">97.3</text>
<text x="327.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">92.3</text>
<text x="397.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">91.9</text>
<text x="467.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">88.3</text>
<text x="537.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">84.8</text>
<text x="607.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">87.1</text>
<text x="677.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">86.3</text>
<text x="747.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">81.9</text>
<text x="817.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">92.9</text>
<text x="887.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">92.3</text>
<text x="964.0" y="336.0" text-anchor="middle" font-size="14" fill="currentColor">94.6</text>
<line x1="4" x2="1006" y1="345.5" y2="345.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="366.0" font-size="13" font-weight="600" fill="currentColor">AIME 2026</text>
<text x="246.0" y="366.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">95.8</text>
<text x="327.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">89.2</text>
<text x="397.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">91.7</text>
<text x="467.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">87.5</text>
<text x="537.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">82.7</text>
<text x="607.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">86.0</text>
<text x="677.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">87.9</text>
<text x="747.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">82.1</text>
<text x="817.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">94.4</text>
<text x="887.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">93.1</text>
<text x="964.0" y="366.0" text-anchor="middle" font-size="14" fill="currentColor">93.1</text>
<line x1="4" x2="1006" y1="375.5" y2="375.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="396.0" font-size="13" font-weight="600" fill="currentColor">HMMT Feb 2026</text>
<text x="246.0" y="396.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">90.0</text>
<text x="327.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">80.9</text>
<text x="397.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">78.0</text>
<text x="467.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">76.0</text>
<text x="537.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">71.0</text>
<text x="607.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">71.6</text>
<text x="677.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">71.6</text>
<text x="747.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">63.8</text>
<text x="817.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">84.5</text>
<text x="887.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">81.4</text>
<text x="964.0" y="396.0" text-anchor="middle" font-size="14" fill="currentColor">82.0</text>
<line x1="4" x2="1006" y1="405.5" y2="405.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="426.0" font-size="13" font-weight="600" fill="currentColor">HMMT Nov 2026</text>
<text x="246.0" y="426.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">94.8</text>
<text x="327.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">92.5</text>
<text x="397.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">90.2</text>
<text x="467.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">87.5</text>
<text x="537.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">87.3</text>
<text x="607.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">86.0</text>
<text x="677.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">86.7</text>
<text x="747.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">83.8</text>
<text x="817.0" y="426.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">95.0</text>
<text x="887.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">91.9</text>
<text x="964.0" y="426.0" text-anchor="middle" font-size="14" fill="currentColor">90.0</text>
<line x1="4" x2="1006" y1="435.5" y2="435.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="456.0" font-size="13" font-weight="600" fill="currentColor">Apex 2025</text>
<text x="246.0" y="456.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">6.8</text>
<text x="327.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">4.7</text>
<text x="397.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">1.6</text>
<text x="467.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">2.1</text>
<text x="537.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">0.5</text>
<text x="607.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">1.0</text>
<text x="677.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">1.6</text>
<text x="747.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">1.0</text>
<text x="817.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">3.7</text>
<text x="887.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">1.0</text>
<text x="964.0" y="456.0" text-anchor="middle" font-size="14" fill="currentColor">3.1</text>
<line x1="4" x2="1006" y1="465.5" y2="465.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="486.0" font-size="13" font-weight="600" fill="currentColor">IMO-AnswerBench</text>
<text x="246.0" y="486.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">88.2</text>
<text x="327.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">79.6</text>
<text x="397.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">78.9</text>
<text x="467.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">74.1</text>
<text x="537.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">55.4</text>
<text x="607.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">33.8</text>
<text x="677.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">71.0</text>
<text x="747.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">77.8</text>
<text x="817.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">87.3</text>
<text x="887.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">84.2</text>
<text x="964.0" y="486.0" text-anchor="middle" font-size="14" fill="currentColor">83.8</text>
<line x1="4" x2="1006" y1="495.5" y2="495.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="516.0" font-size="13" font-weight="600" fill="currentColor">IMO-ProofBench</text>
<text x="246.0" y="516.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">64.1</text>
<text x="327.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">28.0</text>
<text x="397.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">30.7</text>
<text x="467.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">19.5</text>
<text x="537.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">32.7</text>
<text x="607.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">23.2</text>
<text x="677.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">22.7</text>
<text x="747.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">21.3</text>
<text x="817.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">35.8</text>
<text x="887.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">34.1</text>
<text x="964.0" y="516.0" text-anchor="middle" font-size="14" fill="currentColor">35.8</text>
<line x1="4" x2="1006" y1="525.5" y2="525.5" stroke="#808080" stroke-opacity="0.15"/>
<rect x="4" y="526" width="1002" height="26" fill="#1D6FD0" fill-opacity="0.14"/>
<text x="14" y="543.5" font-size="13" font-weight="600" fill="#1D6FD0">代码推理</text>
<line x1="4" x2="1006" y1="551.5" y2="551.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="18" y="572.0" font-size="13" font-weight="600" fill="currentColor">LCB-Pro 25Q2 (Easy)</text>
<text x="246.0" y="572.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">90.7</text>
<text x="327.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">84.5</text>
<text x="397.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">82.5</text>
<text x="467.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">79.4</text>
<text x="537.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">61.9</text>
<text x="607.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">62.9</text>
<text x="677.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">66.7</text>
<text x="747.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">79.4</text>
<text x="817.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">87.6</text>
<text x="887.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">89.7</text>
<text x="964.0" y="572.0" text-anchor="middle" font-size="14" fill="currentColor">89.7</text>
<line x1="4" x2="1006" y1="581.5" y2="581.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="602.0" font-size="13" font-weight="600" fill="currentColor">LCB-Pro 25Q2 (Medium)</text>
<text x="246.0" y="602.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">43.9</text>
<text x="327.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">26.3</text>
<text x="397.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">21.1</text>
<text x="467.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">26.3</text>
<text x="537.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">7.0</text>
<text x="607.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">8.8</text>
<text x="677.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">10.7</text>
<text x="747.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">24.6</text>
<text x="817.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">36.8</text>
<text x="887.0" y="602.0" text-anchor="middle" font-size="14" fill="currentColor">31.6</text>
<text x="964.0" y="602.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">47.4</text>
<line x1="4" x2="1006" y1="611.5" y2="611.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="632.0" font-size="13" font-weight="600" fill="currentColor">LiveCodeBench v6</text>
<text x="246.0" y="632.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">82.1</text>
<text x="327.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">73.0</text>
<text x="397.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">74.5</text>
<text x="467.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">76.0</text>
<text x="537.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">66.7</text>
<text x="607.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">71.4</text>
<text x="677.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">65.1</text>
<text x="747.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">72.0</text>
<text x="817.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">79.4</text>
<text x="887.0" y="632.0" text-anchor="middle" font-size="14" fill="currentColor">81.9</text>
<text x="964.0" y="632.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">83.4</text>
<line x1="4" x2="1006" y1="641.5" y2="641.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="662.0" font-size="13" font-weight="600" fill="currentColor">SciCode (wbg)</text>
<text x="246.0" y="662.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">43.5</text>
<text x="327.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">37.4</text>
<text x="397.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">37.7</text>
<text x="467.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">38.8</text>
<text x="537.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">33.3</text>
<text x="607.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">30.4</text>
<text x="677.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">28.8</text>
<text x="747.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">37.7</text>
<text x="817.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">41.7</text>
<text x="887.0" y="662.0" text-anchor="middle" font-size="14" fill="currentColor">40.5</text>
<text x="964.0" y="662.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">45.8</text>
<line x1="4" x2="1006" y1="671.5" y2="671.5" stroke="#808080" stroke-opacity="0.15"/>
<rect x="4" y="672" width="1002" height="26" fill="#1D6FD0" fill-opacity="0.14"/>
<text x="14" y="689.5" font-size="13" font-weight="600" fill="#1D6FD0">指令遵循</text>
<line x1="4" x2="1006" y1="697.5" y2="697.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="18" y="718.0" font-size="13" font-weight="600" fill="currentColor">Multi-IF</text>
<text x="246.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">80.7</text>
<text x="327.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">79.5</text>
<text x="397.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">80.1</text>
<text x="467.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">83.2</text>
<text x="537.0" y="718.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">85.0</text>
<text x="607.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">72.0</text>
<text x="677.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">78.2</text>
<text x="747.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">83.8</text>
<text x="817.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">81.3</text>
<text x="887.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">81.9</text>
<text x="964.0" y="718.0" text-anchor="middle" font-size="14" fill="currentColor">82.2</text>
<line x1="4" x2="1006" y1="727.5" y2="727.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="748.0" font-size="13" font-weight="600" fill="currentColor">MultiChallenge</text>
<text x="246.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">53.5</text>
<text x="327.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">56.1</text>
<text x="397.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">59.4</text>
<text x="467.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">58.8</text>
<text x="537.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">34.8</text>
<text x="607.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">54.7</text>
<text x="677.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">56.0</text>
<text x="747.0" y="748.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">61.1</text>
<text x="817.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">59.2</text>
<text x="887.0" y="748.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">62.8</text>
<text x="964.0" y="748.0" text-anchor="middle" font-size="14" fill="currentColor">58.5</text>
<line x1="4" x2="1006" y1="757.5" y2="757.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="778.0" font-size="13" font-weight="600" fill="currentColor">IFBench</text>
<text x="246.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">64.3</text>
<text x="327.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">66.7</text>
<text x="397.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">73.0</text>
<text x="467.0" y="778.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">83.7</text>
<text x="537.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">75.0</text>
<text x="607.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">70.7</text>
<text x="677.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">65.3</text>
<text x="747.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">76.7</text>
<text x="817.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">70.3</text>
<text x="887.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">78.3</text>
<text x="964.0" y="778.0" text-anchor="middle" font-size="14" fill="currentColor">75.3</text>
<line x1="4" x2="1006" y1="787.5" y2="787.5" stroke="#808080" stroke-opacity="0.15"/>
<rect x="4" y="788" width="1002" height="26" fill="#1D6FD0" fill-opacity="0.14"/>
<text x="14" y="805.5" font-size="13" font-weight="600" fill="#1D6FD0">长文本理解</text>
<line x1="4" x2="1006" y1="813.5" y2="813.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="18" y="834.0" font-size="13" font-weight="600" fill="currentColor">LongBench v2 128K</text>
<text x="246.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">51.1</text>
<text x="327.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">59.4</text>
<text x="397.0" y="834.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">60.6</text>
<text x="467.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">58.5</text>
<text x="537.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">38.6</text>
<text x="607.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">46.3</text>
<text x="677.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">56.1</text>
<text x="747.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">60.0</text>
<text x="817.0" y="834.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">61.2</text>
<text x="887.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">59.8</text>
<text x="964.0" y="834.0" text-anchor="middle" font-size="14" fill="currentColor">58.9</text>
<line x1="4" x2="1006" y1="843.5" y2="843.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="864.0" font-size="13" font-weight="600" fill="currentColor">AA-LCR v1.1</text>
<text x="246.0" y="864.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">76.0</text>
<text x="327.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">71.7</text>
<text x="344.8" y="859.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="397.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">72.0</text>
<text x="414.8" y="859.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="467.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">65.7</text>
<text x="484.8" y="859.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="537.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">32.7</text>
<text x="607.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">58.3</text>
<text x="677.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">70.0</text>
<text x="694.8" y="859.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="747.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">63.7</text>
<text x="764.8" y="859.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="817.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">77.3</text>
<text x="834.8" y="859.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="887.0" y="864.0" text-anchor="middle" font-size="14" fill="currentColor">77.7</text>
<text x="904.8" y="859.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="964.0" y="864.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">82.3</text>
<line x1="4" x2="1006" y1="873.5" y2="873.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="894.0" font-size="13" font-weight="600" fill="currentColor">GraphWalks 128K</text>
<text x="246.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">92.3</text>
<text x="327.0" y="894.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">96.0</text>
<text x="397.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">95.4</text>
<text x="467.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">68.9</text>
<text x="537.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">40.6</text>
<text x="607.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">57.6</text>
<text x="677.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">93.5</text>
<text x="747.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">67.1</text>
<text x="817.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">96.8</text>
<text x="887.0" y="894.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">97.0</text>
<text x="964.0" y="894.0" text-anchor="middle" font-size="14" fill="currentColor">81.9</text>
<line x1="4" x2="1006" y1="903.5" y2="903.5" stroke="#808080" stroke-opacity="0.15"/>
<rect x="4" y="904" width="1002" height="26" fill="#1D6FD0" fill-opacity="0.14"/>
<text x="14" y="921.5" font-size="13" font-weight="600" fill="#1D6FD0">工具调用</text>
<line x1="4" x2="1006" y1="929.5" y2="929.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="18" y="950.0" font-size="13" font-weight="600" fill="currentColor">BFCL v4</text>
<text x="246.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">65.1</text>
<text x="327.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">64.4</text>
<text x="397.0" y="950.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">67.3</text>
<text x="467.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">62.8</text>
<text x="537.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">56.6</text>
<text x="607.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">56.1</text>
<text x="677.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">66.1</text>
<text x="747.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">37.4</text>
<text x="817.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">65.6</text>
<text x="887.0" y="950.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">68.5</text>
<text x="964.0" y="950.0" text-anchor="middle" font-size="14" fill="currentColor">60.9</text>
<line x1="4" x2="1006" y1="959.5" y2="959.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="980.0" font-size="13" font-weight="600" fill="currentColor">AutomationBench (v1.0.6)</text>
<text x="246.0" y="980.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">26.2</text>
<text x="327.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">8.3</text>
<text x="397.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">2.8</text>
<text x="467.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">13.8</text>
<text x="537.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">9.5</text>
<text x="607.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">0.0</text>
<text x="677.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">4.3</text>
<text x="747.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">8.2</text>
<text x="817.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">14.5</text>
<text x="887.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">8.2</text>
<text x="964.0" y="980.0" text-anchor="middle" font-size="14" fill="currentColor">14.3</text>
<line x1="4" x2="1006" y1="989.5" y2="989.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1010.0" font-size="13" font-weight="600" fill="currentColor">τ³-Bench Banking</text>
<text x="246.0" y="1010.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">27.6</text>
<text x="327.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">8.8</text>
<text x="397.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">9.3</text>
<text x="467.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">12.9</text>
<text x="537.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">9.6</text>
<text x="607.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">7.2</text>
<text x="677.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">7.2</text>
<text x="747.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">7.2</text>
<text x="817.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">11.1</text>
<text x="887.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">9.0</text>
<text x="964.0" y="1010.0" text-anchor="middle" font-size="14" fill="currentColor">22.9</text>
<line x1="4" x2="1006" y1="1019.5" y2="1019.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1040.0" font-size="13" font-weight="600" fill="currentColor">τ³-Bench Telecom</text>
<text x="246.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">96.9</text>
<text x="327.0" y="1040.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">97.4</text>
<text x="397.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">84.0</text>
<text x="467.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">39.5</text>
<text x="537.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">76.8</text>
<text x="607.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">59.2</text>
<text x="677.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">90.4</text>
<text x="747.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">37.3</text>
<text x="817.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">92.3</text>
<text x="887.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">91.2</text>
<text x="964.0" y="1040.0" text-anchor="middle" font-size="14" fill="currentColor">75.2</text>
<line x1="4" x2="1006" y1="1049.5" y2="1049.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1070.0" font-size="13" font-weight="600" fill="currentColor">τ³-Bench Airline</text>
<text x="246.0" y="1070.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">86.0</text>
<text x="327.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">80.5</text>
<text x="397.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">80.5</text>
<text x="467.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">80.0</text>
<text x="537.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">77.5</text>
<text x="607.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">74.5</text>
<text x="677.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">80.5</text>
<text x="747.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">71.0</text>
<text x="817.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">83.5</text>
<text x="887.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">84.5</text>
<text x="964.0" y="1070.0" text-anchor="middle" font-size="14" fill="currentColor">85.5</text>
<line x1="4" x2="1006" y1="1079.5" y2="1079.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1100.0" font-size="13" font-weight="600" fill="currentColor">τ³-Bench Retail</text>
<text x="246.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">81.6</text>
<text x="327.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">82.2</text>
<text x="397.0" y="1100.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">83.3</text>
<text x="467.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">75.4</text>
<text x="537.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">73.7</text>
<text x="607.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">79.8</text>
<text x="677.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">79.6</text>
<text x="747.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">73.7</text>
<text x="817.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">83.8</text>
<text x="887.0" y="1100.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">85.3</text>
<text x="964.0" y="1100.0" text-anchor="middle" font-size="14" fill="currentColor">84.0</text>
<line x1="4" x2="1006" y1="1109.5" y2="1109.5" stroke="#808080" stroke-opacity="0.15"/>
<rect x="4" y="1110" width="1002" height="26" fill="#1D6FD0" fill-opacity="0.14"/>
<text x="14" y="1127.5" font-size="13" font-weight="600" fill="#1D6FD0">代码智能体</text>
<line x1="4" x2="1006" y1="1135.5" y2="1135.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="18" y="1156.0" font-size="13" font-weight="600" fill="currentColor">NL2Repo</text>
<text x="246.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">27.3</text>
<text x="327.0" y="1156.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">29.2</text>
<text x="397.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">25.9</text>
<text x="467.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">22.2</text>
<text x="537.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">14.3</text>
<text x="607.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">16.7</text>
<text x="677.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">15.8</text>
<text x="747.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">13.5</text>
<text x="817.0" y="1156.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">29.3</text>
<text x="887.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">26.2</text>
<text x="964.0" y="1156.0" text-anchor="middle" font-size="14" fill="currentColor">26.5</text>
<line x1="4" x2="1006" y1="1165.5" y2="1165.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1186.0" font-size="13" font-weight="600" fill="currentColor">SWE-Bench Verified</text>
<text x="246.0" y="1186.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">68.4</text>
<text x="327.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">67.8</text>
<text x="397.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">66.4</text>
<text x="467.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">58.4</text>
<text x="537.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">47.4</text>
<text x="607.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">53.2</text>
<text x="677.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">59.8</text>
<text x="747.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">44.2</text>
<text x="817.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">70.7</text>
<text x="887.0" y="1186.0" text-anchor="middle" font-size="14" fill="currentColor">70.2</text>
<text x="964.0" y="1186.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">72.0</text>
<line x1="4" x2="1006" y1="1195.5" y2="1195.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1216.0" font-size="13" font-weight="600" fill="currentColor">SWE-Bench Pro Verified</text>
<text x="246.0" y="1216.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">52.2</text>
<text x="327.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">47.3</text>
<text x="397.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">41.7</text>
<text x="467.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">20.9</text>
<text x="537.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">20.4</text>
<text x="607.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">27.2</text>
<text x="677.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">35.2</text>
<text x="747.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">21.9</text>
<text x="817.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">50.6</text>
<text x="887.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">46.7</text>
<text x="964.0" y="1216.0" text-anchor="middle" font-size="14" fill="currentColor">44.9</text>
<line x1="4" x2="1006" y1="1225.5" y2="1225.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1246.0" font-size="13" font-weight="600" fill="currentColor">Terminal-Bench v2.1</text>
<text x="246.0" y="1246.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">50.2</text>
<text x="327.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">44.9</text>
<text x="397.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">40.5</text>
<text x="467.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">39.0</text>
<text x="537.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">32.2</text>
<text x="607.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">33.7</text>
<text x="677.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">29.2</text>
<text x="747.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">27.3</text>
<text x="817.0" y="1246.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">60.7</text>
<text x="887.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">41.6</text>
<text x="964.0" y="1246.0" text-anchor="middle" font-size="14" fill="currentColor">50.2</text>
<line x1="4" x2="1006" y1="1255.5" y2="1255.5" stroke="#808080" stroke-opacity="0.15"/>
<rect x="4" y="1256" width="1002" height="26" fill="#1D6FD0" fill-opacity="0.14"/>
<text x="14" y="1273.5" font-size="13" font-weight="600" fill="#1D6FD0">通用智能体</text>
<line x1="4" x2="1006" y1="1281.5" y2="1281.5" stroke="#1D6FD0" stroke-opacity="0.2"/>
<text x="18" y="1302.0" font-size="13" font-weight="600" fill="currentColor">Claw-Gym</text>
<text x="246.0" y="1302.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">73.2</text>
<text x="327.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">64.5</text>
<text x="397.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">62.9</text>
<text x="467.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">72.0</text>
<text x="537.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">49.7</text>
<text x="607.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">68.5</text>
<text x="677.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">56.5</text>
<text x="747.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">69.4</text>
<text x="817.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">65.1</text>
<text x="887.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">63.6</text>
<text x="964.0" y="1302.0" text-anchor="middle" font-size="14" fill="currentColor">65.1</text>
<line x1="4" x2="1006" y1="1311.5" y2="1311.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1332.0" font-size="13" font-weight="600" fill="currentColor">QwenClaw</text>
<text x="246.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">52.0</text>
<text x="327.0" y="1332.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">53.4</text>
<text x="397.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">47.3</text>
<text x="467.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">39.1</text>
<text x="537.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">47.6</text>
<text x="607.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">47.9</text>
<text x="677.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">44.2</text>
<text x="747.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">37.2</text>
<text x="817.0" y="1332.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">54.9</text>
<text x="887.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">51.0</text>
<text x="964.0" y="1332.0" text-anchor="middle" font-size="14" fill="currentColor">53.1</text>
<line x1="4" x2="1006" y1="1341.5" y2="1341.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1362.0" font-size="13" font-weight="600" fill="currentColor">AA-Briefcase v1.1</text>
<text x="246.0" y="1362.0" text-anchor="middle" font-size="14" font-weight="700" fill="currentColor">14.6</text>
<text x="263.8" y="1357.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="327.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">10.7</text>
<text x="344.8" y="1357.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="397.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">2.8</text>
<text x="410.6" y="1357.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="467.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">0.0</text>
<text x="480.6" y="1357.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="537.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">--</text>
<text x="607.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">3.6</text>
<text x="620.6" y="1357.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="677.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">0.0</text>
<text x="690.6" y="1357.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="747.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">--</text>
<text x="817.0" y="1362.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">15.9</text>
<text x="834.8" y="1357.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<text x="887.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">--</text>
<text x="964.0" y="1362.0" text-anchor="middle" font-size="14" fill="currentColor">0.0</text>
<text x="977.6" y="1357.0" font-size="10" fill="currentColor" fill-opacity="0.7">*</text>
<line x1="4" x2="1006" y1="1371.5" y2="1371.5" stroke="#808080" stroke-opacity="0.15"/>
<text x="18" y="1392.0" font-size="13" font-weight="600" fill="currentColor">GDPval-AA v2.1</text>
<text x="246.0" y="1392.0" text-anchor="middle" font-size="14" font-weight="700" fill="#1D6FD0">36.7</text>
<text x="327.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">32.6</text>
<text x="397.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">30.8</text>
<text x="467.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">30.4</text>
<text x="537.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">10.0</text>
<text x="607.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">26.9</text>
<text x="677.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">11.3</text>
<text x="747.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">6.3</text>
<text x="817.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">33.6</text>
<text x="887.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">28.0</text>
<text x="964.0" y="1392.0" text-anchor="middle" font-size="14" fill="currentColor">35.0</text>
<line x1="4" x2="1006" y1="1401.5" y2="1401.5" stroke="#808080" stroke-opacity="0.15"/>
<line x1="292" x2="292" y1="4" y2="1402" stroke="#1D6FD0" stroke-opacity="0.25"/>
<line x1="642" x2="642" y1="4" y2="1402" stroke="#1D6FD0" stroke-opacity="0.25"/>
<line x1="782" x2="782" y1="4" y2="1402" stroke="#1D6FD0" stroke-opacity="0.25"/>
</g>
<text x="4.0" y="1476.0" xml:space="preserve" font-size="13" fill="currentColor" fill-opacity="0.75">1. <tspan font-weight="700" fill="#1D6FD0" fill-opacity="1">蓝色加粗</tspan>为该行全场最优结果（含 30B 级 Dense 模型）；<tspan font-weight="700">黑色加粗</tspan>为 MoE 与 10B 级 Dense 模型中的最优结果。</text>
<text x="4.0" y="1496.0" xml:space="preserve" font-size="13" fill="currentColor" fill-opacity="0.75">2. 除带 * 者外均为内部评测结果（think 模式）。代码智能体：NL2Repo 基于 codex-0.142.1，SWE-Bench 系列、Terminal-Bench v2.1 基于 mswe-2.4.6；τ³-Bench 各</text>
<text x="19.3" y="1516.0" xml:space="preserve" font-size="13" fill="currentColor" fill-opacity="0.75">领域版基于 v1.0.1；IFBench 为 0830 版；AA-HLE-Diamond、AA-LCR v1.1、AA-Briefcase v1.1 为 Artificial Analysis 同口径基准；GDPval-AA v2.1 为内部同口</text>
<text x="19.3" y="1536.0" xml:space="preserve" font-size="13" fill="currentColor" fill-opacity="0.75">径自测（AA 未公布对应模型数值）。</text>
<text x="4.0" y="1556.0" xml:space="preserve" font-size="13" fill="currentColor" fill-opacity="0.75">3. 带 * 的分数取自 Artificial Analysis 官方公布值；AA-Briefcase v1.1 中「--」表示 AA 未收录该模型结果，Elo 未过 500 分线的记为 0.0。</text>
</svg>
</div>

复现 IMO 2026 评测所需的代码和运行说明见 [`eval/imo-harness`](https://github.com/OpenBMB/MiniCPM/blob/main/eval/imo-harness/README_cn.md)。

## 训练流程

MiniCPM5-15B-A2.5B 的训练过程是 **[UltraData 分级数据管理体系](https://arxiv.org/pdf/2602.09003)** 的一次实践，覆盖预训练、mid-training 与大规模后训练三个阶段。

**预训练**采用逐级推进的训练配方，包含 stable training 与 decay training，用于建立核心语言能力。随后进入 **mid-training**，进一步强化目标能力并适配目标数据分布。部分训练语料已随模型开源为 [Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)、[Ultra-FineWeb-L3](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3)、[UltraX](https://huggingface.co/datasets/openbmb/UltraX-Preview)、[UltraData-Code](https://huggingface.co/datasets/openbmb/UltraData-Code) 与 [UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math)。

我们进行了大规模后训练，以强化模型的智能体能力与通用能力。我们构造了数百万个包含复杂任务的可交互环境，并使用 JustRL-II 进行稳定的长程强化学习。随后，我们通过大规模多教师在线策略蒸馏（MOPD），把 22 个专家模型的能力整合进同一个发布模型。部分后训练数据已开源为 [UltraData-SFT-2605](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605) 与 [UltraData-SFT-Agent-2609](https://huggingface.co/datasets/openbmb/UltraData-SFT-Agent-2609)。

![MiniCPM5-15B-A2.5B 训练流程](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/assets/minicpm5/minicpm5-15b-a2.5b/training_recipe.jpg)

### RL + OPD 带来了什么？

**RL + OPD** 是 MiniCPM5-15B-A2.5B 后训练中的关键环节。

在 **RL** 阶段，我们使用大规模强化学习 [JustRL II](https://panhaoxuan.notion.site/justrl-ii-small-llms-to-128k-reasoning-with-a-critic-cn)，支持模型在多样化的环境与任务中进行持续探索与策略迭代。针对 Agent、数学、代码和写作等方向，我们训练专用 RL teacher，拓展模型的能力边界。

**OPD** 阶段，我们将 22 个 RL 训练所得到的专家模型合并为统一的通用模型，并结合离线数据生成策略，显著提升了多教师策略蒸馏（MOPD）的训练效率。训练方式上，我们在 response 序列的每个位置分别对学生模型和教师模型的全词表概率分布计算反向 KL 散度作为优势估计值，替代原有的 verification-based advantage；训练数据上，我们的 OPD 直接复用各 RL teacher 训练时 prompt 作为蒸馏数据，无需额外构造语料。

在下图所示的 Agent 基准测试中，RL + OPD 相较于 SFT 基线平均提升 **↑7.85** 分。

![MiniCPM5-15B-A2.5B RL + OPD 增益](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/assets/minicpm5/minicpm5-15b-a2.5b/rl_opd_gain.png)

## 快速上手

> [!Tip]
> 我们建议在生成时使用以下采样参数组合：
>
> - 通用任务：
>   - 思考模式：`temperature=1.0, top_p=0.95, min_p=0.0`。如果遇到重复输出，请尝试：`temperature=1.0, top_p=0.95, min_p=0.0, repetition_penalty=1.05`。
>   - 非思考模式：`temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`。
> - 创意写作任务：
>   - 思考模式：`temperature=0.7, top_p=0.95, min_p=0.0, repetition_penalty=1.05`。
>   - 非思考模式：`temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=0.5, repetition_penalty=1.0`。
>
> 请注意，不同推理框架对采样参数的支持程度有所差异。

### vLLM

**安装**：

MiniCPM5-15B-A2.5B 支持直接使用 [vLLM](https://github.com/vllm-project/vllm) 进行推理，请使用包含 [PR #69127](https://github.com/vllm-project/vllm/pull/69127) 和 [PR #69128](https://github.com/vllm-project/vllm/pull/69128) 的最新 main 分支：

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
pip install -e .
```

或使用最新的 nightly wheel：

```bash
uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
```

**标准模式**：以下命令启动一个 OpenAI 兼容的 API 服务，默认上下文长度为 524,288 tokens。若显存不足，可增大 `--tensor-parallel-size` 或减小 `--max-model-len`：

```bash
vllm serve openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000
```

也可以使用 4bit 量化版本 [MiniCPM5-15B-A2.5B-GPTQ](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GPTQ)，只需替换模型路径即可。

**投机采样（DSpark）**：我们同步开源了为 MiniCPM5-15B-A2.5B 训练的 DSpark 草稿模型 [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark)。在 vLLM 中启用后可加速解码，且不改变目标模型的输出。使用参数 `--speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'` 启用：

```bash
vllm serve openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
  --speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'
```

**工具调用模式：** 你可以使用参数 `--enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3` 启用工具调用。

```bash
vllm serve openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
  --enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3
```

**请求示例**：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniCPM5-15B-A2.5B",
    "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
    "max_tokens": 512, "temperature": 1.0, "top_p": 0.95
  }'
```

工具调用请求和 Agent 接入示例见下方[工具调用与 Agent 接入](#工具调用与-agent-接入)。

### SGLang

**安装**：

MiniCPM5-15B-A2.5B 支持直接使用 [SGLang](https://github.com/sgl-project/sglang) 进行推理，请使用包含 [PR #52071](https://github.com/sgl-project/sglang/pull/52071) 和 [PR #52072](https://github.com/sgl-project/sglang/pull/52072) 的最新 main 分支：

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
pip install -e "python[all]"
```

**标准模式**：以下命令启动一个 OpenAI 兼容的 API 服务，默认上下文长度为 524,288 tokens。若显存不足，可增大 `--tp-size` 或减小 `--context-length`：

```bash
python -m sglang.launch_server --model-path openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000
```

也可以使用 4bit 量化版本 [MiniCPM5-15B-A2.5B-GPTQ](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GPTQ)，只需替换模型路径即可。

**投机采样（DSpark）**：我们同步开源了为 MiniCPM5-15B-A2.5B 训练的 DSpark 草稿模型 [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark)。在 SGLang 中启用后可加速解码，且不改变目标模型的输出。使用参数 `--speculative-algorithm DSPARK --speculative-draft-model-path openbmb/MiniCPM5-15B-A2.5B-DSpark --speculative-dspark-block-size 7`启用：

```bash
python -m sglang.launch_server --model-path openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
  --speculative-algorithm DSPARK --speculative-draft-model-path openbmb/MiniCPM5-15B-A2.5B-DSpark --speculative-dspark-block-size 7
```

**工具调用模式：** 你可以使用参数 `--tool-call-parser minicpm5 --reasoning-parser qwen3` 启用工具调用。

```bash
python -m sglang.launch_server --model-path openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
  --tool-call-parser minicpm5 --reasoning-parser qwen3
```

**请求示例**：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniCPM5-15B-A2.5B",
    "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
    "max_tokens": 512, "temperature": 1.0, "top_p": 0.95
  }'
```

工具调用请求和 Agent 接入示例见下方[工具调用与 Agent 接入](#工具调用与-agent-接入)。

### Llama.cpp

**安装**：

使用官方 [llama.cpp b12847](https://github.com/ggml-org/llama.cpp/releases/tag/b12847) 或更新版本运行 GGUF 模型。以下命令从官方仓库编译 `llama-server`。

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --config Release --target llama-server -j
```

若仅使用 CPU，请去掉 `-DGGML_CUDA=ON`。编译产物位于 `./build/bin/` 下，进入该目录后执行以下命令：

**部署**：以下命令使用 Q4_K_M 量化权重启动一个 OpenAI 兼容的 API 服务：

```bash
./llama-server -m MiniCPM5-15B-A2.5B-Q4_K_M.gguf -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

其中 `-c 8192` 将上下文长度设为 8192，可根据需要修改。llama.cpp 默认设置 `min_p=0.05`，会丢弃概率低于最高概率 token 5% 的 token。使用 `--min-p 0` 关闭目标模型的 min-p 采样过滤，可一定程度上减少复读的概率。

<details>
<summary>其他权重部署方式</summary>

若显存充足，可将 `-m` 替换为未量化的 `MiniCPM5-15B-A2.5B-BF16.gguf`：

```bash
./llama-server -m MiniCPM5-15B-A2.5B-BF16.gguf -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

或使用更高精度的量化权重 [MiniCPM5-15B-A2.5B-Q8_0.gguf](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/blob/main/MiniCPM5-15B-A2.5B-Q8_0.gguf)：

```bash
./llama-server -m MiniCPM5-15B-A2.5B-Q8_0.gguf -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

</details>

**投机采样（DSpark）**：我们同步开源了 GGUF 版本的 DSpark 草稿模型 [MiniCPM5-15B-A2.5B-DSpark-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF)。使用以下命令启动：

```bash
./llama-server -m MiniCPM5-15B-A2.5B-Q4_K_M.gguf -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja \
 -md MiniCPM5-15B-A2.5B-DSpark.gguf --spec-type draft-dspark --spec-draft-n-max 7 --spec-draft-p-min 0 --n-gpu-layers-draft 99
```

其中 `--spec-draft-n-max` 控制每轮投机解码中草稿模型最多预测的 token 数，最大为 7。如果使用量化后的模型，接受率可能降低，此时可适当调低该值（例如 2）以获得更高吞吐。

**请求示例**：

```bash
curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
        "temperature": 1.0, "top_p": 0.95, "min_p": 0.0, "max_tokens": 512
    }'
```

Llama.cpp 的工具调用模式请参考 [Llama.cpp 指南的工具调用部分](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md#tool-calling)。

### Transformers

```bash
# MiniCPM5 支持已包含在 Transformers 5.25.0 及更新版本中
pip install -U "transformers>=5.25.0" accelerate torch
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model_id = "openbmb/MiniCPM5-15B-A2.5B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto")
messages = [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=True, # 使用 enable_thinking=False 关闭 think 模式
    return_dict=True,
    return_tensors="pt",
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

## 工具调用与 Agent 接入

MiniCPM5-15B-A2.5B 原生支持思考模式（Thinking Mode）、单轮并行多工具调用与多轮复杂 Agent 任务。

### 快速示例（默认开启思考 / 关闭思考）

> **注意**：
>
> - 本模型默认**开启思考模式**（生成 `<think>...</think>` 后输出工具调用或正文）。如需关闭思考以降低延迟，请显式传入 `enable_thinking: false`（Chat Completions 传 `chat_template_kwargs: {"enable_thinking": false}`，Responses 传 `reasoning: {"effort": "none"}`，Anthropic Messages 传 `thinking: {"type": "disabled"}`）。
> - 当前 `chat_template.jinja`**不会丢弃历史思考**。在多步工具调用与 Agent 轨迹中，**强烈建议将历史思考（`reasoning_content` / `reasoning` / `thinking`）随历史消息一并回传**，以保持推理连贯性并最大化 Prefix KV Cache 命中率。

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}]

resp = client.chat.completions.create(
    model="MiniCPM5-15B-A2.5B",
    messages=[{"role": "user", "content": "请同时帮我查询北京和上海今天的天气（摄氏度）。"}],
    tools=tools,
    temperature=1.0, top_p=0.95,
    max_tokens=2048,
    # 如需关闭思考模式，取消下一行注释：
    # extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.tool_calls)
```

### Agent Harness 接入

已验证可通过开源管理工具 [**CC Switch**](https://github.com/farion1231/cc-switch) 便捷接入以下主流 Agent Harness：

- **Claude Code**（Anthropic Messages 协议）

- **Codex CLI / Desktop**（OpenAI Responses 协议，支持 `namespace` 多 Agent 工具透传）

- **DeepSeek Harness**（支持 OpenAI Chat Completions / Responses / Anthropic Messages 三协议）

- **腾讯 WorkBuddy**（OpenAI Chat Completions 协议）

👉 完整的请求/参数/返回/错误格式规范、多轮并行调用与历史思考保留机制、`transformers` 本地适配、各 Harness 详细接入步骤与常见问题，请参阅 [工具调用完整指南](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/tool_usage.md)。

## API 平台

MiniCPM5-15B-A2.5B 也已上线 [MiniCPM 端侧开源模型开放平台](https://platform.modelbest.cn/)。该平台提供 MiniCPM 系列端侧开源模型的在线体验与云端 API 服务，覆盖文本、多模态、语音合成、实时通话与文档解析等模型，并兼容 OpenAI 接口规范。

在控制台创建 API Key 后，将 Base URL 设为 `https://api.modelbest.cn/v1`、模型名填 `MiniCPM5-15B-A2.5B`，并填写你的 API Key，就可以直接调用。API Key 申请与完整调用说明见 [API 文档](https://platform.modelbest.cn/console/docs)。

遇到问题或有建议，欢迎到 [Discord](https://discord.gg/3cGQn9b3YM) 或 [飞书群](https://applink.feishu.cn/client/chat/chatter/add_by_link?link_token=559o65ab-9086-442a-96c9-cf382e80b22d) 反馈。

## iOS 平台部署

MiniCPM5-15B-A2.5B 可以通过 MiniCPM-V-Apps 在 iOS 平台运行：

1. 通过 TestFlight 安装 [MiniCPM-V-Apps](https://testflight.apple.com/join/yNKyFZwW)。

2. 在模型列表中选择 MiniCPM5-15B-A2.5B 并下载。

为了在iOS设备上以较快的速度运行，我们推荐使用量化版本：[`MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF)。
App 与源码见 [MiniCPM-V-Apps 仓库](https://github.com/OpenBMB/MiniCPM-V-Apps)。具体的安装步骤与常见问题见 [在 iOS 平台使用 MiniCPM5-15B-A2.5B](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/minicpm5_on_ios.md)。

## GitHub Cookbooks 与 Agent Skills

MiniCPM5-15B-A2.5B 采用 MiniCPM5 MoE 架构（`MiniCPM5MoEForCausalLM`），已原生支持 Hugging Face Transformers（`minicpm5_moe`），无需 `trust_remote_code`；逐步部署与微调说明见下方 GitHub cookbooks；Agent Skills 以 GitHub 资源形式提供，供 Cursor、Claude Code 等 coding agent 按流程完成部署与验证。

### 部署

| 后端            | 模型格式 / 适用场景                                           | Cookbook                                                                                                           | Agent Skill                                                                                                     |
| --------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| HF Transformers | BF16 / FP16，本地 Python 推理，GPU + CPU                      | [transformers.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/transformers.md) | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-transformers/SKILL.md) |
| vLLM            | BF16 / FP16 OpenAI server                                     | [vllm.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/vllm.md)                 | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-vllm/SKILL.md)         |
| SGLang          | BF16 / FP16 OpenAI server，推荐用于 tool calling              | [sglang.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/sglang.md)             | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-sglang/SKILL.md)       |
| llama.cpp       | GGUF，CPU/GPU 本地推理                                        | [llama_cpp.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md)       | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-llama-cpp/SKILL.md)    |
| Ollama          | GGUF，本地端侧运行                                            | [ollama.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/ollama.md)             | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-ollama/SKILL.md)       |
| LM Studio       | GGUF，桌面应用与 OpenAI server                            | [lmstudio.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/lmstudio.md)         | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-lmstudio/SKILL.md)     |
| MLX-VLM             | MLX affine 4-bit 权重，Apple Silicon 本地推理                             | [mlx.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/mlx.md)                   | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-mlx/SKILL.md)          |
| vLLM Ascend     | BF16 / FP16 OpenAI server                                     | [vllm_ascend.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/vllm_ascend.md)   | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-vllm-ascend/SKILL.md)  |
| LiteRT-LM       | `.litertlm` 端侧运行时：桌面 / server，CPU + GPU | [litert.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/litert.md)             | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-litert/SKILL.md)       |

### 微调

| 框架          | 适用场景        | Cookbook                                                                                                         | Agent Skill                                                                                                       |
| ------------- | --------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| TRL + PEFT    | LoRA / SFT 微调 | [trl.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/minicpm5-15b-a2.5b/trl.md)                   | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-finetune-trl/SKILL.md)          |
| LLaMA-Factory | 微调            | [llamafactory.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/minicpm5-15b-a2.5b/llamafactory.md) | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-finetune-llamafactory/SKILL.md) |
| ms-swift      | 微调            | [ms_swift.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/minicpm5-15b-a2.5b/ms_swift.md)         | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-finetune-ms-swift/SKILL.md)     |
| unsloth       | 微调            | [unsloth.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/minicpm5-15b-a2.5b/unsloth.md)           | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-finetune-unsloth/SKILL.md)      |

### 其他支持的框架

除上文列出的部署与微调框架外，MiniCPM5-15B-A2.5B 也支持通过 FlagOS 进行多芯片部署，包括面向**平头哥（T-Head）、NVIDIA、华为昇腾、海光、昆仑芯、沐曦、摩尔线程和天数智芯的 BF16 版本**，以及面向 **ARM CPU 的 W4A8 版本**。

#### FlagOS 介绍

FlagOS 是一套完全开源的系统软件栈，旨在打通「模型-系统-芯片」三层，构建开放协作的技术生态。它支持在多种 AI 加速芯片上实现「一次开发，跨芯运行」，释放硬件计算潜力，消除不同厂商软件栈之间的生态割裂，大幅降低 AI 应用的迁移与维护成本。FlagOS 的使命是推动 AI 计算的开放，降低全球范围内 AI 使用与创新的门槛。

官网：[flagos.io](https://flagos.io/) · 开发者文档：[docs.flagos.io](https://docs.flagos.io/zh-cn/latest/)

<details>
<summary>FlagOS 多芯片支持与使用方式</summary>

#### FlagOS 多芯片支持与下载

FlagRelease 提供跨 AI 芯片架构的模型迁移、适配、评测与发布工具。请根据目标硬件，在下表中选择对应版本。

| 芯片 / 平台      | 精度 | MiniCPM5-15B-A2.5B                                                                                                                                                                            |
| ---------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 平头哥（T-Head） | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS)       |
| NVIDIA           | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-nvidia-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-nvidia-FlagOS)       |
| 华为昇腾         | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-ascend-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-ascend-FlagOS)       |
| 海光             | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-hygon-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-hygon-FlagOS)         |
| 昆仑芯           | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-kunlunxin-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-kunlunxin-FlagOS) |
| 沐曦             | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-metax-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-metax-FlagOS)         |
| 摩尔线程         | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-mthreads-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-mthreads-FlagOS)   |
| 天数智芯         | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-iluvatar-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-iluvatar-FlagOS)   |
| ARM CPU          | W4A8 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-W4A8-arm-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-W4A8-arm-FlagOS)             |

ARM W4A8 版本有独立的部署流程，支持的设备、操作系统与推理命令请参考其 model card。

#### FlagOS 安装与使用

请先按所选平台 model card 的要求准备驱动与运行环境，并下载对应的模型文件。以下示例下载 **T-Head BF16 版本**：

```bash
python -m pip install --upgrade huggingface_hub
hf download FlagRelease/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS \
  --local-dir ./models/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS
```

其他平台请使用上表中对应的仓库。模型文件也可通过 ModelScope 获取。

##### 方式一：使用 FlagRelease 镜像

如果所选 model card 提供了容器镜像：

1. 拉取对应平台指定的镜像。
2. 按要求配置设备映射和模型目录挂载，启动容器。
3. 按 model card 中的命令与硬件配置运行推理示例或启动服务。

##### 方式二：从源码安装

源码部署时，请使用所选 model card 指定的推理框架及各组件版本。FlagOS 提供了推理插件的安装指南：

- **vLLM-plugin-FL**：[GitHub](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/README.md)
- **SGLang-plugin-FL**：[GitHub](https://github.com/flagos-ai/sglang-plugin-FL/blob/main/README.md)

以下为 **T-Head + vLLM-plugin-FL** 的安装步骤。请先准备兼容的 PyTorch 版本与所需构建工具，再将 `MINICPM5_VLLM_REF`、`MINICPM5_PLUGIN_REF` 和 `MINICPM5_GEMS_REF` 设置为 T-Head model card 中指定的 tag 或 commit ID。

```bash
: "${MINICPM5_VLLM_REF:?Set the vLLM revision required by the model card}"
: "${MINICPM5_PLUGIN_REF:?Set the vLLM-plugin-FL revision required by the model card}"
: "${MINICPM5_GEMS_REF:?Set the FlagGems revision required by the model card}"

# 1. 安装 T-Head 后端的 vLLM。
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout "$MINICPM5_VLLM_REF"
VLLM_TARGET_DEVICE=empty python -m pip install -v --no-build-isolation --no-deps .
cd ..

# 2. 安装 vLLM-plugin-FL。
git clone https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL
git checkout "$MINICPM5_PLUGIN_REF"
python -m pip install --no-build-isolation -e .
cd ..

# 3. 安装 FlagGems。
git clone https://github.com/flagos-ai/FlagGems.git
cd FlagGems
git checkout "$MINICPM5_GEMS_REF"
python -m pip install --no-build-isolation -e .
cd ..
```

请根据平台需要安装 [FlagTree 编译器](https://github.com/flagos-ai/FlagTree) 和 [FlagCX 通信库](https://github.com/flagos-ai/FlagCX)。运行推理前，请先应用模型所需的补丁与环境配置。

##### 运行推理

以下文本生成示例使用已下载的 BF16 模型文件，运行在已配置好、支持 MiniCPM5-15B-A2.5B 的 **T-Head vLLM-plugin-FL 环境**中。将其保存为 `inference.py`，并根据硬件与 model card 的要求，在 `LLM` 调用中设置 `tensor_parallel_size` 等运行参数。

```python
from vllm import LLM, SamplingParams


if __name__ == "__main__":
    prompts = ["Explain why the sky appears blue."]
    sampling_params = SamplingParams(max_tokens=512, temperature=0.0)

    llm = LLM(
        model="./models/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS",
        trust_remote_code=True,
    )
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        print(f"Prompt: {output.prompt!r}")
        print(f"Generated: {output.outputs[0].text!r}")
```

```bash
VLLM_PLUGINS=fl python inference.py
```

</details>

## 局限性与免责声明

本模型不具备自主意识或法律主体资格，其输出仅为基于统计模式的文本生成结果，可能不准确、有偏见或具冒犯性，也可能被精心设计的提示词（“越狱”）操纵而产生不符合预期的内容。对政治、健康、金融、法律等敏感话题的回答未经专家审核，不应视为专业建议。

本模型按“**现状**”提供，不附带任何明示或默示担保，开发者不对使用本模型产生的任何损害承担责任。使用者应仅将模型用于合法、合规且符合伦理的目的，自行配置必要的安全措施，并按当地要求标识 AI 生成内容；不得故意越狱、注入攻击或诱导模型产生有害内容，若进行此类测试，风险自担。

## 开源协议

MiniCPM 模型权重与相关代码依照 [Apache-2.0](https://github.com/OpenBMB/MiniCPM/blob/main/LICENSE) 协议发布。

## 引用

如果觉得我们的工作有帮助，请引用：

```bibtex
@article{minicpm4,
  title={Minicpm4: Ultra-efficient llms on end devices},
  author={MiniCPM, Team},
  journal={arXiv preprint arXiv:2506.07900},
  year={2025}
}
```
