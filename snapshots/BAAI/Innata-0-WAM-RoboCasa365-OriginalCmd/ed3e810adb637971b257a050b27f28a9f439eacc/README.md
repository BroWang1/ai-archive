---
tags:
- robotics
- robocasa
---

# Innata-0-WAM-RoboCasa365-OriginalCmd

**63.04% overall success on RoboCasa365 v1.0.1 (1,576 of 2,500 episodes).** This is BAAI's standalone Innata-0 world action model evaluated with each episode's original task instruction. The policy acts directly from the instruction and observations; it does not use a planner or recovery agent.

[Inference code: baai-eai/innata-framework-inference](https://github.com/baai-eai/innata-framework-inference) · [Project](https://baai-eai.github.io/innata-0/) · [Paper](https://arxiv.org/abs/2611.30254) · [Related RoboCasa365 checkpoint](https://huggingface.co/BAAI/Innata-0-WAM-RoboCasa365)

## Training configuration

| Setting | Value |
|---|---|
| RoboCasa fine-tuning data | Human300 demonstrations only, with task-weighted sampling |
| Language conditioning | Original task command only; no rewritten commands, task plans or subtask annotations |
| Checkpoint iteration | 33,000 (`iter_000033000`) |
| Weight averaging | Exponential moving average (EMA) enabled, with fixed decay β = 0.995 |
| Weights evaluated and released | EMA weights at iteration 33,000, not the online weights |

The data and instruction settings above apply to RoboCasa fine-tuning, not to foundation-model pretraining.

## Evaluation protocol

During evaluation, the instruction stays the same throughout the episode. At each decision the policy receives the latest three camera views (left external, wrist and right external; JPEG quality 95) and the current 16-dimensional robot state. The request omits the `task_plan`, `current_task` and `history_task` keys. The policy predicts and executes 16 native 12-dimensional control actions at 20 Hz before observing again.

## Results

We evaluated the step-33,000 exponential moving average (EMA) weights on 50 tasks with 50 episodes per task. All three splits used CFG 2, shift 5 and 30 denoising steps. The results below are from our own closed-loop simulation evaluation.

| Split | Successes | Episodes | Success rate |
|---|---:|---:|---:|
| Atomic-Seen | 810 | 900 | 90.000% |
| Composite-Seen | 513 | 800 | 64.125% |
| Composite-Unseen | 253 | 800 | 31.625% |
| Overall | 1,576 | 2,500 | 63.040% |

## Using the weights

```bash
hf download BAAI/Innata-0-WAM-RoboCasa365-OriginalCmd --local-dir ./innata-robocasa-originalcmd
```

Point the [Innata RoboCasa release server](https://github.com/baai-eai/innata-framework-inference/blob/d49cc178d4b2067aed3a954d646c89601f10c998/cosmos_framework/scripts/serve_release_wam.py) at the downloaded directory using `--checkpoint-path`. The seven safetensors shards contain only the EMA network, stored under the loader's `model.net` namespace. There is no online-weight variant to select. The tokenizer and configuration are included; the compatible Wan VAE, RoboCasa simulator and scene assets are separate dependencies.

When using the framework's evaluation client, supply the **original** instructions and select `--protocol uniform-shift5`. The mixed-shift example in the framework documentation is a different protocol. These scores measure simulated task completion, not real-robot performance.
