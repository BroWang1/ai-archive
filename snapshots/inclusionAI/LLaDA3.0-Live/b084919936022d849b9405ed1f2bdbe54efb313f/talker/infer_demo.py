#!/usr/bin/env python3
"""Standalone CLI & Feature Showcase Demo for LLaDA3LiveTalkerForConditionalGeneration.

Examples:
    # 1) Single utterance (auto language detection)
    python3 infer_demo.py --model_dir . --text "你好，我是 Live Talker，很高兴为你服务。" --out out_zh.wav

    # 2) English synthesis
    python3 infer_demo.py --model_dir . --text "Hello, welcome to Live Talker streaming speech synthesis." --language en --out out_en.wav

    # 3) Style / prosody instruct + inline paralinguistic tag
    python3 infer_demo.py --model_dir . --instruct "用温柔、安慰的语气说话。" \
        --text "没关系，我们可以慢慢来，[laugh]，一起把问题解决好。" --out out_ins.wav

    # 4) 80ms real-time frame-by-frame streaming mode
    python3 infer_demo.py --model_dir . --text "这是一段流式合成测试，每帧输出1920个采样点，对应80毫秒音频。" --stream --out out_stream.wav

    # 5) Run full 5-clip feature showcase (ZH / EN / Instruct / Paralinguistic / Long-form Streaming)
    python3 infer_demo.py --model_dir . --run_showcase --out_dir ./demo_outputs

    # 6) Batch JSONL manifest (each line: {"id": "...", "text": "...", "language": "zh", "instruct": ""})
    python3 infer_demo.py --model_dir . --manifest tasks.jsonl --out_dir ./wavs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel


SHOWCASE_ITEMS = [
    {
        "id": "01_zh_basic",
        "language": "zh",
        "instruct": "",
        "text": "你好，我是 Live Talker，很高兴为你提供低延迟、自然流畅的实时语音交互服务。",
        "stream": False,
    },
    {
        "id": "02_en_basic",
        "language": "en",
        "instruct": "",
        "text": "Hello, welcome to Live Talker. This model generates 24 kilohertz audio frame by frame with low latency.",
        "stream": False,
    },
    {
        "id": "03_instruct_emotion_laugh",
        "language": "zh",
        "instruct": "用温柔、安慰的语气说话。",
        "text": "没关系，我们可以慢慢来，[laugh]，一起把问题解决好。",
        "stream": False,
    },
    {
        "id": "04_instruct_pitch_speed",
        "language": "zh",
        "instruct": "语调高，语速非常快",
        "text": "太棒了，今天所有的实验指标都一次性达标，效率直接拉满！",
        "stream": False,
    },
    {
        "id": "05_long_zh_stream_reindex",
        "language": "zh",
        "instruct": "",
        "text": (
            "人工智能正在深刻改变我们工作与生活的方式，从日常对话助手到复杂的科研分析，语音交互已经成为最自然的人机沟通桥梁之一。"
            "在实际的实时对话场景中，系统不仅需要保持极低的首包延迟，还必须在中英文混读、长段落叙述、数字日期表达以及情绪韵律控制上做到稳定可靠。"
            "经过多轮数据优化与强化学习对齐后，这套流式语音合成模型已经能够在80毫秒一帧的节奏下稳定输出24千赫兹的高清音频，"
            "并且在长文本分段续写时自然衔接上下文语调，避免重复吞字和异常失真。"
        ),
        "stream": True,
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLaDA3LiveTalkerForConditionalGeneration standalone HF demo")
    p.add_argument("--model_dir", type=str, default=str(Path(__file__).resolve().parent), help="HF checkpoint directory")
    p.add_argument("--text", type=str, default="", help="Single input text to synthesize")
    p.add_argument("--manifest", type=str, default="", help="Batch JSONL file with {id, text, [language], [instruct], [speaker]}")
    p.add_argument("--run_showcase", action="store_true", help="Run built-in 5-clip feature showcase")
    p.add_argument("--out", type=str, default="out.wav", help="Output WAV path for single-text mode")
    p.add_argument("--out_dir", type=str, default="./demo_outputs", help="Output directory for --manifest / --run_showcase")
    p.add_argument("--language", type=str, default="auto", help="zh | en | auto | 0 (zh) | 1 (en)")
    p.add_argument("--speaker", type=str, default="llada_female", help="Speaker name ('llada_female' / 'default') or numeric ID")
    p.add_argument("--instruct", type=str, default="", help="Optional style/prosody instruction")
    p.add_argument("--seed", type=int, default=43, help="Random seed (default: 43)")
    p.add_argument("--temperature", type=float, default=0.70, help="Sampling temperature (0 for greedy)")
    p.add_argument("--top_k", type=int, default=30, help="Top-k for codec0")
    p.add_argument("--top_p", type=float, default=0.90, help="Top-p for codec0")
    p.add_argument("--repetition_penalty", type=float, default=1.05, help="Sliding repetition penalty")
    p.add_argument("--enable_tn", action="store_true", help="Enable optional Chinese TN (requires wetext/tn)")
    p.add_argument("--stream", action="store_true", help="Use 80ms frame-by-frame stream_audio() API")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _run_one(model, text: str, out_path: Path, *, stream: bool, kwargs: dict) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if stream:
        stats = {}
        chunks = []
        for i, frame in enumerate(model.stream_audio(text, stats_out=stats, **kwargs)):
            chunks.append(frame)
            if i == 0:
                print(f"  [stream] first 80ms frame received (shape={frame.shape}, dtype={frame.dtype})")
        audio = np.concatenate(chunks) if chunks else np.zeros(int(model.config.samples_per_frame), dtype=np.float32)
        sf.write(str(out_path), audio, int(model.config.sample_rate), subtype="PCM_16")
        return stats
    res = model.synthesize_to_file(text, out_path, **kwargs)
    return res.stats


def main() -> None:
    args = parse_args()
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    model = AutoModel.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        dtype=dtype,
    ).to(args.device).eval()

    print(f"Loaded {type(model).__name__} (config={type(model.config).__name__})")
    print(f"Speakers: {model.list_speakers()} | Paralinguistic tags: {model.list_paralinguistic_tags()}")

    common_kwargs = dict(
        language=args.language,
        speaker=args.speaker,
        instruct=args.instruct,
        seed=args.seed,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        enable_tn=args.enable_tn,
    )

    if args.run_showcase:
        out_dir = Path(args.out_dir)
        for item in SHOWCASE_ITEMS:
            kw = dict(common_kwargs)
            kw["language"] = item["language"]
            kw["instruct"] = item["instruct"]
            out_path = out_dir / f"{item['id']}.wav"
            stats = _run_one(model, item["text"], out_path, stream=item["stream"], kwargs=kw)
            print(f"[showcase] {item['id']} -> {out_path} | {json.dumps(stats, ensure_ascii=False)}")
        return

    if args.manifest:
        out_dir = Path(args.out_dir)
        with open(args.manifest, "r", encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
        for idx, item in enumerate(items):
            uid = str(item.get("id", f"utt_{idx:05d}"))
            kw = dict(common_kwargs)
            for k in ("language", "instruct", "speaker"):
                if item.get(k) is not None:
                    kw[k] = item[k]
            out_path = out_dir / f"{uid}.wav"
            stats = _run_one(model, item["text"], out_path, stream=args.stream, kwargs=kw)
            print(f"[{idx + 1}/{len(items)}] {uid} -> {out_path} | {json.dumps(stats, ensure_ascii=False)}")
        return

    if not args.text:
        raise SystemExit("Provide --text '...', --manifest tasks.jsonl, or --run_showcase")

    stats = _run_one(model, args.text, Path(args.out), stream=args.stream, kwargs=common_kwargs)
    print(f"Saved {args.out} | {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
