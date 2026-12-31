#!/usr/bin/env python3
"""Standalone OmniLiveAct example: load case data, stream 1 s units, call tools.

This file is intentionally self-contained: it has no dependency on an OmniLiveAct
checkout or Python package.  Only the standard library, NumPy, and Pillow are
required.  Copy the whole ``example_case/`` directory anywhere and run::

    python3 example_usage.py
    python3 example_usage.py --profile slot_protocol_v1
    python3 example_usage.py --out /tmp/example_result.json

The default policy below is an oracle demo: it fires the case's annotated
actions at their ground-truth units so the data/prompt/tool loop can be tested
without model weights or an API key.  For real inference, replace the block
marked "Replace this demo block with your model call" with your model's
``(spoken_text, tool_calls)`` output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Prompt building (mirrors the two official OmniLiveAct prompt profiles)
# ---------------------------------------------------------------------------

NATIVE_INTRO = (
    "You are operating in streaming real-time omni-duplex mode. You continuously receive "
    "1 fps JPEG video frames and 16 kHz audio from the user's media stream. User instructions "
    "are delivered in the audio stream and/or as text at their scheduled time. Call the proper "
    "tools via native function calling only when the instruction's trigger condition is satisfied "
    "in the observed audio-video stream. Do not call while the instruction is still being spoken. "
    "Stay silent when no action is needed; do not narrate or describe the video, and do not respond "
    "to background commentary, music, or dialogue unless the instruction requires it. Use the same "
    "language as the user's instruction for any spoken reply. After a tool result arrives, handle it "
    "according to response_mode (tool_only: stay silent; tool_and_speech: briefly summarize the actual "
    "result). When no action is needed, output nothing or exactly <silent>."
)

NATIVE_RULES = """# Real-time tool-use rules
1. Each unit is about one second and carries one video frame and one second of audio. The user instruction is delivered ahead of time in the stream; after receiving it, continuously observe audio-video events.
2. Call a tool only when the instruction trigger condition is satisfied in the audio-video stream. Do not guess-call before the trigger and do not call irrelevant tools because they might be useful. Do not call while the user instruction is still being spoken.
3. Use native function calling. Arguments must be a JSON object that strictly matches the tool parameter schema; never invent tool names or undefined parameters. Never write tool-call tags or JSON tool-call envelopes in assistant text.
4. Tool results arrive as function_call_output / tool response messages. Read the returned text and check status/id/entity fields to confirm success or failure: on success reply briefly according to response_mode or continue the next step (tool_and_speech must speak a natural summary of the actual result, not just "called successfully"); on failure/exception/timeout clearly tell the user the action failed and try retry or give a fallback; never ignore the returned text or assume success.
5. When speech is not needed, produce no text and make no tool call. When response_mode is tool_only, call the tool and produce no spoken text. When response_mode is tool_and_speech, after the tool result give a brief natural spoken summary of the actual returned result.
"""

NATIVE_TOOL_PLACEHOLDER = (
    "# Tools\n"
    "Use the function tools provided by the API; only listed tools may be called.\n\n"
)


def _strip_textual_tool_block(tail: str) -> str:
    tmark = "# Tools (OpenAI function schemas"
    umark = "# One-time usage guide"
    ti = tail.find(tmark)
    ui = tail.find(umark)
    if ti >= 0 and ui > ti:
        return tail[:ti] + NATIVE_TOOL_PLACEHOLDER + tail[ui:]
    return tail


def build_prompt(case: "ExampleCase", profile: str = "native_fc_v1") -> str:
    """Build a prompt for the official slot-protocol or native-FC profile."""
    profile = str(profile or "native_fc_v1").strip().lower()
    original = str(case.system_prompt or "")
    if profile in ("slot_protocol_v1", "slot_protocol", "slot"):
        return original
    if profile not in ("native_fc_v1", "native_fc", "native"):
        raise ValueError(f"unknown prompt profile: {profile}")

    marker = "# Duplex unit protocol and tool-call rules"
    idx = original.find(marker)
    if idx < 0:
        body = original
    else:
        rest = original[idx:]
        rule6 = rest.find("6. In multi-turn scenarios")
        tail = rest[rule6:] if rule6 >= 0 else rest
        body = _strip_textual_tool_block(tail)
    return NATIVE_INTRO + "\n\n" + NATIVE_RULES + body


# ---------------------------------------------------------------------------
# Minimal case loader / media readers (no OmniLiveAct package required)
# ---------------------------------------------------------------------------


@dataclass
class ExampleCase:
    case_id: str
    slug: str
    case_dir: Path
    question_text: str
    video_duration: float
    audio_duration: float
    system_prompt: str
    tools: List[Dict[str, Any]]
    question_type: str = ""
    trigger_type: str = ""
    benchmark: str = ""
    task: str = ""
    instruction: Dict[str, Any] = field(default_factory=dict)
    question_turns: List[Dict[str, Any]] = field(default_factory=list)
    expected_actions: List[Dict[str, Any]] = field(default_factory=list)
    forbidden_actions: List[Dict[str, Any]] = field(default_factory=list)
    reference_answers: List[Dict[str, Any]] = field(default_factory=list)
    annotations: Dict[str, Any] = field(default_factory=dict)
    evaluation: Dict[str, Any] = field(default_factory=dict)
    multi_turn: Dict[str, Any] = field(default_factory=dict)
    media_sha256: Dict[str, Any] = field(default_factory=dict)

    @property
    def audio_path(self) -> Path:
        return self.case_dir / "audio_16k.wav"

    @property
    def frames_dir(self) -> Path:
        return self.case_dir / "frames"

    def validate(self) -> None:
        if not self.audio_path.is_file():
            raise FileNotFoundError(f"{self.case_id}: missing {self.audio_path}")
        if not self.frames_dir.is_dir():
            raise FileNotFoundError(f"{self.case_id}: missing {self.frames_dir}")
        if not sorted(self.frames_dir.glob("*.jpg")):
            raise FileNotFoundError(f"{self.case_id}: no .jpg frames in {self.frames_dir}")
        if not self.expected_actions:
            raise ValueError(f"{self.case_id}: expected_actions is empty")
        if not self.tools:
            raise ValueError(f"{self.case_id}: tools is empty")


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_case(root: Path, bench_cfg: Dict[str, Any]) -> ExampleCase:
    """Load the single case stored in ``data/``."""
    case_dir = root / "data"
    meta = load_json(case_dir / "case.json")
    turns: List[Dict[str, Any]] = []
    for idx, raw in enumerate(meta.get("question_turns") or meta.get("question_audio") or []):
        if not isinstance(raw, dict):
            continue
        turns.append({
            **raw,
            "turn": int(raw.get("turn", idx + 1)),
            "t_sec": float(raw.get("t_sec", 0.0)),
            "text": str(raw.get("text", "")),
            "delivery": str(raw.get("delivery", "text_event")),
            "audio_file": raw.get("file") or raw.get("audio_file"),
        })
    actions = [a for a in (meta.get("expected_actions") or (meta.get("annotations") or {}).get("actions") or [])
               if isinstance(a, dict)]
    actions.sort(key=lambda a: (float(a.get("trigger_time_sec", 0.0)), str(a.get("id", ""))))
    instruction = dict(meta.get("instruction") or {})
    instruction_text = str(
        instruction.get("text")
        or meta.get("question_text")
        or (turns[0].get("text") if turns else "")
    )
    video_meta = meta.get("video") or {}
    video_duration = float(video_meta.get("duration_sec") or meta.get("video_duration") or 0.0)
    audio_duration = float(meta.get("audio_duration", video_duration))
    source = meta.get("source") if isinstance(meta.get("source"), dict) else {}
    case = ExampleCase(
        case_id=str(meta["case_id"]),
        slug=str(meta.get("slug") or meta["case_id"]),
        case_dir=case_dir,
        question_text=instruction_text,
        video_duration=video_duration,
        audio_duration=audio_duration,
        system_prompt=str(meta.get("system_prompt", bench_cfg.get("system_prompt", ""))),
        tools=list(meta.get("tools", bench_cfg.get("tools", []))),
        question_type=str(meta.get("question_type") or "single_trigger_single_call"),
        trigger_type=str(meta.get("trigger_type") or (meta.get("annotations") or {}).get("trigger_type") or ""),
        benchmark=str(source.get("benchmark") or meta.get("benchmark") or ""),
        task=str(source.get("task") or meta.get("task") or ""),
        instruction=instruction,
        question_turns=turns,
        expected_actions=actions,
        forbidden_actions=[
            a for a in (meta.get("forbidden_actions") or (meta.get("annotations") or {}).get("forbidden_actions") or [])
            if isinstance(a, dict)
        ],
        reference_answers=[
            a for a in (meta.get("reference_answers") or (meta.get("annotations") or {}).get("reference_answers") or [])
            if isinstance(a, dict)
        ],
        annotations=dict(meta.get("annotations") or {}),
        evaluation=dict(meta.get("evaluation") or {}),
        multi_turn=dict(meta.get("multi_turn") or (meta.get("annotations") or {}).get("question_type_contract") or {}),
        media_sha256=dict(meta.get("media_sha256") or {}),
    )
    case.validate()
    return case


def load_audio_16k(path: Path) -> np.ndarray:
    """Read canonical mono 16 kHz 16-bit PCM WAV into float32 [-1, 1]."""
    with wave.open(str(path), "rb") as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, 16000):
            raise ValueError(
                f"{path}: expected mono 16 kHz 16-bit PCM, got "
                f"channels={handle.getnchannels()} width={handle.getsampwidth()} sr={handle.getframerate()}"
            )
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    return (pcm.astype(np.float32) / np.float32(32768.0)).reshape(-1)


def load_frames(frames_dir: Path) -> List[Image.Image]:
    paths = sorted(frames_dir.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no .jpg frames in {frames_dir}")
    return [Image.open(path).convert("RGB") for path in paths]


def audio_unit_count(duration_sec: float, unit_sec: float) -> int:
    return max(1, int(math.ceil(duration_sec / unit_sec)))


def iter_audio_units(audio: np.ndarray, unit_samples: int, total_units: int) -> List[np.ndarray]:
    chunks: List[np.ndarray] = []
    for index in range(total_units):
        start = index * unit_samples
        chunk = audio[start:start + unit_samples]
        if chunk.size < unit_samples:
            chunk = np.pad(chunk, (0, unit_samples - chunk.size))
        chunks.append(np.ascontiguousarray(chunk, dtype=np.float32))
    return chunks


def frame_for_unit(frames: List[Image.Image], unit_index: int) -> Image.Image:
    return frames[min(unit_index, len(frames) - 1)]


# ---------------------------------------------------------------------------
# Deterministic local tool sandbox (mirrors OmniLiveActToolWorld)
# ---------------------------------------------------------------------------

_STOP = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are",
    "be", "with", "at", "by", "from", "that", "this", "it", "as", "into", "my",
    "me", "i", "you", "your", "please", "number", "total", "exact", "currently",
    "current", "frame", "screen", "one", "some", "any",
}
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _norm(value: Any) -> str:
    text = str(value if value is not None else "").lower().replace("_", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _content_tokens(value: Any) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", str(value if value is not None else "").lower().replace("_", " "))
    content = [t for t in toks if t not in _STOP and len(t) > 1]
    return content or [t for t in toks if len(t) > 1]


def args_values_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(expected) == bool(actual)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            if isinstance(actual, str):
                nums = _NUMBER_RE.findall(actual)
                if not nums:
                    return False
                actual_num = float(nums[0])
            else:
                actual_num = float(actual)
            return math.isclose(float(expected), actual_num, rel_tol=0.02, abs_tol=0.02)
        except Exception:
            return False
    if isinstance(expected, str) and isinstance(actual, str):
        ne, na = _norm(expected), _norm(actual)
        if ne == na:
            return True
        if not ne or not na:
            return False
        if ne in na or na in ne:
            return True
        exp_t = _content_tokens(expected)
        act_t = set(_content_tokens(actual))
        if exp_t and act_t:
            return sum(1 for t in exp_t if t in act_t) / len(exp_t) >= 0.5
        return False
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(args_values_equal(a, b) for a, b in zip(expected, actual))
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected) == set(actual) and all(args_values_equal(expected[k], actual[k]) for k in expected)
    return _norm(expected) == _norm(actual)


class LocalToolWorld:
    """Deterministic execution sandbox for the example case."""

    def __init__(self) -> None:
        self._schemas: Dict[str, Dict[str, Any]] = {}
        self._entries: List[Dict[str, Any]] = []

    def set_case(self, case: ExampleCase) -> None:
        self._schemas = {}
        for tool in case.tools or []:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                self._schemas[str(fn["name"])] = fn.get("parameters") or {}
        self._entries = []
        for act in case.expected_actions or []:
            tool = str(act.get("tool") or "").strip()
            text = str(act.get("expected_tool_result") or act.get("initial_tool_result") or "").strip()
            if not text:
                text = (
                    f"Status: success. {tool} returned result ID {tool}-RESULT-001 "
                    f"for input {json.dumps(act.get('args') or {}, ensure_ascii=False, sort_keys=True)}."
                )
            self._entries.append({
                "action_id": act.get("id"),
                "tool": tool,
                "args": act.get("args") or {},
                "expected_tool_result": text,
                "trigger_time_sec": float(act.get("trigger_time_sec") or 0.0),
            })

    def _validate_args(self, name: str, arguments: Any) -> List[str]:
        schema = self._schemas.get(name)
        if schema is None:
            return [f"tool not exposed in session schema: {name}"]
        if not isinstance(arguments, dict):
            return ["arguments must be a JSON object"]
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        errs: List[str] = []
        extra = [k for k in arguments if k not in props]
        missing = [k for k in required if k not in arguments]
        if extra:
            errs.append(f"unexpected argument(s): {extra}")
        if missing:
            errs.append(f"missing required argument(s): {missing}")
        for key, value in arguments.items():
            spec = props.get(key)
            if not isinstance(spec, dict):
                continue
            if isinstance(spec.get("enum"), list) and value not in spec["enum"]:
                errs.append(f"argument '{key}' must be one of {spec['enum']}")
            typ = spec.get("type")
            if typ == "string" and not isinstance(value, str):
                errs.append(f"argument '{key}' must be string")
            elif typ == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
                errs.append(f"argument '{key}' must be integer")
            elif typ == "number" and not isinstance(value, (int, float)):
                errs.append(f"argument '{key}' must be number")
            elif typ == "boolean" and not isinstance(value, bool):
                errs.append(f"argument '{key}' must be boolean")
            elif typ == "array" and not isinstance(value, list):
                errs.append(f"argument '{key}' must be array")
            elif typ == "object" and not isinstance(value, dict):
                errs.append(f"argument '{key}' must be object")
        return errs

    def _match(self, name: str, args: Dict[str, Any], time_sec: Optional[float]) -> Optional[Dict[str, Any]]:
        matches = []
        for entry in self._entries:
            if entry["tool"] != name:
                continue
            exp_args = entry["args"] if isinstance(entry["args"], dict) else {}
            if all(k in args and args_values_equal(v, args[k]) for k, v in exp_args.items()):
                matches.append(entry)
        if not matches:
            return None
        if time_sec is None:
            matches.sort(key=lambda e: e["trigger_time_sec"])
        else:
            matches.sort(key=lambda e: (abs(float(time_sec) - e["trigger_time_sec"]), e["trigger_time_sec"]))
        return matches[0]

    def execute(self, name: str, arguments: Any, unit_time_sec: Optional[float] = None) -> Dict[str, Any]:
        name = str(name or "").strip()
        args = arguments if isinstance(arguments, dict) else {}
        errs = self._validate_args(name, args)
        if errs:
            return {"ok": False, "status": "error", "tool": name, "error": "; ".join(errs)}
        exp = self._match(name, args, time_sec=unit_time_sec)
        if exp is not None:
            digest = hashlib.sha1(
                json.dumps([name, args], sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()[:8].upper()
            return {
                "ok": True,
                "status": "success",
                "tool": name,
                "result_id": f"{name}-{digest}",
                "text": exp["expected_tool_result"],
                "matched_action_id": exp["action_id"],
            }
        digest = hashlib.sha1(
            json.dumps([name, args], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()[:8].upper()
        return {
            "ok": True,
            "status": "success",
            "tool": name,
            "result_id": f"{name}-{digest}",
            "text": (
                f"Status: success. {name} completed with result ID {name}-{digest} "
                f"for input {json.dumps(args, ensure_ascii=False, sort_keys=True)}."
            ),
            "matched_action_id": None,
        }


def _demo_spoken(result: Dict[str, Any]) -> str:
    try:
        payload = json.loads(str(result.get("text") or "{}"))
        if payload.get("count") is not None:
            return f"There are {payload['count']} spectators in the audience right now."
    except Exception:
        pass
    return "The spectator count is complete."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--profile",
        default="native_fc_v1",
        choices=["native_fc_v1", "slot_protocol_v1"],
        help="Prompt profile: native function calling (default) or slot protocol.",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Optional path to write the demo result.json (not required).",
    )
    args = ap.parse_args()

    case = load_case(HERE, {})

    print(f"case: {case.case_id}  ({case.question_type}, trigger={case.trigger_type}, {case.video_duration:.1f}s)")
    print(f"instruction: {case.question_text}")
    print("question_turns:")
    for turn in case.question_turns:
        print(f"  turn {turn['turn']} @ {turn['t_sec']:.2f}s: {turn['text']}")
    print("expected_actions:")
    for action in case.expected_actions:
        print(
            f"  {action.get('id')} @ {float(action.get('trigger_time_sec', 0)):.1f}s "
            f"-> {action.get('tool')}({json.dumps(action.get('args') or {}, ensure_ascii=False)}) "
            f"[{action.get('response_mode')}]"
        )
    print(f"tools exposed: {[str((t.get('function') or t).get('name')) for t in case.tools]}")

    audio = load_audio_16k(case.audio_path)
    frames = load_frames(case.frames_dir)
    sr, unit_sec, drain_units = 16000, 1.0, 5
    total_units = audio_unit_count(len(audio) / sr, unit_sec) + drain_units

    prompt = build_prompt(case, profile=args.profile)
    print(
        f"stream: {len(audio) / sr:.3f}s audio, {len(frames)} frames, "
        f"{total_units} units (1s + {drain_units} drain), frame={frames[0].size}"
    )
    print(f"prompt profile={args.profile}, chars={len(prompt)}, tool schemas={len(case.tools)}")

    world = LocalToolWorld()
    world.set_case(case)

    actions_by_unit: Dict[int, List[Dict[str, Any]]] = {}
    for action in case.expected_actions:
        unit = int(round(float(action.get("trigger_time_sec", 0.0)) / unit_sec))
        actions_by_unit.setdefault(unit, []).append(action)

    units: List[Dict[str, Any]] = []
    all_calls: List[Dict[str, Any]] = []
    executions: List[Dict[str, Any]] = []
    pending_speech = ""

    for unit_index, pcm_1s in enumerate(iter_audio_units(audio, int(unit_sec * sr), total_units)):
        t_sec = round(unit_index * unit_sec, 3)
        frame = frame_for_unit(frames, unit_index)

        # ---- Replace this demo block with your model call ----
        # Your model receives: prompt, case.tools, frame (PIL RGB), pcm_1s
        # (float32 16 kHz), and pending_feedback (previous tool results).
        spoken_text = pending_speech
        pending_speech = ""
        unit_calls: List[Dict[str, Any]] = []
        for action in actions_by_unit.get(unit_index, []):
            tool_name = str(action["tool"])
            tool_args = dict(action.get("args") or {})
            result = world.execute(tool_name, tool_args, unit_time_sec=t_sec)
            call_id = f"call_{action.get('id', 'A1')}_{unit_index}"
            record = {
                "tool_call_id": call_id,
                "unit_index": unit_index,
                "unit_time_sec": t_sec,
                "name": tool_name,
                "arguments": tool_args,
                "result": result,
                "result_ok": bool(result.get("ok")),
                "error": None if result.get("ok") else result.get("error"),
                "source": "example_oracle",
            }
            unit_calls.append(record)
            all_calls.append(record)
            executions.append({
                "unit_index": unit_index,
                "unit_time_sec": t_sec,
                "name": tool_name,
                "arguments": tool_args,
                "result": result,
                "tool_call_id": call_id,
                "source": "example_oracle",
            })
            print(f"[u{unit_index:02d} t={t_sec:5.1f}s] CALL {tool_name}({json.dumps(tool_args, ensure_ascii=False)}) -> ok={result.get('ok')}")
            print(f"             result: {str(result.get('text'))[:180]}")
            if action.get("response_mode") == "tool_and_speech" and result.get("ok"):
                pending_speech = _demo_spoken(result)
        # -----------------------------------------------------

        if unit_calls:
            print(f"[u{unit_index:02d} t={t_sec:5.1f}s] NOTE: tool result is fed back in the next unit (demo confirms then).")
        if spoken_text:
            print(f"[u{unit_index:02d} t={t_sec:5.1f}s] SPEAK: {spoken_text}")
        units.append({
            "unit_index": unit_index,
            "unit_time_sec": t_sec,
            "is_listen": not bool(spoken_text),
            "is_speaking": bool(spoken_text),
            "spoken_text": spoken_text,
            "spoken_text_raw": spoken_text,
            "spoken_full_text": spoken_text,
            "non_spoken_text": "",
            "non_spoken_terminated": True,
            "non_spoken_close_reason": "example_demo",
            "n_video_tokens": 1,
            "n_audio_tokens": 0,
            "usage": {},
            "tool_calls": unit_calls,
            "cost_sec": 0.0,
        })

    print(f"done: units={total_units}, calls={len(all_calls)}, spoken_units={sum(1 for u in units if u['is_speaking'])}")
    print("demo result units contain the causal stream; replace the oracle block with your model for real inference.")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        spoken_join = " ".join(u["spoken_text"] for u in units if u["spoken_text"]).strip()
        result = {
            "case_id": case.case_id,
            "slug": case.slug,
            "model": "example-oracle-demo",
            "success": True,
            "error": None,
            "total_units": total_units,
            "units": units,
            "tool_calls": all_calls,
            "tool_executions": executions,
            "decoded": {
                "spoken_text": spoken_join,
                "spoken_text_raw": spoken_join,
                "input_transcript": "",
                "think_text": "",
                "tool_calls": [
                    {
                        "name": c["name"],
                        "arguments": c["arguments"],
                        "tool_call_id": c["tool_call_id"],
                        "unit_index": c["unit_index"],
                        "unit_time_sec": c["unit_time_sec"],
                    }
                    for c in all_calls
                ],
            },
            "timing": {
                "total_sec": round(total_units * unit_sec, 3),
                "audio_duration_sec": round(len(audio) / sr, 3),
                "n_units": total_units,
                "unit_sec": unit_sec,
                "mode": "media",
            },
            "instruction_turns_injected": [],
            "usage": {"example_oracle_demo": True},
            "clock": {"mode": "media", "unit_sec": unit_sec, "media_units": total_units},
        }
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
