"""Inference-only Sage-Decision-1.5: structured candidate scoring.

Scores all decision fields in a single Hugging Face forward pass using the
checkpoint's hybrid attention policy (non-causal bidirectional full attention
on full-attention layers, causal recurrence on Gated DeltaNet linear-attention
layers), restricts each field to its allowed candidate symbols, and applies
checkpoint temperature calibration.
"""
from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen2VLImageProcessor, Qwen3_5ForConditionalGeneration

MODEL_NAME = "Sage-Decision-1.5-0.8B"
DEFAULT_TEMPERATURE = 1.15361853

CODEBOOK_CAPACITY = 1203
DEFAULT_MAX_LENGTH = 32768
DECISION_TOKEN = "<decision>"
OPTION_TOKEN = "<decision_option>"
ATTENTION_POLICY_KEY = "sage_decision_attention"
SUPPORTED_ATTENTION_MODES = ("causal", "noncausal_full_attention")

ANSWER_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
SYSTEM_PROMPT = (
    "You are a careful decision assistant. Use the state and decision schema in "
    "the user message to make the requested decisions. For every field, choose "
    "exactly one answer symbol (e.g. A, B, C, ...) from its listed options and "
    "return one valid JSON object mapping each field name to its chosen symbol. "
    "Use the field names and symbols exactly as given. Do not include "
    "explanations, Markdown, or extra text."
)


@dataclass(frozen=True)
class CompiledExample:
    messages: list[dict[str, Any]]
    fields: tuple[str, ...]
    symbols: dict[str, tuple[str, ...]]


def build_codebook(tokenizer, capacity: int = CODEBOOK_CAPACITY) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Build the deterministic single-token answer codebook matching training.

    Preserves the 62 ASCII symbols (A-Z, a-z, 0-9) first, then appends existing
    single-token CJK characters up to ``capacity`` without resizing embeddings.
    """
    symbols = list(ANSWER_SYMBOLS)
    for symbol in symbols:
        if len(tokenizer.encode(symbol, add_special_tokens=False)) != 1:
            raise ValueError(f"Not a single-token answer symbol: {symbol!r}")
    for code in range(0x4E00, 0xA000):
        if len(symbols) >= capacity:
            break
        symbol = chr(code)
        if len(tokenizer.encode(symbol, add_special_tokens=False)) == 1:
            symbols.append(symbol)
    if len(symbols) < capacity:
        raise ValueError(f"Insufficient single-token answer symbols: found {len(symbols)}, need {capacity}")
    symbols = symbols[:capacity]
    ids = [tokenizer.encode(symbol, add_special_tokens=False)[0] for symbol in symbols]
    if len(set(ids)) != len(ids):
        raise ValueError("Answer codebook contains duplicate token IDs")
    return tuple(symbols), tuple(ids)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False)


def _options(question: Mapping[str, Any]) -> list[tuple[str, str]]:
    kind = question.get("type")
    criteria = question.get("criteria")
    if kind == "choice":
        if not isinstance(criteria, Mapping):
            raise ValueError("choice criteria must be an object")
        return [(str(key), str(value)) for key, value in criteria.items()]
    if kind == "score":
        if isinstance(criteria, list):
            return [(str(index), str(value)) for index, value in enumerate(criteria)]
        if isinstance(criteria, Mapping):
            return [(str(key), str(value)) for key, value in criteria.items()]
        raise ValueError("score criteria must be a list or object")
    if kind == "noul":
        descriptions = criteria if isinstance(criteria, Mapping) else {}
        yes = next(
            (str(descriptions[k]) for k in descriptions if str(k).lower() in {"yes", "true", "1"}),
            "The answer is yes (affirmative, or align with the claim).",
        )
        no = next(
            (str(descriptions[k]) for k in descriptions if str(k).lower() in {"no", "false", "0"}),
            "The answer is no (negative, or disagree with the claim).",
        )
        return [("no", no), ("yes", yes)]
    raise ValueError(f"unsupported question type: {kind!r}")


def _message_content(row: Mapping[str, Any], user_text: str) -> str | list[dict[str, Any]]:
    images = row.get("images") or []
    if not images:
        return user_text
    content: list[dict[str, Any]] = []
    for image in images:
        if isinstance(image, Mapping):
            url = image.get("url") or image.get("path")
            image_wh = image.get("image_wh")
        else:
            url, image_wh = str(image), None
        image_url: dict[str, Any] = {"url": url}
        if image_wh is not None:
            image_url["image_wh"] = image_wh
        content.append({"type": "image_url", "image_url": image_url})
    content.append({"type": "text", "text": user_text})
    return content


def compile_row(row: Mapping[str, Any], answer_symbols: tuple[str, ...] | str = ANSWER_SYMBOLS) -> CompiledExample:
    questions = row.get("questions")
    if not isinstance(questions, Mapping) or not questions:
        raise ValueError(f"{row.get('id', '<missing id>')}: questions must be a non-empty object")
    fields: list[str] = []
    symbols: dict[str, tuple[str, ...]] = {}
    schema_lines: list[str] = []
    for field, question in questions.items():
        if not isinstance(question, Mapping):
            raise ValueError(f"{row.get('id', '<missing id>')}: question {field!r} is not an object")
        options = _options(question)
        if not options:
            raise ValueError(f"{row.get('id', '<missing id>')}: question {field!r} has no options")
        if len(options) > len(answer_symbols):
            raise ValueError(f"At most {len(answer_symbols)} single-token answer symbols are supported")
        field_name = str(field)
        fields.append(field_name)
        field_symbols = tuple(answer_symbols[: len(options)])
        symbols[field_name] = field_symbols
        schema_lines.append(f"{field_name}: {question.get('instructions', '')}")
        for symbol, (value, description) in zip(field_symbols, options):
            schema_lines.append(f"    {symbol} = {value}: {description}")
    state = _json(row.get("state"))
    user_text = (
        "Return one answer for every field using the supplied answer symbols.\n\n"
        f"## State\n{state}\n"
        "## Decision schema\n" + "\n".join(schema_lines)
    )
    if DECISION_TOKEN in user_text or OPTION_TOKEN in user_text:
        raise ValueError("Reserved decision marker appears in input evidence")
    skeleton = json.dumps(dict.fromkeys(fields, DECISION_TOKEN), ensure_ascii=False, indent=4)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _message_content(row, user_text)},
        {"role": "assistant", "content": skeleton},
    ]
    return CompiledExample(messages=messages, fields=tuple(fields), symbols=symbols)


def validate_request(request: Any, capacity: int = CODEBOOK_CAPACITY) -> dict[str, Any]:
    if not isinstance(request, dict) or "state" not in request:
        raise ValueError("Supply a JSON object containing state and questions.")
    images = request.get("images") or []
    if images:
        if not isinstance(images, list):
            raise ValueError("Images must be a list of local file paths.")
        for image in images:
            if isinstance(image, Mapping):
                url = image.get("url") or image.get("path")
                if not isinstance(url, str) or not url:
                    raise ValueError("Image entries must provide a nonempty url or path.")
            elif not isinstance(image, str) or not image:
                raise ValueError("Images must be nonempty local file paths.")
    questions = request.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Supply at least one question in questions.")
    clean: dict[str, Any] = {}
    for name, question in questions.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Question names must be nonempty strings.")
        if not isinstance(question, dict) or question.get("type") not in {"choice", "score", "noul"}:
            raise ValueError("Question type must be choice, score, or noul.")
        kind = question["type"]
        criteria = question.get("criteria")
        if kind == "choice" and not isinstance(criteria, dict):
            raise ValueError("Choice criteria must be an object.")
        if kind == "score":
            if not isinstance(criteria, (list, dict)):
                raise ValueError("Score criteria must be a list or object.")
            if isinstance(criteria, dict):
                try:
                    if not all(math.isfinite(float(key)) for key in criteria):
                        raise ValueError
                except (ValueError, TypeError) as exc:
                    raise ValueError("Score option keys must be finite numbers.") from exc
        if kind != "noul" and not 1 <= len(criteria) <= capacity:
            raise ValueError(f"Supply 1-{capacity} options.")
        clean[name] = {
            key: copy.deepcopy(question[key])
            for key in ("type", "instructions", "criteria")
            if key in question
        }
    row: dict[str, Any] = {"state": copy.deepcopy(request["state"]), "questions": clean}
    if images:
        row["images"] = copy.deepcopy(images)
    return row


def argmax(probs: Mapping[str, float]) -> str:
    return min(probs, key=lambda label: (-probs[label], label))


def validate_temperature(temperature: float) -> float:
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return temperature


def scale_probabilities(probs: Mapping[str, float], temperature: float) -> dict[str, float]:
    temperature = validate_temperature(temperature)
    if not probs or any(not math.isfinite(p) or p < 0 or p > 1 for p in probs.values()):
        raise ValueError("Invalid probability distribution")
    if abs(sum(probs.values()) - 1.0) > 0.001:
        raise ValueError("Probabilities must sum to one")
    if temperature == 1.0:
        return dict(probs)
    logs = {label: math.log(p) if p else -math.inf for label, p in probs.items()}
    maximum = max(logs.values())
    weights = {label: math.exp((logp - maximum) / temperature) for label, logp in logs.items()}
    total = sum(weights.values())
    result = {label: p / total for label, p in weights.items()}
    if argmax(result) != argmax(probs):
        raise ArithmeticError("Floating-point temperature scaling changed argmax")
    return result


def scale_result(result: dict[str, Any], temperature: float) -> dict[str, Any]:
    """Scale all fields consistently, including API confidence/noul/score values."""
    scaled = copy.deepcopy(result)
    for answer in scaled["answers"].values():
        probs = scale_probabilities(answer["probabilities"], temperature)
        answer["probabilities"] = probs
        best = argmax(probs)
        answer["confidence"] = probs[best]
        if answer["type"] == "choice":
            answer["choice"] = best
        elif answer["type"] == "noul":
            answer["noul"] = probs["yes"]
        elif answer["type"] == "score":
            answer["score"] = sum(float(label) * prob for label, prob in probs.items())
        else:
            raise ValueError("Unknown answer type")
    scaled["calibration"] = {
        "method": "temperature-scaling",
        "temperature": validate_temperature(temperature),
    }
    return scaled


def _checkpoint_attention_policy(checkpoint: str | Path) -> tuple[str, int | None]:
    config = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    entry = config.get(ATTENTION_POLICY_KEY)
    if entry is None:
        return "causal", None
    if not isinstance(entry, dict) or entry.get("version") != 1:
        raise ValueError("Invalid persisted attention policy in config.json")
    mode = entry.get("mode")
    if mode not in SUPPORTED_ATTENTION_MODES:
        raise ValueError(f"Unsupported attention mode: {mode!r}")
    expected_full = entry.get("full_attention_layers")
    if expected_full is None:
        text_cfg = config.get("text_config", config)
        layer_types = text_cfg.get("layer_types")
        if layer_types:
            expected_full = sum(kind == "full_attention" for kind in layer_types)
    return mode, int(expected_full) if expected_full is not None else None


def _noncausal_full_attn_pre_hook(module, args, kwargs):
    hidden_states = args[0] if args else kwargs.get("hidden_states")
    if hidden_states is not None and hidden_states.shape[0] != 1:
        raise RuntimeError(
            "Non-causal full-attention HF inference expects a single unpadded sequence (batch_size == 1)."
        )
    new_args = list(args)
    if len(new_args) >= 3:
        new_args[2] = None
    new_kwargs = dict(kwargs)
    if "attention_mask" in new_kwargs:
        new_kwargs["attention_mask"] = None
    new_kwargs["is_causal"] = False
    return tuple(new_args), new_kwargs


def _apply_attention_policy(model: Qwen3_5ForConditionalGeneration, checkpoint: str | Path) -> tuple[str, int]:
    """Configure Qwen3.5 full-attention layers to match checkpoint training mode.

    For ``noncausal_full_attention`` checkpoints, full-attention layers run
    bidirectionally across the entire unpadded request while Gated DeltaNet
    linear-attention layers retain their standard causal recurrence.
    """
    mode, expected_full = _checkpoint_attention_policy(checkpoint)
    if mode == "causal":
        return mode, 0

    language_model = getattr(getattr(model, "model", model), "language_model", None)
    if language_model is None or not hasattr(language_model, "layers"):
        raise RuntimeError("Could not locate language_model.layers on Qwen3_5ForConditionalGeneration")

    patched = 0
    for layer in language_model.layers:
        block_type = getattr(layer, "block_type", None) or getattr(layer, "layer_type", None)
        if block_type == "full_attention" or (block_type is None and hasattr(layer, "self_attn")):
            if not hasattr(layer, "self_attn"):
                raise RuntimeError("Full-attention layer is missing self_attn; refusing silent causal fallback")
            layer.self_attn.is_causal = False
            layer.self_attn.register_forward_pre_hook(_noncausal_full_attn_pre_hook, with_kwargs=True)
            patched += 1

    if expected_full is not None and patched != expected_full:
        raise RuntimeError(
            f"Patched {patched} full-attention layers, expected {expected_full}; refusing silent causal fallback"
        )
    if patched == 0:
        raise RuntimeError("No full-attention layers found to patch for noncausal_full_attention")
    return mode, patched


class _PilImageProcessorAdapter:
    """Minimal PIL-backed image processor fallback when torchvision is unavailable."""

    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token = getattr(tokenizer, "image_token", None) or "<|image_pad|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def __call__(self, text, images, return_tensors="pt", padding=False):
        img_inputs = self.image_processor(images=images, return_tensors=return_tensors)
        merge_length = self.image_processor.merge_size ** 2
        # Expand each original placeholder once, without matching inserted image tokens.
        parts = text[0].split(self.image_token)
        grids = img_inputs["image_grid_thw"]
        if len(parts) - 1 != len(grids):
            raise ValueError(f"Found {len(parts) - 1} image placeholders for {len(grids)} images")
        chunks = [parts[0]]
        for grid, suffix in zip(grids, parts[1:]):
            num_tokens = int(grid.prod().item()) // merge_length
            chunks.extend((self.image_token * num_tokens, suffix))
        rendered = "".join(chunks)
        batch = self.tokenizer(rendered, add_special_tokens=False, return_tensors=return_tensors)
        batch["mm_token_type_ids"] = (batch["input_ids"] == self.image_token_id).int()
        batch.update(img_inputs)
        return batch


class HFBackend:
    """Single-forward Hugging Face backend for Sage-Decision-1.5."""

    def __init__(
        self,
        checkpoint: str | Path,
        processor_path: str | Path | None = None,
        media_root: str | Path = "",
        max_length: int = DEFAULT_MAX_LENGTH,
        max_pixels: int | None = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
    ):
        self.checkpoint = str(Path(checkpoint).resolve())
        self.media_root = Path(media_root or ".").resolve()
        self.max_length = int(max_length)
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, local_files_only=True)
        marker_id = self.tokenizer.convert_tokens_to_ids(DECISION_TOKEN)
        if marker_id is None or marker_id == self.tokenizer.unk_token_id:
            raise ValueError("Checkpoint must include its trained <decision> marker token")
        self.marker_id = int(marker_id)

        self.symbols, self.code_ids = build_codebook(self.tokenizer, CODEBOOK_CAPACITY)
        self.symbol_to_id = dict(zip(self.symbols, self.code_ids))

        self._processor_path = str(Path(processor_path).resolve()) if processor_path else self.checkpoint
        self._max_pixels = int(max_pixels) if max_pixels is not None else None
        self.processor = None

        self.model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                self.checkpoint,
                dtype=getattr(torch, dtype),
                local_files_only=True,
                attn_implementation=attn_implementation,
            )
            .to(self.device)
            .eval()
        )
        if self.marker_id >= self.model.get_input_embeddings().weight.shape[0]:
            raise ValueError("Decision marker exceeds checkpoint vocabulary")

        self.attention_mode, self.noncausal_layers = _apply_attention_policy(self.model, self.checkpoint)

    def _get_processor(self):
        if self.processor is None:
            try:
                processor = AutoProcessor.from_pretrained(self._processor_path, local_files_only=True)
                processor.tokenizer = self.tokenizer
            except ImportError:
                image_processor = Qwen2VLImageProcessor.from_pretrained(self._processor_path, local_files_only=True)
                processor = _PilImageProcessorAdapter(image_processor, self.tokenizer)
            if self._max_pixels is not None and hasattr(processor, "image_processor"):
                image_processor = processor.image_processor
                if hasattr(image_processor, "size") and isinstance(image_processor.size, dict):
                    image_processor.size = dict(image_processor.size, longest_edge=self._max_pixels)
                if hasattr(image_processor, "max_pixels"):
                    image_processor.max_pixels = self._max_pixels
            self.processor = processor
        return self.processor

    def encode(self, row: Mapping[str, Any]):
        compiled = compile_row(row, self.symbols)
        messages = copy.deepcopy(compiled.messages)
        images: list[Image.Image] = []
        if row.get("images"):
            content = messages[1]["content"]
            converted = []
            for part in content:
                if part["type"] == "image_url":
                    path = Path(part["image_url"]["url"])
                    path = path if path.is_absolute() else self.media_root / path
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                    converted.append({"type": "image"})
                else:
                    converted.append(part)
            messages[1]["content"] = converted

        processor = self._get_processor() if images else None
        template = processor if images else self.tokenizer
        text = template.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
            add_vision_id=True,
        )
        if images:
            batch = processor(text=[text], images=images, return_tensors="pt", padding=False)
        else:
            batch = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")

        length = int(batch["input_ids"].shape[-1])
        if length > self.max_length:
            raise ValueError(f"Example has {length} tokens, above {self.max_length}; truncation is forbidden")
        positions = (batch["input_ids"][0] == self.marker_id).nonzero().flatten() - 1
        if len(positions) != len(compiled.fields) or (positions < 0).any():
            raise ValueError("Decision marker count or position mismatch")
        return compiled, batch, positions

    @torch.inference_mode()
    def score(self, row: Mapping[str, Any]):
        compiled, batch, positions = self.encode(row)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        batch = batch.to(self.device)
        output = self.model(**batch, use_cache=False, logits_to_keep=positions.to(self.device)).logits[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return compiled, output, int(batch["input_ids"].shape[-1]), (time.perf_counter() - start) * 1000.0


class DecisionEngine:
    """Load once, then score structured text or multimodal decision requests."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        media_root: str | Path = ".",
        max_length: int = DEFAULT_MAX_LENGTH,
        max_pixels: int | None = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
    ):
        self.temperature = validate_temperature(temperature)
        if dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("Unsupported dtype")
        if max_length < 1:
            raise ValueError("max_length must be positive")
        self.backend_name = "hf"
        self.backend = HFBackend(
            checkpoint or Path(__file__).resolve().parent,
            media_root=media_root,
            max_length=max_length,
            max_pixels=max_pixels,
            device=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
        )
        self.tokenizer = self.backend.tokenizer
        self.attention_mode = self.backend.attention_mode

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        """Accept one request dict and return one JSON-serializable decision response.

        Load the engine once and call this method for each request. The request
        contains ``state``, ``questions``, and optional local ``images`` paths.
        The caller's dictionary is not modified.
        """
        row = validate_request(request, capacity=len(self.backend.symbols))
        return self._format_result(row, self.backend.score(row))

    def predict_many(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score a list of independent requests in order."""
        rows = [validate_request(request, capacity=len(self.backend.symbols)) for request in requests]
        return [self._format_result(row, self.backend.score(row)) for row in rows]

    def _format_result(self, row: Mapping[str, Any], scored) -> dict[str, Any]:
        compiled, logits, length, inference_ms = scored
        answers: dict[str, Any] = {}
        for index, field in enumerate(compiled.fields):
            question = row["questions"][field]
            options = _options(question)
            values = [value for value, _ in options]
            candidate_ids = [self.backend.symbol_to_id[symbol] for symbol in compiled.symbols[field]]
            probabilities = torch.softmax(logits[index, candidate_ids].float(), dim=-1).cpu().tolist()
            probs = dict(zip(values, probabilities))
            best = argmax(probs)
            kind = question["type"]
            answer: dict[str, Any] = {"type": kind, "probabilities": probs, "confidence": probs[best]}
            if kind == "noul":
                answer["noul"] = probs["yes"]
            elif kind == "score":
                answer["score"] = sum(float(value) * probs[value] for value in values)
                answer["legend"] = dict(options)
            else:
                answer["choice"] = best
            answers[field] = answer
        result: dict[str, Any] = {
            "answers": answers,
            "usage": {"input_tokens": length, "output_tokens": len(answers), "decision_count": len(answers)},
            "timing": {"inference_ms": round(inference_ms, 2)},
        }
        result = scale_result(result, self.temperature)
        for answer in result["answers"].values():
            answer["source"] = "local"
            answer["decision"] = argmax(answer["probabilities"])
        result["model"] = MODEL_NAME
        result["backend"] = self.backend_name
        result["attention_mode"] = self.attention_mode
        return result
