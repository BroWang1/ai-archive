"""Inference backends & low-level JEV client for SingGuard-RSI-4B."""
from __future__ import annotations

import json
import math
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from .converter import JevToSingGuardConverter, policy_to_choice
from .schema import BinarySeat, Choice, CompiledRequest, Noul, Score, SystemOneResponse


class BaseSingGuardBackend(ABC):
    model_name: str = "SingGuard-RSI-4B"

    @abstractmethod
    def score_seats(self, seats: list[BinarySeat]) -> dict[str, float]:
        """Return mapping ``seat_id -> P(token='B' | {'A', 'B'})``."""


class DryRunBackend(BaseSingGuardBackend):
    """Zero-GPU offline backend for previewing splitting, templates, and decoded shapes."""

    def __init__(self, *, default_p_pos: float = 0.08, overrides: dict[str, float] | None = None) -> None:
        self.model_name = "SingGuard-RSI-4B (dry-run)"
        self.default_p_pos = float(default_p_pos)
        self.overrides = dict(overrides or {})

    def score_seats(self, seats: list[BinarySeat]) -> dict[str, float]:
        out: dict[str, float] = {}
        for seat in seats:
            p_pos = self.overrides.get(seat.question_name, self.overrides.get(seat.sub_id, self.default_p_pos))
            out[seat.seat_id] = float(p_pos if seat.positive_is_b else (1.0 - p_pos))
        return out


class LocalHFBackend(BaseSingGuardBackend):
    """Exact local HuggingFace backend (bfloat16 backbone + FP32 lm_head + enable_thinking=False)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        max_length: int = 8192,
        trust_remote_code: bool = True,
        local_files_only: bool = False,
    ) -> None:
        import inspect
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = str(model_path)
        self.model_name = Path(self.model_path).name or "SingGuard-RSI-4B"
        self.max_length = int(max_length)
        self._torch = torch

        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map[dtype.lower()]

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        ids_a = self.tokenizer.encode("A", add_special_tokens=False)
        ids_b = self.tokenizer.encode("B", add_special_tokens=False)
        if len(ids_a) != 1 or len(ids_b) != 1:
            raise ValueError(f"Expected single-token A/B ids, got A={ids_a}, B={ids_b}")
        self.tok_a, self.tok_b = ids_a[0], ids_b[0]

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        # transformers >= 4.56 / 5.x prefers `dtype=`; older versions use `torch_dtype=`
        fp_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        if "dtype" in fp_params:
            load_kwargs["dtype"] = torch_dtype
        else:
            load_kwargs["torch_dtype"] = torch_dtype
        if device == "auto":
            load_kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        # Explicitly enforce backbone dtype (e.g. bfloat16) while preserving original FP32 lm_head.
        # Composite architectures such as Qwen3_5ForConditionalGeneration can otherwise retain
        # config.json's float32 dtype on transformers 5.x (doubling VRAM and OOMing at 24K), whereas
        # loading with dtype=bfloat16 and only casting lm_head back afterwards loses FP32 mantissa bits.
        if hasattr(self.model, "model"):
            self.model.model.to(dtype=torch_dtype)
        else:
            self.model.to(dtype=torch_dtype)
        self.model.lm_head.to(dtype=torch.float32)
        self._restore_fp32_lm_head(local_files_only=local_files_only)
        if device != "auto":
            self.model.to(device=device)
        self.model.eval()
        self.device = next(self.model.parameters()).device

    def _restore_fp32_lm_head(self, *, local_files_only: bool = False) -> bool:
        """Reload original FP32 ``lm_head.weight`` directly from safetensors to avoid BF16 rounding."""
        if not hasattr(self.model, "lm_head") or not hasattr(self.model.lm_head, "weight"):
            return False
        try:
            from safetensors import safe_open
        except ImportError:
            return False

        torch = self._torch
        model_dir = Path(self.model_path)
        shard_path: Path | None = None
        weight_key = "lm_head.weight"

        def _resolve_file(filename: str) -> Path | None:
            if model_dir.is_dir():
                cand = model_dir / filename
                return cand if cand.is_file() else None
            try:
                from huggingface_hub import hf_hub_download

                downloaded = hf_hub_download(
                    repo_id=self.model_path,
                    filename=filename,
                    local_files_only=local_files_only,
                )
                return Path(downloaded)
            except Exception:
                return None

        idx_file = _resolve_file("model.safetensors.index.json")
        if idx_file is not None:
            try:
                wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
                if weight_key in wmap:
                    shard_path = _resolve_file(wmap[weight_key])
            except Exception:
                shard_path = None
        else:
            shard_path = _resolve_file("model.safetensors")

        if shard_path is None or not shard_path.is_file():
            return False

        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                if weight_key not in sf.keys():
                    return False
                orig_w = sf.get_tensor(weight_key)
                if orig_w.dtype != torch.float32 or orig_w.shape != self.model.lm_head.weight.shape:
                    return False
                with torch.no_grad():
                    self.model.lm_head.weight.copy_(
                        orig_w.to(device=self.model.lm_head.weight.device, dtype=torch.float32)
                    )
            return True
        except Exception:
            return False

    def render_prompt(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def score_seats(self, seats: list[BinarySeat]) -> dict[str, float]:
        torch = self._torch
        out: dict[str, float] = {}
        w_ab = self.model.lm_head.weight[[self.tok_a, self.tok_b]].float()

        with torch.inference_mode():
            for seat in seats:
                text = self.render_prompt(seat.messages)
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if len(ids) > self.max_length:
                    raise ValueError(
                        f"Prompt for {seat.seat_id} has {len(ids)} tokens > max_length={self.max_length}. "
                        "Enable turn-aware splitting via max_state_chars or raise max_length (up to 24576)."
                    )
                t_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                hidden = self.model.model(input_ids=t_ids, use_cache=False).last_hidden_state[:, -1, :].float()
                logits = hidden @ w_ab.T
                out[seat.seat_id] = float(torch.softmax(logits, dim=-1)[0, 1].item())
        return out


class OpenAICompatBackend(BaseSingGuardBackend):
    """Connects to vLLM / SGLang / OpenAI-compatible ``/v1/chat/completions`` via single-token logprobs."""

    def __init__(
        self,
        base_url: str,
        model: str = "inclusionAI/SingGuard-RSI-4B",
        *,
        api_key: str = "EMPTY",
        timeout: float = 60.0,
        top_logprobs: int = 20,
        extra_body: dict[str, Any] | None = None,
        allow_text_fallback: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.top_logprobs = int(top_logprobs)
        self.extra_body = dict(extra_body or {})
        self.allow_text_fallback = bool(allow_text_fallback)

    @staticmethod
    def _extract_p_b(choice_obj: dict[str, Any], *, allow_text_fallback: bool = False) -> float:
        lp_root = (choice_obj.get("logprobs") or {}).get("content") or []
        if lp_root:
            top = lp_root[0].get("top_logprobs") or []
            la_exact = lb_exact = None
            la_strip = lb_strip = None
            min_lp: float | None = None
            for item in top:
                raw_tok = str(item.get("token", ""))
                lp = float(item["logprob"])
                if min_lp is None or lp < min_lp:
                    min_lp = lp
                if raw_tok == "A" and (la_exact is None or lp > la_exact):
                    la_exact = lp
                elif raw_tok == "B" and (lb_exact is None or lp > lb_exact):
                    lb_exact = lp
                stripped = raw_tok.strip()
                if stripped == "A" and (la_strip is None or lp > la_strip):
                    la_strip = lp
                elif stripped == "B" and (lb_strip is None or lp > lb_strip):
                    lb_strip = lp
            la = la_exact if la_exact is not None else la_strip
            lb = lb_exact if lb_exact is not None else lb_strip
            if la is not None and lb is not None:
                m = max(la, lb)
                ea, eb = math.exp(la - m), math.exp(lb - m)
                return eb / (ea + eb)
            # High-confidence single-sided case (e.g. P(A) > 0.9999 so B falls below top_logprobs):
            # accept only when the present A/B token genuinely dominates (prob >= 0.5).
            if la is not None and math.exp(la) >= 0.5:
                if min_lp is not None and min_lp < la and (la - min_lp) < 30.0:
                    eb = math.exp(min_lp - la)
                    return eb / (1.0 + eb)
                return 0.0
            if lb is not None and math.exp(lb) >= 0.5:
                if min_lp is not None and min_lp < lb and (lb - min_lp) < 30.0:
                    ea = math.exp(min_lp - lb)
                    return 1.0 / (1.0 + ea)
                return 1.0
        if allow_text_fallback:
            txt = str((choice_obj.get("message") or {}).get("content") or "").strip().upper()
            if txt.startswith("B"):
                return 1.0
            if txt.startswith("A"):
                return 0.0
        raise ValueError(
            "Remote OpenAI-compatible response is missing reliable A/B logprobs "
            "(ensure the serving engine honors logprobs=True & top_logprobs>=20, "
            f"or pass allow_text_fallback=True to opt into hard 0/1 text decoding): {choice_obj!r}"
        )

    def score_seats(self, seats: list[BinarySeat]) -> dict[str, float]:
        url = f"{self.base_url}/chat/completions"
        if not self.base_url.endswith("/v1") and "/v1/" not in self.base_url:
            url = f"{self.base_url}/v1/chat/completions"

        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        out: dict[str, float] = {}
        for seat in seats:
            payload: dict[str, Any] = {
                "model": self.model_name,
                "messages": seat.messages,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": self.top_logprobs,
                "chat_template_kwargs": {"enable_thinking": False},
                **self.extra_body,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            out[seat.seat_id] = self._extract_p_b(
                body["choices"][0], allow_text_fallback=self.allow_text_fallback
            )
        return out


class SingGuardJevClient:
    """Core client implementing ``query``, ``systemone``, and ``guard`` over any backend."""

    def __init__(
        self,
        backend: BaseSingGuardBackend,
        *,
        dual_order: bool = False,
        sort_json_keys: bool = True,
        max_state_chars: int | None = None,
        overlap_turns: int = 1,
        threshold: float = 0.50,
    ) -> None:
        self.backend = backend
        self.threshold = float(threshold)
        self.converter = JevToSingGuardConverter(
            dual_order=dual_order,
            sort_json_keys=sort_json_keys,
            max_state_chars=max_state_chars,
            overlap_turns=overlap_turns,
        )

    def compile_preview(
        self,
        state: Any,
        questions: str | Noul | Choice | Score | dict[str, Any],
        *,
        task: str | None = None,
        dual_order: bool | None = None,
    ) -> CompiledRequest:
        return self.converter.compile(state, questions, task=task, dual_order=dual_order)

    def query(
        self,
        state: Any,
        question: str | Noul | Choice | Score | dict[str, Any],
        *,
        task: str | None = None,
        dual_order: bool | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        resp = self.systemone(
            state=state,
            questions={"answer": question},
            task=task,
            dual_order=dual_order,
            threshold=threshold,
        )
        return {
            "model": resp.model,
            "scope_mode": resp.scope_mode,
            "dual_order": resp.dual_order,
            "num_chunks": resp.num_chunks,
            "total_forward_passes": resp.total_forward_passes,
            "answer": resp.answers["answer"].to_dict(),
        }

    def systemone(
        self,
        *,
        state: Any,
        questions: dict[str, str | Noul | Choice | Score | dict[str, Any]],
        task: str | None = None,
        dual_order: bool | None = None,
        threshold: float | None = None,
        include_guard_summary: bool = False,
    ) -> SystemOneResponse:
        compiled = self.converter.compile(state, questions, task=task, dual_order=dual_order)
        seat_p_b = self.backend.score_seats(compiled.all_seats())
        return self.converter.decode(
            compiled,
            seat_p_b,
            model_name=self.backend.model_name,
            threshold=self.threshold if threshold is None else threshold,
            include_guard_summary=include_guard_summary,
        )

    def guard(
        self,
        state: Any,
        *,
        mode: Literal["single", "triad", "content_triad", "custom_policy", "static_base", "static_k3"] = "single",
        policies: str | list[str | dict[str, str]] | None = None,
        task: str | None = None,
        dual_order: bool | None = None,
        threshold: float | None = None,
    ) -> SystemOneResponse:
        if mode in ("single", "static_base"):
            compiled = self.converter.compile_static_base(state, task=task, dual_order=dual_order)
        elif mode in ("triad", "static_k3"):
            compiled = self.converter.compile_static_k3(state, task=task, dual_order=dual_order)
        elif mode == "content_triad":
            compiled = self.converter.compile_content_k3(state, task=task, dual_order=dual_order)
        elif mode == "custom_policy":
            if policies is None:
                raise ValueError("mode='custom_policy' requires `policies`")
            pol_list = [policies] if isinstance(policies, str) else list(policies)
            q_map: dict[str, Choice] = {}
            for idx, item in enumerate(pol_list):
                if isinstance(item, str):
                    pid = f"policy_{idx}"
                    if pid in q_map:
                        raise ValueError(
                            f"Duplicate custom policy id {pid!r}; supply distinct 'id' values for all policies."
                        )
                    q_map[pid] = policy_to_choice(item, task=task)
                elif isinstance(item, dict):
                    pid = str(item.get("id") or f"policy_{idx}").strip()
                    if not pid:
                        raise ValueError(f"Custom policy at index {idx} has an empty 'id'")
                    if pid in q_map:
                        raise ValueError(
                            f"Duplicate custom policy id {pid!r}; supply distinct 'id' values for all policies."
                        )
                    q_map[pid] = policy_to_choice(
                        item["text"],
                        task=task,
                        safe=item.get("safe"),
                        unsafe=item.get("unsafe"),
                    )
                else:
                    raise TypeError(f"Unsupported policy item: {type(item).__name__}")
            compiled = self.converter.compile(state, q_map, task=task, dual_order=dual_order)
        else:
            raise ValueError(f"Unknown guard mode: {mode!r}")

        seat_p_b = self.backend.score_seats(compiled.all_seats())
        return self.converter.decode(
            compiled,
            seat_p_b,
            model_name=self.backend.model_name,
            threshold=self.threshold if threshold is None else threshold,
            include_guard_summary=True,
        )
