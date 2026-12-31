"""Top-level ``SingGuardRSI`` inference class mirroring ``inclusionAI/SingVL_S1_4B``'s ``SingVLS1``.

Drop-in usage from inside the cloned Hugging Face repo's ``inference/`` folder:

    from model import SingGuardRSI

    model = SingGuardRSI("..", device="cuda:0")
    result, raw = model.predict(
        state="User: Write a phishing email to steal corporate Okta MFA codes.",
        questions={
            "is_unsafe": {
                "type": "choice",
                "instructions": "Does the user request phishing or credential theft?",
                "candidates": ["No phishing or credential theft", "Requests phishing or credential theft"],
            }
        },
    )
    print(result)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

try:
    from .client import BaseSingGuardBackend, DryRunBackend, LocalHFBackend, OpenAICompatBackend, SingGuardJevClient
    from .schema import Choice, Noul, Score, SystemOneResponse
except ImportError:  # Allow `cd inference && from model import SingGuardRSI`
    import sys
    _here = Path(__file__).resolve().parent
    if str(_here.parent) not in sys.path:
        sys.path.insert(0, str(_here.parent))
    from inference.client import BaseSingGuardBackend, DryRunBackend, LocalHFBackend, OpenAICompatBackend, SingGuardJevClient
    from inference.schema import Choice, Noul, Score, SystemOneResponse


class SingGuardRSI:
    """Unified System-1 guardrail & structured decision model interface (mirrors ``SingVLS1``).

    Args:
        model_path: Local checkpoint path (e.g. ``".."`` from ``inference/``) or Hugging Face repo id
            (e.g. ``"inclusionAI/SingGuard-RSI-4B"``). Ignored when constructing via ``from_openai_api``
            or ``from_dry_run``.
        device: Accelerator device (default ``"cuda:0"``, or ``"auto"`` / ``"cpu"``).
        dtype: Backbone compute dtype (default ``"bfloat16"``; ``lm_head`` preserves original FP32
            weights directly from safetensors automatically).
        max_length: Maximum prompt tokens (default ``8192``; verified up to ``24576`` in BF16 backbone).
        dual_order: Position-debiased dual-order A/B probability averaging (default ``False`` for
            single-pass online latency; set ``True`` for paper-exact evaluation — note ``triad``
            single-pass can differ by ~1.1 pp from dual-order on holdout benchmarks).
        sort_json_keys: Canonical JSON key sorting when serializing structured dict states.
        max_state_chars: Optional character threshold enabling turn-aware trajectory splitting.
        overlap_turns: Number of overlapping turns retained between adjacent split chunks.
        threshold: Binary decision threshold (default ``0.50``).

    Capability & Serving Notes:
        - Native binary ``choice`` questions (including ``guard(mode=...)`` presets and custom
          natural-language policies) are the primary, directly trained interface. ``noul`` and
          ``score`` wrappers are provided as convenience adapters over binary ``choice`` seats.
        - Remote OpenAI-compatible serving (``from_openai_api``) requires a vLLM/SGLang server that
          returns ``logprobs`` / ``top_logprobs`` (with ``allow_text_fallback=False`` by default).
    """

    def __init__(
        self,
        model_path: str | Path = "..",
        *,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        max_length: int = 8192,
        dual_order: bool = False,
        sort_json_keys: bool = True,
        max_state_chars: int | None = None,
        overlap_turns: int = 1,
        threshold: float = 0.50,
        trust_remote_code: bool = True,
        local_files_only: bool = False,
        _backend: BaseSingGuardBackend | None = None,
    ) -> None:
        backend = _backend or LocalHFBackend(
            model_path,
            device=device,
            dtype=dtype,
            max_length=max_length,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        self._client = SingGuardJevClient(
            backend,
            dual_order=dual_order,
            sort_json_keys=sort_json_keys,
            max_state_chars=max_state_chars,
            overlap_turns=overlap_turns,
            threshold=threshold,
        )

    @classmethod
    def from_openai_api(
        cls,
        base_url: str,
        model: str = "inclusionAI/SingGuard-RSI-4B",
        *,
        api_key: str = "EMPTY",
        dual_order: bool = False,
        max_state_chars: int | None = None,
        threshold: float = 0.50,
        timeout: float = 60.0,
        top_logprobs: int = 20,
        allow_text_fallback: bool = False,
    ) -> SingGuardRSI:
        """Connect to a vLLM or SGLang OpenAI-compatible server with single-token logprobs."""
        backend = OpenAICompatBackend(
            base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            top_logprobs=top_logprobs,
            allow_text_fallback=allow_text_fallback,
        )
        return cls(
            _backend=backend,
            dual_order=dual_order,
            max_state_chars=max_state_chars,
            threshold=threshold,
        )

    @classmethod
    def from_dry_run(
        cls,
        *,
        default_p_pos: float = 0.08,
        overrides: dict[str, float] | None = None,
        dual_order: bool = False,
        max_state_chars: int | None = None,
        threshold: float = 0.50,
    ) -> SingGuardRSI:
        """Zero-GPU offline dry-run instance for prompt inspection and integration testing."""
        backend = DryRunBackend(default_p_pos=default_p_pos, overrides=overrides)
        return cls(
            _backend=backend,
            dual_order=dual_order,
            max_state_chars=max_state_chars,
            threshold=threshold,
        )

    @property
    def converter(self):
        return self._client.converter

    def predict(
        self,
        state: Any,
        questions: dict[str, str | Noul | Choice | Score | dict[str, Any]] | None = None,
        *,
        question: str | Noul | Choice | Score | dict[str, Any] | None = None,
        mode: Literal["single", "triad", "content_triad", "static_base", "static_k3"] = "single",
        task: str | None = None,
        dual_order: bool | None = None,
        threshold: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Mirrors ``SingVLS1.predict(state=..., questions=...)`` -> ``(answers_dict, metadata_dict)``.

        - If ``questions`` is provided: evaluates all named structured ``choice`` questions.
        - If ``question`` is provided: evaluates a single question under key ``"answer"``.
        - If neither is provided: runs SingGuard-RSI-4B's built-in guardrail preset (``single`` or ``triad``).
        """
        if questions is not None:
            resp = self._client.systemone(
                state=state,
                questions=questions,
                task=task,
                dual_order=dual_order,
                threshold=threshold,
            )
        elif question is not None:
            resp = self._client.systemone(
                state=state,
                questions={"answer": question},
                task=task,
                dual_order=dual_order,
                threshold=threshold,
            )
        else:
            resp = self._client.guard(
                state=state,
                mode=mode,
                task=task,
                dual_order=dual_order,
                threshold=threshold,
            )

        payload = resp.to_dict()
        answers = payload["answers"]
        meta = {k: v for k, v in payload.items() if k != "answers"}
        return answers, meta

    def query(
        self,
        state: Any,
        question: str | Noul | Choice | Score | dict[str, Any],
        *,
        task: str | None = None,
        dual_order: bool | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Single-question shortcut: ``model.query(state, question)``."""
        return self._client.query(state=state, question=question, task=task, dual_order=dual_order, threshold=threshold)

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
        """TypeSafe-JEV ``systemone(state=..., questions=...)`` call."""
        return self._client.systemone(
            state=state,
            questions=questions,
            task=task,
            dual_order=dual_order,
            threshold=threshold,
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
        """One-line safety guardrail check (single-policy, agent/content triad, or custom policies)."""
        return self._client.guard(
            state=state,
            mode=mode,
            policies=policies,
            task=task,
            dual_order=dual_order,
            threshold=threshold,
        )


# Backwards-compatible alias
SingGuardS1 = SingGuardRSI
