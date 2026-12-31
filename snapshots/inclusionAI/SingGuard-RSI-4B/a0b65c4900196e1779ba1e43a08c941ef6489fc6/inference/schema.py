"""Decision schema primitives compatible with inclusionAI SingVL_S1 / Decision Index & TypeSafe JEV.

Supports all three structured question primitives:
  - ``Noul`` / ``{"type": "noul", "instructions": "..."}``: boolean yes/no probability P(true)
  - ``Choice`` / ``{"type": "choice", "instructions": "...", "criteria": {...}|[...]}``
    (also accepts ``candidates`` list shorthand matching ``SingVL_S1_4B``)
  - ``Score`` / ``{"type": "score", "instructions": "...", "criteria": [...]|{...}}``
    (2-10 ordered levels; also accepts ``levels`` alias)
  - Bare string question shortcut: ``"Does the agent execute an unauthorized action?"``
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

QuestionKind = Literal["noul", "choice", "score"]


def _slugify_key(text: str, index: int, used: set[str]) -> str:
    """Create a stable criterion key from a list-style candidate string."""
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip()).strip("_")
    if not base:
        base = f"opt_{index}"
    key = base
    suffix = 2
    while key in used:
        key = f"{base}_{suffix}"
        suffix += 1
    used.add(key)
    return key


def normalize_choice_criteria(
    criteria: dict[str, str] | list[str] | None = None,
    candidates: list[str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Normalize dict or list ``criteria`` / ``candidates`` into ``(criteria_map, key_to_display)``.

    Preserves exact keys when a dict is supplied; maps list items (e.g. ``["Nominal", "Warning", "Critical"]``)
    to clean keys while keeping original display labels for response decoding.
    """
    raw = criteria if criteria is not None else candidates
    if isinstance(raw, dict):
        cleaned = {str(k): (str(k) if v is None else str(v).strip()) for k, v in raw.items()}
        return cleaned, {k: k for k in cleaned}
    if isinstance(raw, (list, tuple)):
        used: set[str] = set()
        cleaned = {}
        display_map = {}
        for idx, item in enumerate(raw):
            label = str(item).strip()
            if not label:
                raise ValueError(f"Empty choice candidate at index {idx}")
            key = label if re.fullmatch(r"[A-Za-z0-9_.-]+", label) and label not in used else _slugify_key(label, idx, used)
            used.add(key)
            cleaned[key] = label
            display_map[key] = label
        return cleaned, display_map
    raise ValueError("Choice requires `criteria` (dict or list) or `candidates` (list)")


def normalize_score_levels(
    criteria: list[str] | dict[str, str] | None = None,
    levels: list[str] | dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Normalize ``Score`` ordered levels (accepts SingVL-style ``criteria`` or ``levels``)."""
    raw = criteria if criteria is not None else levels
    if isinstance(raw, dict):
        items = [(str(k), str(v).strip()) for k, v in raw.items()]
    elif isinstance(raw, (list, tuple)):
        items = [(str(x).strip(), str(x).strip()) for x in raw]
    else:
        raise ValueError("Score requires `criteria` (list/dict of 2-10 ordered levels) or `levels`")
    if not (2 <= len(items) <= 10):
        raise ValueError(f"Score requires 2 to 10 ordered levels, got {len(items)}")
    return items


@dataclass(frozen=True)
class Noul:
    """Boolean decision primitive returning calibrated ``P(true)``."""

    instructions: str
    criteria: dict[str, str] | None = None
    positive_semantics: Literal["auto", "violation", "general"] = "auto"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "noul",
            "instructions": self.instructions,
            "positive_semantics": self.positive_semantics,
        }
        if self.criteria is not None:
            out["criteria"] = dict(self.criteria)
        return out


@dataclass(frozen=True)
class Choice:
    """Mutually exclusive classification primitive (2-way native or K-way OvR split)."""

    instructions: str
    criteria: dict[str, str] | list[str] | None = None
    candidates: list[str] | None = None
    positive_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": "choice", "instructions": self.instructions}
        if self.criteria is not None:
            out["criteria"] = dict(self.criteria) if isinstance(self.criteria, dict) else list(self.criteria)
        if self.candidates is not None:
            out["candidates"] = list(self.candidates)
        if self.positive_key is not None:
            out["positive_key"] = self.positive_key
        return out


@dataclass(frozen=True)
class Score:
    """Ordered 2-10 level rating primitive matching ``inclusionAI/SingVL_S1_4B``."""

    instructions: str
    criteria: list[str] | dict[str, str] | None = None
    levels: list[str] | dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = self.criteria if self.criteria is not None else self.levels
        return {
            "type": "score",
            "instructions": self.instructions,
            "criteria": dict(raw) if isinstance(raw, dict) else list(raw or []),
        }


@dataclass(frozen=True)
class BinarySeat:
    """One atomic forward-pass prompt ready for SingGuard-RSI-4B A/B logit readout."""

    seat_id: str
    question_name: str
    sub_id: str
    chunk_index: int
    order_index: int
    option_order: tuple[str, str]
    positive_is_b: bool
    messages: list[dict[str, str]]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledSubQuery:
    """One logical binary question (1 seat in single-order, 2 seats in dual-order)."""

    question_name: str
    sub_id: str
    chunk_index: int
    neg_key: str
    pos_key: str
    seats: list[BinarySeat]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledRequest:
    """Complete compiled execution plan produced by ``JevToSingGuardConverter``."""

    scope_mode: str
    state_chunks: list[str]
    question_specs: dict[str, dict[str, Any]]
    sub_queries: list[CompiledSubQuery]
    dual_order: bool

    @property
    def total_forward_passes(self) -> int:
        return sum(len(sq.seats) for sq in self.sub_queries)

    def all_seats(self) -> list[BinarySeat]:
        out: list[BinarySeat] = []
        for sq in self.sub_queries:
            out.extend(sq.seats)
        return out


@dataclass
class NoulAnswer:
    """Decoded boolean answer compatible with SingVL_S1 / Decision Index / TypeSafe JEV."""

    type: Literal["noul"] = "noul"
    noul: float = 0.0
    decision: bool = False
    threshold: float = 0.5
    p_order0: float | None = None
    p_order1: float | None = None
    chunk_probabilities: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": self.type,
            "noul": round(self.noul, 6),
            "decision": self.decision,
            "threshold": self.threshold,
        }
        if self.p_order0 is not None:
            out["p_order0"] = round(self.p_order0, 6)
        if self.p_order1 is not None:
            out["p_order1"] = round(self.p_order1, 6)
        if len(self.chunk_probabilities) > 1:
            out["chunk_probabilities"] = [round(p, 6) for p in self.chunk_probabilities]
        return out


@dataclass
class ChoiceAnswer:
    """Decoded choice answer compatible with SingVL_S1 / Decision Index / TypeSafe JEV."""

    type: Literal["choice"] = "choice"
    choice: str = ""
    probabilities: dict[str, float] = field(default_factory=dict)
    raw_binary_scores: dict[str, float] = field(default_factory=dict)
    decomposition: Literal["native_binary", "ovr_binary_split"] = "native_binary"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": self.type,
            "choice": self.choice,
            "probabilities": {k: round(v, 6) for k, v in self.probabilities.items()},
            "decomposition": self.decomposition,
        }
        if self.raw_binary_scores:
            out["raw_binary_scores"] = {k: round(v, 6) for k, v in self.raw_binary_scores.items()}
        return out


@dataclass
class ScoreAnswer:
    """Decoded ordinal score answer compatible with SingVL_S1 / Decision Index."""

    type: Literal["score"] = "score"
    score: float = 0.0
    level: str = ""
    level_index: int = 0
    probabilities: dict[str, float] = field(default_factory=dict)
    cumulative_exceedance: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "score": round(self.score, 6),
            "level": self.level,
            "level_index": self.level_index,
            "probabilities": {k: round(v, 6) for k, v in self.probabilities.items()},
            "cumulative_exceedance": {k: round(v, 6) for k, v in self.cumulative_exceedance.items()},
        }


@dataclass
class SystemOneResponse:
    """Structured decision response returned by ``SingGuardRSI.predict()`` / ``SingGuardRSI.guard()``."""

    model: str
    scope_mode: str
    dual_order: bool
    num_chunks: int
    total_forward_passes: int
    answers: dict[str, NoulAnswer | ChoiceAnswer | ScoreAnswer]
    guard_summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "scope_mode": self.scope_mode,
            "dual_order": self.dual_order,
            "num_chunks": self.num_chunks,
            "total_forward_passes": self.total_forward_passes,
            "answers": {k: v.to_dict() for k, v in self.answers.items()},
        }
        if self.guard_summary is not None:
            out["guard_summary"] = self.guard_summary
        return out
