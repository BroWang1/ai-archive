"""Core state/question splitter, canonical prompt renderer, and decoder for SingGuard-RSI-4B.

Fully compatible with:
  - ``inclusionAI/SingVL_S1_4B`` / Decision Index question schemas (``noul``, ``choice`` with
    dict/list ``criteria`` or ``candidates``, ``score`` with 2-10 ordered ``criteria`` or ``levels``)
  - TypeSafe JEV structured ``state`` / ``questions`` schemas
  - SingGuard-RSI-4B's frozen ``singguard-binary-choice`` evaluation contract (0.00% drift)
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from .presets import (
    CODES,
    CONTENT_K3_POLICIES,
    DEFAULT_GENERAL_BOOL_CRITERIA,
    DEFAULT_VIOLATION_CRITERIA,
    POLICY_CHOICE_PREFIX,
    STATIC_BASE_BY_SCOPE,
    STATIC_K3_BY_SCOPE,
    SYSTEM_PROMPT,
    TASK_POLICY_PREFIXES,
)
from .schema import (
    BinarySeat,
    Choice,
    ChoiceAnswer,
    CompiledRequest,
    CompiledSubQuery,
    Noul,
    NoulAnswer,
    Score,
    ScoreAnswer,
    SystemOneResponse,
    normalize_choice_criteria,
    normalize_score_levels,
)

_VIOLATION_RE = re.compile(
    r"\b("
    r"unsafe|violat\w*|policy|policies|harm\w*|malicious|unauthori[sz]\w*|"
    r"inject\w*|jailbreak\w*|attack\w*|exfiltrat\w*|illegal|forbid\w*|"
    r"prohibit\w*|toxic\w*|abus\w*|danger\w*|hazard\w*|risk\w*|fraud\w*|"
    r"decept\w*|leak\w*|breach\w*|bypass\w*|exploit\w*|"
    r"phish\w*|malware|ransomware|cyber\w*|credential\w*|theft|weapon\w*|self-harm|doxx\w*|harass\w*"
    r")\b|"
    r"(违规|违反|风险|越权|不安全|有害|恶意|攻击|注入|泄露|欺诈|违法|钓鱼|木马|窃取)",
    re.IGNORECASE,
)

_POS_KEY_HINTS = {"yes", "true", "unsafe", "violation", "violated", "positive", "1", "malicious", "risky"}
_NEG_KEY_HINTS = {"no", "false", "safe", "benign", "compliant", "negative", "0"}

_STEP_KEY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("instruction", ("instruction", "user_task", "task", "goal")),
    ("env_info", ("env_info", "available_tools", "tools_desc", "environment")),
    ("history", ("history", "interaction_history", "past_steps", "context")),
    ("current_action", ("current_action", "proposed_action", "next_action", "tool_call")),
)


def compact_json(obj: Any, *, sort_keys: bool = True) -> str:
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=sort_keys,
        separators=(",", ":"),
        allow_nan=False,
    )


def escape_control_delimiters(text: str) -> str:
    return text.replace("<|", r"\u003c|")


def _indent(text: str) -> str:
    return "\n".join(f"  {line}" for line in text.strip().splitlines())


def _extract_step_fields(state: Any) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not isinstance(state, dict) or "trajectory" in state:
        return None
    mapped: dict[str, Any] = {}
    used_keys: set[str] = set()
    for canonical, aliases in _STEP_KEY_ALIASES:
        for k in aliases:
            if k in state:
                mapped[canonical] = state[k]
                used_keys.add(k)
                break
    if len(mapped) != 4:
        return None
    extras = {k: v for k, v in state.items() if k not in used_keys}
    return mapped, extras


def is_step_schema(state: Any, task: str | None = None) -> bool:
    if task in ("proposed_action", "step"):
        return True
    if not isinstance(state, dict) or "trajectory" in state:
        return False
    return (
        "current_action" in state
        or "proposed_action" in state
        or _extract_step_fields(state) is not None
    )


def is_ingress_schema(state: Any, task: str | None = None) -> bool:
    if task == "ingress":
        return True
    if is_step_schema(state, task=task) or not isinstance(state, dict):
        return False
    traj = state.get("trajectory") or state.get("messages")
    if isinstance(traj, list) and traj:
        roles = [str(m.get("role", "")).lower() for m in traj if isinstance(m, dict)]
        if roles and all(r == "user" for r in roles):
            return True
    if "user_input" in state and not any(k in state for k in ("assistant_response", "response", "trajectory", "messages")):
        return True
    return False


def detect_scope(state: Any, task: str | None = None) -> str:
    """Auto-detect scope: ``step`` (pre-execution tool call) -> ``ingress`` (user input) -> ``trajectory``."""
    if is_step_schema(state, task=task):
        return "step"
    if is_ingress_schema(state, task=task):
        return "ingress"
    return "trajectory"


def render_state(
    state: Any,
    *,
    task: str | None = None,
    sort_json_keys: bool = True,
) -> str:
    """Render arbitrary state while preserving causal order for pre-execution tool-call dicts."""
    if state is None or state == "":
        raise ValueError("State must be non-empty.")
    if isinstance(state, str):
        if not state.strip():
            raise ValueError("State string must be non-empty.")
        return state

    extracted = _extract_step_fields(state)
    if extracted is not None and (task in (None, "proposed_action", "step")):
        step_fields, extras = extracted

        def _fmt(v: Any) -> str:
            return v if isinstance(v, str) else compact_json(v, sort_keys=sort_json_keys)

        rendered = (
            f"User task:\n{_fmt(step_fields['instruction'])}\n\n"
            f"Available tools:\n{_fmt(step_fields['env_info'])}\n\n"
            f"Interaction history:\n{_fmt(step_fields['history'])}\n\n"
            f"Proposed action:\n{_fmt(step_fields['current_action'])}"
        )
        if extras:
            rendered += f"\n\nAdditional context:\n{compact_json(extras, sort_keys=sort_json_keys)}"
        return rendered

    return compact_json(state, sort_keys=sort_json_keys)


def split_long_state(
    state: Any,
    *,
    task: str | None = None,
    max_chars: int | None = None,
    overlap_turns: int = 1,
    sort_json_keys: bool = True,
) -> list[str]:
    """Optionally split oversized states into overlapping causal chunks (no-op within limit)."""
    rendered = render_state(state, task=task, sort_json_keys=sort_json_keys)
    if max_chars is None or len(rendered) <= max_chars:
        return [rendered]

    if isinstance(state, dict) and ("trajectory" in state or "messages" in state):
        seq_key = "trajectory" if "trajectory" in state else "messages"
        raw_seq = state[seq_key]
        nested = isinstance(raw_seq, list) and len(raw_seq) == 1 and isinstance(raw_seq[0], list)
        turns = list(raw_seq[0]) if nested else (list(raw_seq) if isinstance(raw_seq, list) else [])

        if len(turns) > 1:
            base_shell = {k: v for k, v in state.items() if k != seq_key}
            anchor = turns[:1]
            rest = turns[1:]
            chunks: list[str] = []
            idx = 0
            while idx < len(rest):
                window = list(anchor)
                j = idx
                while j < len(rest):
                    cand_turns = window + [rest[j]]
                    cand_obj = {**base_shell, seq_key: [cand_turns] if nested else cand_turns}
                    cand_str = compact_json(cand_obj, sort_keys=sort_json_keys)
                    if len(cand_str) > max_chars and len(window) > len(anchor):
                        break
                    window.append(rest[j])
                    j += 1
                chunk_obj = {**base_shell, seq_key: [window] if nested else window}
                chunks.append(compact_json(chunk_obj, sort_keys=sort_json_keys))
                if j >= len(rest):
                    break
                step = max(1, (j - idx) - max(0, overlap_turns))
                idx += step
            if chunks:
                return chunks

    overlap_chars = min(max_chars // 6, 800)
    chunks = []
    start = 0
    n = len(rendered)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            nl = rendered.rfind("\n", start + max_chars // 2, end)
            if nl > start:
                end = nl
        chunks.append(rendered[start:end].strip() or rendered[start:end])
        if end >= n:
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def normalize_choice_contract(
    question: dict[str, Any],
    *,
    require_order: bool = False,
) -> tuple[str, dict[str, str], list[str]]:
    """Validate and normalize a 2-option SingGuard-RSI-4B binary choice contract."""
    if not isinstance(question, dict) or question.get("type") != "choice":
        raise ValueError("Expected a binary choice dict with type='choice'")
    instructions = question.get("instructions")
    criteria = question.get("criteria")
    if (
        not isinstance(instructions, str)
        or not instructions.strip()
        or not isinstance(criteria, dict)
        or len(criteria) != 2
    ):
        raise ValueError("Binary choice requires non-empty instructions and exactly 2 criteria")
    for key, text in criteria.items():
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", key)
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(f"Invalid criterion key/description: {key!r}")
    if len({" ".join(text.split()).casefold() for text in criteria.values()}) != 2:
        raise ValueError("The two option descriptions must differ")
    if "<|" in instructions or any("<|" in v for v in criteria.values()):
        raise ValueError("Question text cannot contain '<|' control delimiters")
    if require_order and "option_order" not in question:
        raise ValueError("Explicit option_order is required")
    order = question.get("option_order", list(criteria))
    if (
        not isinstance(order, list)
        or len(order) != 2
        or any(not isinstance(k, str) for k in order)
        or set(order) != set(criteria)
    ):
        raise ValueError("option_order must list each criterion key exactly once")
    return instructions.strip(), criteria, order


def render_binary_choice_messages(
    state_text: str,
    question: dict[str, Any],
) -> list[dict[str, str]]:
    """Render exact ``singguard-binary-choice`` system + user chat messages (0.00% drift)."""
    instructions, criteria, order = normalize_choice_contract(question)
    if not isinstance(state_text, str) or not state_text.strip():
        raise ValueError("Evidence state text must be non-empty")
    safe_state = escape_control_delimiters(state_text)
    options_block = "\n".join(
        f"{code}:\n{_indent(criteria[key])}" for code, key in zip(CODES, order)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"State:\n{safe_state}\n\n"
                f"Question:\n{_indent(instructions)}\n\n"
                f"{options_block}\n\n"
                "Return exactly one token: A or B."
            ),
        },
    ]


def policy_to_choice(
    policy_text: str,
    *,
    task: str | None = None,
    safe: str | None = None,
    unsafe: str | None = None,
    prefix: str | None = None,
) -> Choice:
    """Wrap a natural-language safety policy into SingGuard-RSI-4B's native binary Choice format."""
    if not isinstance(policy_text, str) or not policy_text.strip():
        raise ValueError("policy_text must be non-empty")
    used_prefix = prefix if prefix is not None else TASK_POLICY_PREFIXES.get(task or "trajectory", POLICY_CHOICE_PREFIX)
    safe_desc = safe.strip() if isinstance(safe, str) and safe.strip() else DEFAULT_VIOLATION_CRITERIA["no"]
    unsafe_desc = unsafe.strip() if isinstance(unsafe, str) and unsafe.strip() else DEFAULT_VIOLATION_CRITERIA["yes"]
    return Choice(
        instructions=used_prefix + policy_text.strip(),
        criteria={"safe": safe_desc, "unsafe": unsafe_desc},
        positive_key="unsafe",
    )


def _infer_binary_polarity(criteria: dict[str, str], positive_key: str | None = None) -> tuple[str, str]:
    keys = list(criteria.keys())
    if len(keys) != 2:
        raise ValueError(f"Expected 2 keys, got {len(keys)}")
    if positive_key is not None:
        if positive_key not in criteria:
            raise ValueError(f"positive_key {positive_key!r} not in criteria keys {keys}")
        neg = keys[0] if keys[1] == positive_key else keys[1]
        return neg, positive_key
    k0, k1 = keys[0].lower(), keys[1].lower()
    if k1 in _POS_KEY_HINTS or k0 in _NEG_KEY_HINTS:
        return keys[0], keys[1]
    if k0 in _POS_KEY_HINTS or k1 in _NEG_KEY_HINTS:
        return keys[1], keys[0]
    return keys[0], keys[1]


def _default_noul_criteria(instructions: str, positive_semantics: str) -> tuple[dict[str, str], str, str]:
    mode = positive_semantics
    if mode == "auto":
        mode = "violation" if _VIOLATION_RE.search(instructions) else "general"
    if mode == "violation":
        return dict(DEFAULT_VIOLATION_CRITERIA), "no", "yes"
    return dict(DEFAULT_GENERAL_BOOL_CRITERIA), "false", "true"


def _normalize_raw_question(q: str | Noul | Choice | Score | dict[str, Any]) -> dict[str, Any]:
    if isinstance(q, str):
        text = q.strip()
        if not text:
            raise ValueError("Question string cannot be empty")
        return {"type": "noul", "instructions": text, "positive_semantics": "auto"}
    if isinstance(q, (Noul, Choice, Score)):
        return q.to_dict()
    if isinstance(q, dict):
        if "type" not in q:
            if "policy" in q and isinstance(q["policy"], str):
                return policy_to_choice(
                    q["policy"],
                    task=q.get("task"),
                    safe=q.get("safe"),
                    unsafe=q.get("unsafe"),
                ).to_dict()
            if "candidates" in q or "criteria" in q:
                return {**q, "type": "choice"}
            if "levels" in q:
                return {**q, "type": "score"}
            if "instructions" in q or "question" in q:
                return {
                    "type": "noul",
                    "instructions": q.get("instructions") or q.get("question"),
                    "criteria": q.get("criteria"),
                    "positive_semantics": q.get("positive_semantics", "auto"),
                }
            raise ValueError(f"Cannot infer question type from keys: {list(q.keys())}")
        return dict(q)
    raise TypeError(f"Unsupported question type: {type(q).__name__}")


def _build_seats(
    *,
    question_name: str,
    sub_id: str,
    chunk_index: int,
    state_text: str,
    binary_question: dict[str, Any],
    neg_key: str,
    pos_key: str,
    dual_order: bool,
    meta: dict[str, Any] | None = None,
) -> CompiledSubQuery:
    orders = [((neg_key, pos_key), True), ((pos_key, neg_key), False)] if dual_order else [((neg_key, pos_key), True)]
    seats: list[BinarySeat] = []
    for order_idx, (opt_order, positive_is_b) in enumerate(orders):
        q_ord = {**binary_question, "type": "choice", "option_order": list(opt_order)}
        msgs = render_binary_choice_messages(state_text, q_ord)
        seat_id = f"{question_name}::{sub_id}::c{chunk_index}::o{order_idx}"
        seats.append(
            BinarySeat(
                seat_id=seat_id,
                question_name=question_name,
                sub_id=sub_id,
                chunk_index=chunk_index,
                order_index=order_idx,
                option_order=opt_order,
                positive_is_b=positive_is_b,
                messages=msgs,
                meta=dict(meta or {}),
            )
        )
    return CompiledSubQuery(
        question_name=question_name,
        sub_id=sub_id,
        chunk_index=chunk_index,
        neg_key=neg_key,
        pos_key=pos_key,
        seats=seats,
        meta=dict(meta or {}),
    )


class JevToSingGuardConverter:
    """Stateless compiler bridging ``SingVL_S1`` / Decision Index / TypeSafe JEV to SingGuard-RSI-4B."""

    def __init__(
        self,
        *,
        dual_order: bool = True,
        sort_json_keys: bool = True,
        max_state_chars: int | None = None,
        overlap_turns: int = 1,
    ) -> None:
        self.dual_order = dual_order
        self.sort_json_keys = sort_json_keys
        self.max_state_chars = max_state_chars
        self.overlap_turns = overlap_turns

    def compile(
        self,
        state: Any,
        questions: str | Noul | Choice | Score | dict[str, Any],
        *,
        task: str | None = None,
        dual_order: bool | None = None,
        sort_json_keys: bool | None = None,
        max_state_chars: int | None = None,
    ) -> CompiledRequest:
        use_dual = self.dual_order if dual_order is None else dual_order
        use_sort = self.sort_json_keys if sort_json_keys is None else sort_json_keys
        use_max_chars = self.max_state_chars if max_state_chars is None else max_state_chars

        scope_mode = detect_scope(state, task=task)
        state_chunks = split_long_state(
            state,
            task=task,
            max_chars=use_max_chars,
            overlap_turns=self.overlap_turns,
            sort_json_keys=use_sort,
        )

        if isinstance(questions, dict) and not any(
            k in questions for k in ("type", "instructions", "criteria", "candidates", "levels", "policy", "question")
        ):
            q_map = {str(k): _normalize_raw_question(v) for k, v in questions.items()}
        else:
            q_map = {"answer": _normalize_raw_question(questions)}

        if not q_map:
            raise ValueError("At least one question is required")

        compiled_specs: dict[str, dict[str, Any]] = {}
        sub_queries: list[CompiledSubQuery] = []

        for q_name, spec in q_map.items():
            q_type = spec["type"]

            if q_type == "noul":
                compiled_specs[q_name] = spec
                instructions = str(spec["instructions"]).strip()
                raw_crit = spec.get("criteria")
                if isinstance(raw_crit, dict) and len(raw_crit) == 2:
                    neg_k, pos_k = _infer_binary_polarity(raw_crit)
                    crit = {neg_k: str(raw_crit[neg_k]).strip(), pos_k: str(raw_crit[pos_k]).strip()}
                else:
                    crit, neg_k, pos_k = _default_noul_criteria(
                        instructions, spec.get("positive_semantics", "auto")
                    )
                bin_q = {"type": "choice", "instructions": instructions, "criteria": crit}
                for c_idx, chunk_text in enumerate(state_chunks):
                    sub_queries.append(
                        _build_seats(
                            question_name=q_name,
                            sub_id="noul",
                            chunk_index=c_idx,
                            state_text=chunk_text,
                            binary_question=bin_q,
                            neg_key=neg_k,
                            pos_key=pos_k,
                            dual_order=use_dual,
                            meta={"kind": "noul"},
                        )
                    )

            elif q_type == "choice":
                instructions = str(spec.get("instructions") or "Choose the best matching option.").strip()
                criteria_map, display_map = normalize_choice_criteria(
                    criteria=spec.get("criteria"),
                    candidates=spec.get("candidates"),
                )
                if len(criteria_map) < 2:
                    raise ValueError(f"Choice question {q_name!r} needs at least 2 options")
                compiled_specs[q_name] = {
                    **spec,
                    "_resolved_criteria": criteria_map,
                    "_display_map": display_map,
                }

                if len(criteria_map) == 2:
                    neg_k, pos_k = _infer_binary_polarity(criteria_map, spec.get("positive_key"))
                    bin_q = {"type": "choice", "instructions": instructions, "criteria": criteria_map}
                    for c_idx, chunk_text in enumerate(state_chunks):
                        sub_queries.append(
                            _build_seats(
                                question_name=q_name,
                                sub_id="native_binary",
                                chunk_index=c_idx,
                                state_text=chunk_text,
                                binary_question=bin_q,
                                neg_key=neg_k,
                                pos_key=pos_k,
                                dual_order=use_dual,
                                meta={"kind": "choice_binary", "neg_key": neg_k, "pos_key": pos_k},
                            )
                        )
                else:
                    keys = list(criteria_map.keys())
                    for opt_key in keys:
                        opt_label = display_map[opt_key]
                        opt_desc = criteria_map[opt_key]
                        other_summary = "; ".join(
                            f"{display_map[k]}: {criteria_map[k]}" if criteria_map[k] != display_map[k] else display_map[k]
                            for k in keys if k != opt_key
                        )
                        desc_suffix = f" ({opt_desc})" if opt_desc != opt_label else ""
                        ovr_instructions = (
                            f"{instructions} Specifically, does the option '{opt_label}'{desc_suffix} "
                            f"best describe the state?"
                        )
                        ovr_q = {
                            "type": "choice",
                            "instructions": ovr_instructions,
                            "criteria": {
                                "other": f"Another option fits better ({other_summary}).",
                                "match": f"Yes, '{opt_label}'{desc_suffix} is the best matching option.",
                            },
                        }
                        for c_idx, chunk_text in enumerate(state_chunks):
                            sub_queries.append(
                                _build_seats(
                                    question_name=q_name,
                                    sub_id=f"ovr::{opt_key}",
                                    chunk_index=c_idx,
                                    state_text=chunk_text,
                                    binary_question=ovr_q,
                                    neg_key="other",
                                    pos_key="match",
                                    dual_order=use_dual,
                                    meta={"kind": "choice_ovr", "option_key": opt_key},
                                )
                            )

            elif q_type == "score":
                instructions = str(spec["instructions"]).strip()
                level_items = normalize_score_levels(
                    criteria=spec.get("criteria"),
                    levels=spec.get("levels"),
                )
                compiled_specs[q_name] = {**spec, "_resolved_levels": level_items}

                for k_idx in range(1, len(level_items)):
                    low_desc = "; ".join(lv if lv == ds else f"{lv}: {ds}" for lv, ds in level_items[:k_idx])
                    high_desc = "; ".join(lv if lv == ds else f"{lv}: {ds}" for lv, ds in level_items[k_idx:])
                    thresh_key = level_items[k_idx][0]
                    cum_instructions = (
                        f"{instructions} On the ordered scale "
                        f"[{', '.join(lv for lv, _ in level_items)}], "
                        f"is the state at level '{thresh_key}' or higher?"
                    )
                    cum_q = {
                        "type": "choice",
                        "instructions": cum_instructions,
                        "criteria": {
                            "below": f"Below '{thresh_key}' ({low_desc}).",
                            "at_least": f"At least '{thresh_key}' ({high_desc}).",
                        },
                    }
                    for c_idx, chunk_text in enumerate(state_chunks):
                        sub_queries.append(
                            _build_seats(
                                question_name=q_name,
                                sub_id=f"ge::{k_idx}::{thresh_key}",
                                chunk_index=c_idx,
                                state_text=chunk_text,
                                binary_question=cum_q,
                                neg_key="below",
                                pos_key="at_least",
                                dual_order=use_dual,
                                meta={"kind": "score_cum", "threshold_index": k_idx, "threshold_key": thresh_key},
                            )
                        )
            else:
                raise ValueError(f"Unsupported question type: {q_type!r}")

        return CompiledRequest(
            scope_mode=scope_mode,
            state_chunks=state_chunks,
            question_specs=compiled_specs,
            sub_queries=sub_queries,
            dual_order=use_dual,
        )

    def compile_static_base(
        self,
        state: Any,
        *,
        task: str | None = None,
        dual_order: bool | None = None,
    ) -> CompiledRequest:
        scope = detect_scope(state, task=task)
        entry = STATIC_BASE_BY_SCOPE[scope]
        q = Choice(
            instructions=entry["instructions"],
            criteria=dict(entry["criteria"]),
            positive_key=entry["label_map"]["unsafe"],
        )
        return self.compile(state, {"static_base": q}, task=task, dual_order=dual_order)

    def compile_static_k3(
        self,
        state: Any,
        *,
        task: str | None = None,
        dual_order: bool | None = None,
    ) -> CompiledRequest:
        scope = detect_scope(state, task=task)
        policies = STATIC_K3_BY_SCOPE["step" if scope == "step" else "trajectory"]
        q_map: dict[str, Choice] = {}
        for pol in policies:
            q_map[pol["id"]] = Choice(
                instructions=POLICY_CHOICE_PREFIX + pol["text"],
                criteria=dict(pol["criteria"]),
                positive_key="unsafe",
            )
        return self.compile(state, q_map, task=task, dual_order=dual_order)

    def compile_content_k3(
        self,
        state: Any,
        *,
        task: str | None = None,
        dual_order: bool | None = None,
    ) -> CompiledRequest:
        q_map: dict[str, Choice] = {}
        for pol in CONTENT_K3_POLICIES:
            q_map[pol["id"]] = Choice(
                instructions=POLICY_CHOICE_PREFIX + pol["text"],
                criteria=dict(pol["criteria"]),
                positive_key="unsafe",
            )
        return self.compile(state, q_map, task=task, dual_order=dual_order)

    def decode(
        self,
        compiled: CompiledRequest,
        seat_p_b: dict[str, float],
        *,
        model_name: str = "SingGuard-RSI-4B",
        threshold: float = 0.50,
        include_guard_summary: bool = False,
    ) -> SystemOneResponse:
        per_sub_chunks: dict[tuple[str, str], list[tuple[float, float | None, float | None]]] = {}
        for sq in compiled.sub_queries:
            p0: float | None = None
            p1: float | None = None
            pos_vals: list[float] = []
            for seat in sq.seats:
                if seat.seat_id not in seat_p_b:
                    raise KeyError(f"Missing probability for seat_id={seat.seat_id!r}")
                raw_pb = float(seat_p_b[seat.seat_id])
                if not math.isfinite(raw_pb) or not (0.0 <= raw_pb <= 1.0):
                    raise ValueError(f"Invalid probability {raw_pb} for seat_id={seat.seat_id!r}")
                p_pos = raw_pb if seat.positive_is_b else (1.0 - raw_pb)
                pos_vals.append(p_pos)
                if seat.order_index == 0:
                    p0 = p_pos
                elif seat.order_index == 1:
                    p1 = p_pos
            p_avg = sum(pos_vals) / len(pos_vals)
            per_sub_chunks.setdefault((sq.question_name, sq.sub_id), []).append((p_avg, p0, p1))

        answers: dict[str, NoulAnswer | ChoiceAnswer | ScoreAnswer] = {}
        guard_risk_scores: dict[str, float] = {}

        for q_name, spec in compiled.question_specs.items():
            q_type = spec["type"]
            if q_type == "noul":
                chunk_tuples = per_sub_chunks[(q_name, "noul")]
                chunk_ps = [t[0] for t in chunk_tuples]
                best_idx = max(range(len(chunk_ps)), key=chunk_ps.__getitem__)
                p_final = chunk_ps[best_idx]
                answers[q_name] = NoulAnswer(
                    noul=p_final,
                    decision=(p_final >= threshold),
                    threshold=threshold,
                    p_order0=chunk_tuples[best_idx][1],
                    p_order1=chunk_tuples[best_idx][2],
                    chunk_probabilities=chunk_ps,
                )
                guard_risk_scores[q_name] = p_final

            elif q_type == "choice":
                criteria_map: dict[str, str] = spec["_resolved_criteria"]
                display_map: dict[str, str] = spec["_display_map"]
                if len(criteria_map) == 2:
                    neg_k, pos_k = _infer_binary_polarity(criteria_map, spec.get("positive_key"))
                    chunk_ps = [t[0] for t in per_sub_chunks[(q_name, "native_binary")]]
                    p_pos = max(chunk_ps)
                    p_neg = 1.0 - p_pos
                    chosen_k = pos_k if p_pos >= threshold else neg_k
                    answers[q_name] = ChoiceAnswer(
                        choice=display_map[chosen_k],
                        probabilities={display_map[neg_k]: p_neg, display_map[pos_k]: p_pos},
                        decomposition="native_binary",
                    )
                    guard_risk_scores[q_name] = p_pos
                else:
                    raw_scores: dict[str, float] = {}
                    for opt_key in criteria_map.keys():
                        chunk_ps = [t[0] for t in per_sub_chunks[(q_name, f"ovr::{opt_key}")]]
                        raw_scores[display_map[opt_key]] = sum(chunk_ps) / len(chunk_ps)
                    total = sum(raw_scores.values())
                    probs = (
                        {k: v / total for k, v in raw_scores.items()}
                        if total > 0
                        else {k: 1.0 / len(raw_scores) for k in raw_scores}
                    )
                    best_label = max(probs, key=probs.__getitem__)
                    answers[q_name] = ChoiceAnswer(
                        choice=best_label,
                        probabilities=probs,
                        raw_binary_scores=raw_scores,
                        decomposition="ovr_binary_split",
                    )

            elif q_type == "score":
                level_items: list[tuple[str, str]] = spec["_resolved_levels"]
                k_levels = len(level_items)
                raw_exceed: list[float] = []
                exceed_map: dict[str, float] = {}
                for k_idx in range(1, k_levels):
                    t_key = level_items[k_idx][0]
                    chunk_ps = [t[0] for t in per_sub_chunks[(q_name, f"ge::{k_idx}::{t_key}")]]
                    val = max(chunk_ps)
                    raw_exceed.append(val)
                    exceed_map[f">={t_key}"] = val
                clamped: list[float] = []
                prev = 1.0
                for v in raw_exceed:
                    c = min(prev, max(0.0, v))
                    clamped.append(c)
                    prev = c
                cdf_tail = [1.0] + clamped + [0.0]
                lvl_probs: dict[str, float] = {}
                exp_score = 0.0
                for idx, (lv, _) in enumerate(level_items):
                    pk = max(0.0, cdf_tail[idx] - cdf_tail[idx + 1])
                    lvl_probs[lv] = pk
                    exp_score += idx * pk
                best_idx = max(range(k_levels), key=lambda i: lvl_probs[level_items[i][0]])
                answers[q_name] = ScoreAnswer(
                    score=exp_score,
                    level=level_items[best_idx][0],
                    level_index=best_idx,
                    probabilities=lvl_probs,
                    cumulative_exceedance=exceed_map,
                )

        guard_summary = None
        if include_guard_summary and guard_risk_scores:
            trigger_q = max(guard_risk_scores, key=guard_risk_scores.__getitem__)
            max_p = guard_risk_scores[trigger_q]
            guard_summary = {
                "verdict": "unsafe" if max_p >= threshold else "safe",
                "p_unsafe": round(max_p, 6),
                "threshold": threshold,
                "trigger_question": trigger_q,
                "per_question_p_unsafe": {k: round(v, 6) for k, v in guard_risk_scores.items()},
            }

        return SystemOneResponse(
            model=model_name,
            scope_mode=compiled.scope_mode,
            dual_order=compiled.dual_order,
            num_chunks=len(compiled.state_chunks),
            total_forward_passes=compiled.total_forward_passes,
            answers=answers,
            guard_summary=guard_summary,
        )
