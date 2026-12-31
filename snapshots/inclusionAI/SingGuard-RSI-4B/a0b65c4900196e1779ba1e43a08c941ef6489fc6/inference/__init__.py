"""SingGuard-RSI-4B Hugging Face inference package (mirrors ``inclusionAI/SingVL_S1_4B/inference``)."""
from .client import BaseSingGuardBackend, DryRunBackend, LocalHFBackend, OpenAICompatBackend, SingGuardJevClient
from .converter import (
    JevToSingGuardConverter,
    compact_json,
    detect_scope,
    escape_control_delimiters,
    policy_to_choice,
    render_binary_choice_messages,
    render_state,
    split_long_state,
)
from .model import SingGuardRSI, SingGuardS1
from .schema import Choice, ChoiceAnswer, Noul, NoulAnswer, Score, ScoreAnswer, SystemOneResponse

__all__ = [
    "BaseSingGuardBackend",
    "Choice",
    "ChoiceAnswer",
    "DryRunBackend",
    "JevToSingGuardConverter",
    "LocalHFBackend",
    "Noul",
    "NoulAnswer",
    "OpenAICompatBackend",
    "Score",
    "ScoreAnswer",
    "SingGuardJevClient",
    "SingGuardRSI",
    "SingGuardS1",
    "SystemOneResponse",
    "compact_json",
    "detect_scope",
    "escape_control_delimiters",
    "policy_to_choice",
    "render_binary_choice_messages",
    "render_state",
    "split_long_state",
]
