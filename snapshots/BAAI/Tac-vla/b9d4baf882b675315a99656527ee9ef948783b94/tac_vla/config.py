"""Shared defaults for the tactile policy and its command-line tools."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.json"


def _unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"duplicate field: {name}")
        fields[name] = value
    return fields


@dataclass(frozen=True)
class TacVLAConfig:
    tactile_input: str
    fusion_mode: Literal["gated", "add"]
    max_age_ms: float
    num_steps: int
    seed: int

    def __post_init__(self):
        if self.tactile_input != "point_cloud_xyz":
            raise ValueError("tactile_input must be point_cloud_xyz")
        if self.fusion_mode not in ("gated", "add"):
            raise ValueError("fusion_mode must be gated or add")
        age = self.max_age_ms
        if type(age) not in (int, float) or not 0 <= age <= torch.finfo(torch.float32).max:
            raise ValueError("max_age_ms must be a nonnegative finite float32 value")
        object.__setattr__(self, "max_age_ms", float(age))
        if type(self.num_steps) is not int or self.num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        if type(self.seed) is not int or not -(2**63) <= self.seed < 2**64:
            raise ValueError("seed is outside the range supported by PyTorch")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG) -> "TacVLAConfig":
        try:
            text = Path(path).read_text(encoding="utf-8")
            values = json.loads(text, object_pairs_hook=_unique_fields)
            if not isinstance(values, dict):
                raise ValueError("expected a JSON object")
            return cls(**values)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
