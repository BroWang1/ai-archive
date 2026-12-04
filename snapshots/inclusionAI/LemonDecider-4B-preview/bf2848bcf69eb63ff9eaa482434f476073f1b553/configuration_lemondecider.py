# Author:浅斟
"""LemonJev 4B decision inference configuration. See LICENSE and NOTICE."""
import math

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config


class LemonDeciderConfig(Qwen3_5Config):
    """Inference-only configuration for the bundled decision readout."""

    model_type = "lemondecider_decision"

    def __init__(
        self,
        codes=None,
        token_ids=None,
        max_options=255,
        temperature=1.0,
        max_input_length=8192,
        attention_mode="noncausal_full_attention",
        pooling="last",
        code_scheme="letters-v1",
        decision_protocol="autojev-v1",
        model_id="lemonjev-4b-decision-20261202-v1",
        **kwargs,
    ):
        auto_map = kwargs.pop("auto_map", None)
        super().__init__(**kwargs)
        if attention_mode != "noncausal_full_attention" or pooling != "last":
            raise ValueError("Unsupported inference configuration")
        if type(max_options) is not int or not 1 <= max_options <= 255:
            raise ValueError("max_options must be in 1..255")
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if type(max_input_length) is not int or max_input_length < 1:
            raise ValueError("max_input_length must be positive")
        if decision_protocol != "autojev-v1":
            raise ValueError("Unsupported decision protocol")
        if code_scheme not in ("letters-v1", "number30-v1"):
            raise ValueError("Unsupported option code scheme")
        self.codes = list(codes or [])
        self.token_ids = list(token_ids or [])
        if self.codes or self.token_ids:
            if (
                len(self.codes) != max_options
                or len(self.token_ids) != max_options
                or len(set(self.codes)) != max_options
                or len(set(self.token_ids)) != max_options
                or any(
                    type(t) is not int or not 0 <= t < self.text_config.vocab_size
                    for t in self.token_ids
                )
            ):
                raise ValueError("Invalid option code table")
        self.max_options = max_options
        self.temperature = float(temperature)
        self.max_input_length = max_input_length
        self.attention_mode = attention_mode
        self.pooling = pooling
        self.code_scheme = code_scheme
        self.decision_protocol = decision_protocol
        self.model_id = model_id
        self.text_config.is_causal = False
        if auto_map is not None:
            self.auto_map = auto_map