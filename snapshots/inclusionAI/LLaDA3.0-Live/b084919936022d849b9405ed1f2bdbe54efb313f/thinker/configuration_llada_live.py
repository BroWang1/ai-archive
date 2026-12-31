"""Hugging Face configuration for LLaDA3 Live."""

from transformers import PretrainedConfig


def _nested(cls, config):
    if isinstance(config, cls):
        return config
    return cls(**(config or {}))


class LLaDA3LiveTextConfig(PretrainedConfig):
    model_type = "llada3_live_text"


class LLaDA3LiveAudioConfig(PretrainedConfig):
    model_type = "llada3_live_audio"


class LLaDA3LiveThinkerConfig(PretrainedConfig):
    model_type = "llada3_live_thinker"
    sub_configs = {"text_config": LLaDA3LiveTextConfig, "audio_config": LLaDA3LiveAudioConfig}

    def __init__(self, text_config=None, audio_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = _nested(LLaDA3LiveTextConfig, text_config)
        self.audio_config = _nested(LLaDA3LiveAudioConfig, audio_config)


class LLaDA3LiveConfig(PretrainedConfig):
    model_type = "llada3_live"
    sub_configs = {"thinker_config": LLaDA3LiveThinkerConfig}
    is_composition = True

    def __init__(self, thinker_config=None, duplex=None, **kwargs):
        super().__init__(**kwargs)
        self.thinker_config = _nested(LLaDA3LiveThinkerConfig, thinker_config)
        self.duplex = duplex

    def get_text_config(self, decoder=False, **kwargs):
        return self.thinker_config.text_config if hasattr(self, "thinker_config") else self
