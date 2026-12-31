# coding=utf-8
"""HuggingFace PretrainedConfig for LLaDA3LiveTalkerForConditionalGeneration."""

from __future__ import annotations

from typing import Any, Dict, Optional

from transformers import PretrainedConfig


DEFAULT_TALKER_CONFIG: Dict[str, Any] = {
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_act": "silu",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 32768,
    "vocab_size": 3072,
    "text_vocab_size": 151936,
    "text_hidden_size": 2048,
    "num_code_groups": 16,
    "codec_pad_id": 2148,
    "codec_bos_id": 2149,
    "codec_eos_token_id": 2150,
    "codec_think_id": 2154,
    "codec_nothink_id": 2155,
    "codec_think_bos_id": 2156,
    "codec_think_eos_id": 2157,
    "codec_seg_eos_id": 2158,
    "codec_language_id": {
        "chinese": 2055,
        "english": 2050,
        "german": 2053,
        "italian": 2070,
        "portuguese": 2071,
        "spanish": 2054,
        "japanese": 2058,
        "korean": 2064,
        "french": 2061,
        "russian": 2069,
    },
}

DEFAULT_MTP_CONFIG: Dict[str, Any] = {
    "backbone_dim": 2048,
    "dim": 1024,
    "intermediate_size": 3072,
    "num_heads": 16,
    "num_kv_heads": 8,
    "head_dim": 128,
    "num_codebooks": 16,
    "vocab_size": 2048,
    "shared_layers": 4,
    "norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "attention_gate": True,
    "residual_stream": True,
}

DEFAULT_DECODER_CONFIG: Dict[str, Any] = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "latent_dim": 1024,
    "codebook_dim": 512,
    "codebook_size": 2048,
    "decoder_dim": 1536,
    "hidden_act": "silu",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "layer_scale_initial_scale": 0.01,
    "max_position_embeddings": 8000,
    "head_dim": 64,
    "num_attention_heads": 16,
    "num_hidden_layers": 8,
    "num_key_value_heads": 16,
    "num_quantizers": 16,
    "num_semantic_quantizers": 1,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "semantic_codebook_size": 4096,
    "sliding_window": 72,
    "upsample_rates": [8, 5, 4, 3],
    "upsampling_ratios": [2, 2],
    "vector_quantization_hidden_dimension": 512,
}


class LLaDA3LiveTalkerConfig(PretrainedConfig):
    """Configuration class for standalone `LLaDA3LiveTalkerForConditionalGeneration`."""

    model_type = "llada3_live_talker"

    def __init__(
        self,
        talker_config: Optional[Dict[str, Any]] = None,
        mtp_config: Optional[Dict[str, Any]] = None,
        decoder_config: Optional[Dict[str, Any]] = None,
        speakers: Optional[Dict[str, Dict[str, Any]]] = None,
        default_speaker: str = "llada_female",
        feedback_codebooks: int = 16,
        tts_bos_token_id: int = 151672,
        tts_eos_token_id: int = 151673,
        tts_pad_token_id: int = 151671,
        seg_text_eos_token_id: int = 151690,
        im_start_token_id: int = 151644,
        im_end_token_id: int = 151645,
        sample_rate: int = 24000,
        frame_rate: float = 12.5,
        samples_per_frame: int = 1920,
        default_seed: int = 43,
        default_temperature: float = 0.70,
        default_top_k: int = 30,
        default_top_p: float = 0.90,
        default_mtp_top_k: int = 50,
        default_repetition_penalty: float = 1.05,
        default_sliding_seen: int = 128,
        default_pad_after: int = 4,
        default_carry_trailing_space: bool = True,
        default_do_reindex: bool = True,
        default_anchor_frames: int = 64,
        default_keep_recent_frames: int = 256,
        default_mtp_keep_recent_frames: int = 32,
        default_silence_early_stop_frames: int = 38,
        default_silence_rms_threshold: float = 0.003,
        default_advance_on_chunk_limit: bool = True,
        max_past: int = 8192,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.talker_config = {**DEFAULT_TALKER_CONFIG, **(talker_config or {})}
        self.mtp_config = {**DEFAULT_MTP_CONFIG, **(mtp_config or {})}
        self.decoder_config = {**DEFAULT_DECODER_CONFIG, **(decoder_config or {})}
        self.speakers = speakers or {
            "llada_female": {"id": 3011, "dialect": False},
            "default": {"id": 3011, "dialect": False},
        }
        self.default_speaker = str(default_speaker)
        self.feedback_codebooks = int(feedback_codebooks)

        self.tts_bos_token_id = int(tts_bos_token_id)
        self.tts_eos_token_id = int(tts_eos_token_id)
        self.tts_pad_token_id = int(tts_pad_token_id)
        self.seg_text_eos_token_id = int(seg_text_eos_token_id)
        self.im_start_token_id = int(im_start_token_id)
        self.im_end_token_id = int(im_end_token_id)

        self.sample_rate = int(sample_rate)
        self.frame_rate = float(frame_rate)
        self.samples_per_frame = int(samples_per_frame)

        self.default_seed = int(default_seed)
        self.default_temperature = float(default_temperature)
        self.default_top_k = int(default_top_k)
        self.default_top_p = float(default_top_p)
        self.default_mtp_top_k = int(default_mtp_top_k)
        self.default_repetition_penalty = float(default_repetition_penalty)
        self.default_sliding_seen = int(default_sliding_seen)
        self.default_pad_after = int(default_pad_after)
        self.default_carry_trailing_space = bool(default_carry_trailing_space)
        self.default_do_reindex = bool(default_do_reindex)
        self.default_anchor_frames = int(default_anchor_frames)
        self.default_keep_recent_frames = int(default_keep_recent_frames)
        self.default_mtp_keep_recent_frames = int(default_mtp_keep_recent_frames)
        self.default_silence_early_stop_frames = int(default_silence_early_stop_frames)
        self.default_silence_rms_threshold = float(default_silence_rms_threshold)
        self.default_advance_on_chunk_limit = bool(default_advance_on_chunk_limit)
        self.max_past = int(max_past)


__all__ = ["LLaDA3LiveTalkerConfig"]
