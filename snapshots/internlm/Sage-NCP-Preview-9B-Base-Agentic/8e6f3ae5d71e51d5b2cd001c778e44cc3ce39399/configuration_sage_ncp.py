"""Transformers configuration for Sage-NCP."""

from __future__ import annotations

import math

from transformers import PretrainedConfig


def validate_yarn(scaling):
    if not isinstance(scaling, dict) or scaling.get('rope_type', scaling.get('type')) != 'yarn':
        raise ValueError('Long-context Sage-NCP requires explicit YaRN parameters')
    result = dict(scaling)
    if 'type' in result and 'rope_type' in result and result['type'] != result['rope_type']:
        raise ValueError('conflicting YaRN type and rope_type')
    result.pop('type', None)
    result['rope_type'] = 'yarn'
    for key in ['factor', 'original_max_position_embeddings']:
        if key not in result:
            raise ValueError(f'YaRN requires explicit {key}')
    for key, default in [('beta_fast', 32.0), ('beta_slow', 1.0)]:
        result.setdefault(key, default)
    for key in ['factor', 'beta_fast', 'beta_slow']:
        if type(result[key]) not in (int, float) or not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f'invalid YaRN {key}')
    if result['factor'] < 1 or result['beta_fast'] < result['beta_slow']:
        raise ValueError('YaRN requires factor >= 1 and beta_fast >= beta_slow')
    if type(result['original_max_position_embeddings']) is not int or result['original_max_position_embeddings'] <= 0:
        raise ValueError('invalid YaRN original_max_position_embeddings')
    allowed = {'rope_type', 'factor', 'original_max_position_embeddings', 'beta_fast', 'beta_slow',
               'attention_factor', 'mscale', 'mscale_all_dim', 'truncate', 'rope_theta',
               'partial_rotary_factor'}
    if set(result) - allowed:
        raise ValueError(f'unsupported YaRN fields: {sorted(set(result) - allowed)}')
    for key in ['attention_factor', 'mscale', 'mscale_all_dim']:
        if key in result and (type(result[key]) not in (int, float) or not math.isfinite(result[key])
                              or result[key] < 0):
            raise ValueError(f'invalid YaRN {key}')
    if result.get('attention_factor', 1.0) <= 0:
        raise ValueError('YaRN attention_factor must be positive')
    if 'truncate' in result and type(result['truncate']) is not bool:
        raise ValueError('YaRN truncate must be boolean')
    # Apply the YaRN amplitude once, on the MLA positional slice.
    if result.get('mscale', 1.0) != 1.0 or result.get('mscale_all_dim', 0.0) != 0.0:
        raise ValueError('Sage-NCP requires mscale=1 and mscale_all_dim=0')
    expected = 1.0 + 0.1 * math.log(result['factor'])
    if not math.isclose(result.get('attention_factor', expected), expected, rel_tol=1e-12):
        raise ValueError('YaRN attention_factor disagrees with mscale')
    result.setdefault('attention_factor', expected)
    for key in ('rope_theta', 'partial_rotary_factor'):
        if key in result and (type(result[key]) not in (int, float)
                              or not math.isfinite(result[key]) or result[key] <= 0):
            raise ValueError(f'invalid YaRN {key}')
    return result


class SageNCPConfig(PretrainedConfig):
    """Settings for the token encoder, concept predictor and token decoder."""

    model_type = "sage_ncp"
    has_no_defaults_at_init = True
    required_concept_merge_mode = "raw_logits"

    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 12288,
        vocab_size: int = 248320,
        encoder_layers: int = 8,
        predictor_layers: int = 16,
        decoder_layers: int = 8,
        num_attention_heads: int = 24,
        q_lora_rank: int = 1536,
        kv_lora_rank: int = 512,
        qk_head_dim: int = 192,
        qk_pos_emb_head_dim: int = 64,
        v_head_dim: int = 256,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_conv_kernel_dim: int = 4,
        chunk_size: int = 4,
        num_codebooks: int = 32,
        codebook_size: int = 128,
        layernorm_epsilon: float = 1.0e-6,
        mudd_epsilon: float = 1.0e-6,
        cross_mudd_epsilon: float = 1.0e-6,
        concept_route_epsilon: float = 1.0e-5,
        rotary_base: float = 10_000_000.0,
        rotary_percent: float = 0.25,
        mla_rotary_percent: float = 1.0,
        max_position_embeddings: int = 8192,
        self_mudd_block_size: int = 4,
        cross_mudd_block_size: int = 4,
        encoder_cross_num_sources: int | None = None,
        predictor_cross_num_sources: int | None = None,
        attention_output_gate: bool = False,
        branch_output_rmsnorm: bool = True,
        concept_merge_mode: str = "raw_logits",
        validation_status: str | None = None,
        rope_scaling=None,
        rope_parameters=None,
        **kwargs,
    ) -> None:
        scaling = validate_yarn(rope_scaling if rope_scaling is not None else rope_parameters)
        if rope_parameters is not None and validate_yarn(rope_parameters) != scaling:
            raise ValueError('rope_parameters and rope_scaling disagree')
        # PretrainedConfig normalizes YaRN during initialization.
        self.max_position_embeddings = int(max_position_embeddings)
        scaling.setdefault("rope_theta", rotary_base)
        self.rope_scaling = dict(scaling)
        self.rope_parameters = dict(scaling)
        kwargs.pop("use_cache", None)
        kwargs.setdefault("architectures", ["SageNCPForCausalLM"])
        kwargs.setdefault("bos_token_id", None)
        kwargs.setdefault("eos_token_id", 248044)
        kwargs.setdefault("pad_token_id", 248044)
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)

        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.vocab_size = int(vocab_size)
        self.encoder_layers = int(encoder_layers)
        self.predictor_layers = int(predictor_layers)
        self.decoder_layers = int(decoder_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.q_lora_rank = int(q_lora_rank)
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_head_dim = int(qk_head_dim)
        self.qk_pos_emb_head_dim = int(qk_pos_emb_head_dim)
        self.v_head_dim = int(v_head_dim)
        self.linear_num_key_heads = int(linear_num_key_heads)
        self.linear_num_value_heads = int(linear_num_value_heads)
        self.linear_key_head_dim = int(linear_key_head_dim)
        self.linear_value_head_dim = int(linear_value_head_dim)
        self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
        self.chunk_size = int(chunk_size)
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.layernorm_epsilon = float(layernorm_epsilon)
        self.rms_norm_eps = self.layernorm_epsilon
        self.mudd_epsilon = float(mudd_epsilon)
        self.cross_mudd_epsilon = float(cross_mudd_epsilon)
        self.concept_route_epsilon = float(concept_route_epsilon)
        self.rotary_base = float(rotary_base)
        self.rotary_percent = float(rotary_percent)
        self.mla_rotary_percent = float(mla_rotary_percent)
        self.max_position_embeddings = int(max_position_embeddings)
        self.self_mudd_block_size = int(self_mudd_block_size)
        self.cross_mudd_block_size = int(cross_mudd_block_size)
        self.encoder_cross_num_sources = int(
            encoder_cross_num_sources
            if encoder_cross_num_sources is not None
            else 1
            + (self.encoder_layers + self.cross_mudd_block_size - 1)
            // self.cross_mudd_block_size
        )
        self.predictor_cross_num_sources = int(
            predictor_cross_num_sources
            if predictor_cross_num_sources is not None
            else 1
            + (self.predictor_layers + self.cross_mudd_block_size - 1)
            // self.cross_mudd_block_size
        )
        self.attention_output_gate = bool(attention_output_gate)
        self.branch_output_rmsnorm = bool(branch_output_rmsnorm)
        self.concept_merge_mode = str(concept_merge_mode)
        if validation_status is not None:
            self.validation_status = str(validation_status)

        self.num_hidden_layers = (
            self.encoder_layers + self.predictor_layers + self.decoder_layers
        )
        self.num_key_value_heads = self.num_attention_heads
        self.head_dim = self.qk_head_dim + self.qk_pos_emb_head_dim
        self.use_cache = False
        self.runtime_mode = "pure_hf_full_prefix_recompute"
        self.shift_tokens = self.chunk_size - 1

        if self.hidden_size % self.num_codebooks:
            raise ValueError("hidden_size must be divisible by num_codebooks")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear value heads must be divisible by key heads")
        if self.self_mudd_block_size <= 0:
            raise ValueError("Sage-NCP requires Block-MUDD")
        if self.cross_mudd_block_size != 4:
            raise ValueError("Sage-NCP requires Cross-MUDD block size 4")
        expected_encoder_sources = 1 + (
            self.encoder_layers + self.cross_mudd_block_size - 1
        ) // self.cross_mudd_block_size
        expected_predictor_sources = 1 + (
            self.predictor_layers + self.cross_mudd_block_size - 1
        ) // self.cross_mudd_block_size
        if self.encoder_cross_num_sources != expected_encoder_sources:
            raise ValueError("Sage-NCP encoder cross routes require block-end summaries")
        if self.predictor_cross_num_sources != expected_predictor_sources:
            raise ValueError("Sage-NCP predictor cross routes require block-end summaries")
        if self.attention_output_gate:
            raise ValueError(
                "Sage-NCP was trained without MLA output gates"
            )
        if not self.branch_output_rmsnorm:
            raise ValueError("Sage-NCP requires branch-output RMSNorm")
        if self.mla_rotary_percent != 1.0:
            raise ValueError("Sage-NCP rotates the full MLA positional slice")
        if self.concept_merge_mode != self.required_concept_merge_mode:
            raise ValueError(
                f"{self.model_type} requires {self.required_concept_merge_mode} "
                "concept decoding"
            )

        theta = self.rope_scaling.get('rope_theta', self.rotary_base)
        if theta != self.rotary_base or kwargs.get('rope_theta', theta) != theta:
            raise ValueError('YaRN rope_theta must match rotary_base')
        # MLA has already isolated the positional part of each head.
        partial = self.qk_pos_emb_head_dim * self.mla_rotary_percent / (self.qk_head_dim + self.qk_pos_emb_head_dim)
        if (self.rope_scaling.get('partial_rotary_factor', partial) != partial
                or kwargs.get('partial_rotary_factor', partial) != partial):
            raise ValueError('YaRN partial_rotary_factor does not match the MLA positional slice')
        self.rope_parameters = dict(self.rope_scaling)


__all__ = ["SageNCPConfig", "validate_yarn"]
