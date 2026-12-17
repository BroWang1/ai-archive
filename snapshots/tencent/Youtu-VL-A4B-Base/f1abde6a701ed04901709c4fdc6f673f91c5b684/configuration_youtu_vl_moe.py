# coding=utf-8
"""UTU-VL MoE configuration."""

import math
from typing import Optional

import torch
from transformers.configuration_utils import PretrainedConfig
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig


class YoutuVLMoEConfig(PretrainedConfig):
    r"""
    Configuration for UTU-VL MoE multimodal models.

    默认参数对齐当前验证模型；同一代码路径按 config 中的
    hidden_size / num_hidden_layers / expert 数等字段支持后续 scaling up。
    架构特征：36 KDA + 12 Gated MLA hybrid attention、sigmoid MoE +
    Quantile Balancing global top-k，modality-aware ``qb_beta`` + interleaved
    MRoPE。可选的 ``gr_enabled`` 使用训练侧相同的 GR
    GatedResidual 多流残差传输；它不改变 KDA/MLA、MoE 或 VLM 位置编码。
    """

    model_type = "youtu_vl_moe"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        # ──── LLM 参数 ────
        vocab_size: int = 129280,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        moe_intermediate_size: int = 768,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 32,
        head_dim: int = 128,
        # KDA + Gated MLA hybrid attention. The formal configuration is the
        # K8s manifest's explicit env overrides plus the launcher defaults.
        multi_latent_attention: bool = True,
        experimental_attention_variant: str | None = "kda",
        linear_attention_pattern: list | None = None,
        q_lora_rank: int = 512,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        attention_output_gate: bool = True,
        mla_attn_implementation: str = "flash_attention_2",
        mla_output_gate_type: str = "head_wise",
        short_conv_kernel_size: int = 4,
        use_full_rank_gate: bool = True,
        kda_gate_lower_bound: float = -5.0,
        kda_backend: str = "fla",
        kda_use_fla_short_conv: bool = True,
        kda_use_fused_rmsnorm_gated: bool = True,
        # MLA owns its own RoPE. The formal recipe keeps MLA's positional
        # subspace disabled while the VLM data path still supplies MRoPE.
        mla_rope_type: str = "nope",
        # DSA lightning indexer.  All three unset means dense MLA, so this
        # skeleton still loads a pre-DSA checkpoint unchanged.
        index_n_heads: Optional[int] = None,
        index_head_dim: Optional[int] = None,
        index_topk: Optional[int] = None,
        # GatedResidual residual transport.  The GR ablation in
        # this directory retains the UTU KDA/MLA decoder architecture, but
        # replaces every ordinary residual/norm pair with these multi-stream
        # read/inject modules.
        gr_enabled: bool = True,
        gr_stream_count: int = 4,
        gr_lowrank: int = 256,
        # Qwen3.8-Flash-Next-style N-gram PLE: one early linear-attention
        # injection with a large sparse lookup table.
        ple_layer_ids: list[int] | None = (2,),
        ple_embed_dim: int | None = None,
        ple_conv_kernel_size: int = 4,
        ple_ngram_size: int = 3,
        ple_heads_per_ngram: int = 8,
        ple_ngram_vocab_size_base: int = 4_096_000,
        ple_vocab_size_divisor: int = 128,
        ple_seed: int = 1234,
        ple_eos_token_id: int | None = None,
        ple_multimodal_policy: str = "deepseek_boundary",
        ple_fp8_storage: bool = True,
        ple_fp8_block_size: int = 32,
        # The 1k training checkpoint stores a regular DP-row-sharded FP8
        # table with 256 unreachable tail rows. Preserve that physical shape
        # so conversion, HF and SGLang load exactly the same artifact.
        ple_fp8_table_rows: int | None = 65_538_560,
        # MoE
        n_routed_experts: int = 128,
        num_experts_per_tok: int = 8,
        first_k_dense_replace: int = 1,
        n_shared_experts: int = 1,
        moe_shared_experts_intermediate_size: int = 768,
        enable_multimodal_shared_experts: bool = True,
        multimodal_shared_expert_execution: str = "dense",
        # K3-style QB router: selection is sigmoid-score global Top-K with a
        # persistent score-domain ``qb_beta``; selected experts are always
        # weighted by the original sigmoid(raw router logits).
        moe_router_enable_expert_bias: bool = True,
        moe_router_expert_bias_update_method: str = "quantile",
        topk_method: str = "quantile_balancing",
        moe_router_modality_aware_expert_bias: bool = True,
        moe_router_token_level_modality: bool = True,
        moe_router_quantile_global_histogram: bool = True,
        moe_router_quantile_histogram_bins: int = 1000,
        moe_router_quantile_bias_ema: float = 0.0,
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 2.83,
        # Formal default: H-wide routed experts. Set a positive value only for
        # the optional H -> L -> H LatentMoE ablation.
        moe_latent_size: int | None = None,
        # Optional L-wide routed branch RMSNorm inside LatentMoE, before L -> H.
        moe_routed_expert_rmsnorm: bool = False,
        # 通用 LLM 参数
        # K3 decoder activation: applies to routed experts, shared experts,
        # and dense decoder MLPs alike.
        hidden_act: str = "situ",
        activation_situ_beta: float = 4.0,
        activation_situ_linear_beta: float = 25.0,
        activation_func_clamp_value: float | None = None,
        swiglu_limit: float | None = None,
        max_position_embeddings: int = 262144,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 100000.0,
        rope_scaling: dict = None,
        rope_parameters: dict | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        rotary_percent: float = 1.0,
        use_cache: bool = True,
        # ──── MTP 参数（正式 32B-A4B 不使用 MTP head）────
        mtp_num_layers: int = 0,
        mtp_loss_scaling_factor: float = 0.3,
        # ──── MRoPE 参数 ────
        mrope_section: list = None,
        # ──── 多模态 Token IDs（dsv3_tokenizer4youtu_mllm, vocab=129280）────
        image_token_id: int = 128017,
        video_token_id: int = 128017,
        vision_start_token_id: int = 128015,
        vision_end_token_id: int = 128016,
        # ──── Visual frontend ────
        vision_embedder_type: str = "native_embedder",
        native_embedder_patch_size: int = 16,
        native_embedder_pos_emb_size: int = 2048,
        native_embedder_init_std: float = 0.02,
        native_embedder_position_encoding_type: str = "none",
        native_embedder_use_fine_patch: bool = True,
        native_embedder_sub_dim: int = 1024,
        native_embedder_mm_embed_dim: int | None = 1536,
        native_embedder_conv_kernel_sizes: list[int] | None = None,
        native_embedder_mlp_ratio: float = 1.5,
        native_embedder_rope_theta: float = 100.0,
        native_embedder_rms_norm_eps: float = 1e-6,
        native_embedder_use_pre_conv: bool = True,
        native_embedder_pre_conv_kernel_size: int = 3,
        native_embedder_use_coarse_pos_emb: bool = True,
        native_embedder_coarse_pos_emb_size: int = 512,
        legacy_spatial_merge_size: int = 2,
        # Retained for the explicitly selected historical qwen3_vit path.
        vision_config=None,
        # PretrainedConfig 通用参数
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        kwargs.setdefault("attn_implementation", mla_attn_implementation)

        # LLM
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim

        # KDA + Gated MLA hybrid attention.  The training script uses
        # --experimental-attention-variant kda with
        # --linear-attention-freq '([1]*3+[0]*1)*12', where 1=KDA and 0=MLA.
        self.multi_latent_attention = multi_latent_attention
        self.experimental_attention_variant = experimental_attention_variant
        self.linear_attention_pattern = (
            linear_attention_pattern
            if linear_attention_pattern is not None
            else ([1, 1, 1, 0] * (num_hidden_layers // 4))
        )
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.attention_output_gate = attention_output_gate
        self.mla_attn_implementation = mla_attn_implementation
        self.mla_output_gate_type = mla_output_gate_type
        self.short_conv_kernel_size = short_conv_kernel_size
        self.use_full_rank_gate = use_full_rank_gate
        self.kda_gate_lower_bound = kda_gate_lower_bound
        self.kda_backend = kda_backend
        self.kda_use_fla_short_conv = kda_use_fla_short_conv
        self.kda_use_fused_rmsnorm_gated = kda_use_fused_rmsnorm_gated
        if mla_rope_type not in ("mrope", "nope"):
            raise ValueError(
                "mla_rope_type must be 'mrope' or 'nope', got "
                f"{mla_rope_type!r}."
            )
        self.mla_rope_type = mla_rope_type
        dsa_fields = (index_n_heads, index_head_dim, index_topk)
        if any(f is not None for f in dsa_fields) and None in dsa_fields:
            raise ValueError(
                "index_n_heads, index_head_dim and index_topk must be set together "
                "(all three for DSA, none for dense MLA); got "
                f"n_heads={index_n_heads}, head_dim={index_head_dim}, topk={index_topk}."
            )
        if index_head_dim is not None and index_head_dim < qk_rope_head_dim:
            raise ValueError(
                f"index_head_dim ({index_head_dim}) must cover qk_rope_head_dim "
                f"({qk_rope_head_dim}): the indexer splits its head into "
                "[rope, nope] over the same rotary width as MLA."
            )
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        if gr_enabled:
            if gr_stream_count <= 1:
                raise ValueError(
                    "gr_enabled requires gr_stream_count > 1, got "
                    f"{gr_stream_count}."
                )
            if gr_lowrank <= 0:
                raise ValueError(
                    "gr_enabled requires gr_lowrank > 0, got "
                    f"{gr_lowrank}."
                )
        self.gr_enabled = gr_enabled
        self.gr_stream_count = gr_stream_count
        self.gr_lowrank = gr_lowrank
        self.ple_layer_ids = sorted(set(ple_layer_ids or []))
        self.ple_embed_dim = hidden_size if ple_embed_dim is None else ple_embed_dim
        self.ple_conv_kernel_size = ple_conv_kernel_size
        self.ple_ngram_size = ple_ngram_size
        self.ple_heads_per_ngram = ple_heads_per_ngram
        self.ple_ngram_vocab_size_base = ple_ngram_vocab_size_base
        self.ple_vocab_size_divisor = ple_vocab_size_divisor
        self.ple_seed = ple_seed
        self.ple_fp8_storage = bool(ple_fp8_storage)
        self.ple_fp8_block_size = int(ple_fp8_block_size)
        self.ple_fp8_table_rows = (
            None if ple_fp8_table_rows in (None, 0) else int(ple_fp8_table_rows)
        )
        # PLE document boundaries are part of the learned hash contract.  Keep
        # the historical EOS default, but serialize an explicit override so
        # Megatron, HF, and SGLang reset n-gram history identically.
        self.ple_eos_token_id = (
            int(eos_token_id) if ple_eos_token_id is None else int(ple_eos_token_id)
        )
        if ple_multimodal_policy not in {"qwen_pad_value", "deepseek_boundary"}:
            raise ValueError(
                "ple_multimodal_policy must be 'qwen_pad_value' or "
                f"'deepseek_boundary', got {ple_multimodal_policy!r}."
            )
        if (
            ple_multimodal_policy == "deepseek_boundary"
            and int(pad_token_id) == self.ple_eos_token_id
        ):
            raise ValueError(
                "deepseek_boundary requires pad_token_id to differ from "
                "ple_eos_token_id so padding is not interpreted as a PLE boundary."
            )
        self.ple_multimodal_policy = ple_multimodal_policy

        # MoE
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.first_k_dense_replace = first_k_dense_replace
        self.n_shared_experts = n_shared_experts
        self.moe_shared_experts_intermediate_size = moe_shared_experts_intermediate_size
        self.enable_multimodal_shared_experts = enable_multimodal_shared_experts
        if multimodal_shared_expert_execution not in ("dense", "sparse"):
            raise ValueError(
                "multimodal_shared_expert_execution must be 'dense' or 'sparse', got "
                f"{multimodal_shared_expert_execution!r}."
            )
        self.multimodal_shared_expert_execution = multimodal_shared_expert_execution
        self.moe_router_enable_expert_bias = moe_router_enable_expert_bias
        self.moe_router_expert_bias_update_method = moe_router_expert_bias_update_method
        self.topk_method = topk_method
        self.moe_router_modality_aware_expert_bias = moe_router_modality_aware_expert_bias
        self.moe_router_token_level_modality = moe_router_token_level_modality
        self.moe_router_quantile_global_histogram = moe_router_quantile_global_histogram
        self.moe_router_quantile_histogram_bins = moe_router_quantile_histogram_bins
        self.moe_router_quantile_bias_ema = moe_router_quantile_bias_ema
        self.norm_topk_prob = norm_topk_prob
        if not math.isfinite(routed_scaling_factor) or routed_scaling_factor <= 0:
            raise ValueError(
                "routed_scaling_factor must be finite and greater than zero, got "
                f"{routed_scaling_factor!r}."
            )
        self.routed_scaling_factor = routed_scaling_factor
        self.moe_latent_size = moe_latent_size
        if moe_routed_expert_rmsnorm and moe_latent_size is None:
            raise ValueError(
                "moe_routed_expert_rmsnorm requires moe_latent_size because it "
                "normalizes the internal L-wide routed branch."
            )
        self.moe_routed_expert_rmsnorm = moe_routed_expert_rmsnorm
        if hidden_act not in ("swiglu", "situ"):
            raise ValueError(
                "hidden_act must be 'swiglu' or 'situ', got "
                f"{hidden_act!r}."
            )
        if hidden_act == "situ":
            for name, value in (
                ("activation_situ_beta", activation_situ_beta),
                (
                    "activation_situ_linear_beta",
                    activation_situ_linear_beta,
                ),
            ):
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(
                        f"{name} must be finite and greater than zero for SiTU-GLU."
                    )
        if self.ple_layer_ids:
            if not 0 <= self.ple_eos_token_id < self.vocab_size:
                raise ValueError(
                    "ple_eos_token_id must be in [0, vocab_size), got "
                    f"{self.ple_eos_token_id} for vocab_size={self.vocab_size}."
                )
            ngram_heads = (self.ple_ngram_size - 1) * self.ple_heads_per_ngram
            if self.ple_ngram_size < 2 or ngram_heads <= 0:
                raise ValueError("PLE requires ple_ngram_size >= 2 and positive head count.")
            if self.ple_embed_dim <= 0 or self.ple_embed_dim % ngram_heads:
                raise ValueError(
                    "ple_embed_dim must be divisible by "
                    "(ple_ngram_size - 1) * ple_heads_per_ngram."
                )
            if self.ple_fp8_storage:
                if (
                    self.ple_fp8_table_rows is not None
                    and self.ple_fp8_table_rows % self.ple_vocab_size_divisor
                ):
                    raise ValueError(
                        "ple_fp8_table_rows must be divisible by "
                        "ple_vocab_size_divisor when set."
                    )
                head_dim = self.ple_embed_dim // ngram_heads
                # Model-design guidance: keep the PLE/Engram head dimension a
                # power of two for new models so it can use SGLang's native
                # fused FP8 Engram gather directly. The current 32B-A4B design uses
                # head_dim=128 and therefore satisfies this fast-path constraint.
                if self.ple_fp8_block_size <= 0 or head_dim % self.ple_fp8_block_size:
                    raise ValueError(
                        "FP8 Engram requires a positive ple_fp8_block_size that "
                        f"divides the hash-head dimension: head_dim={head_dim}, "
                        f"block_size={self.ple_fp8_block_size}."
                    )
                if not hasattr(torch, "float8_e8m0fnu"):
                    raise RuntimeError(
                        "ple_fp8_storage requires a PyTorch build with "
                        "torch.float8_e8m0fnu support."
                    )
            invalid_layers = [
                layer_id
                for layer_id in self.ple_layer_ids
                if layer_id < 1
                or layer_id > self.num_hidden_layers
                or self.linear_attention_pattern[layer_id - 1] != 1
            ]
            if invalid_layers:
                raise ValueError(
                    "PLE layer IDs must identify one-indexed linear-attention layers, got "
                    f"{invalid_layers}."
                )

        # ``swiglu_limit`` is the DeepSeek inference-config spelling.  Keep
        # ``activation_func_clamp_value`` as the Megatron training spelling,
        # but accept either so converted checkpoints preserve the activation
        # semantics across HF and SGLang.
        if activation_func_clamp_value is None:
            clamp_value = swiglu_limit
        elif swiglu_limit is None:
            clamp_value = activation_func_clamp_value
        elif activation_func_clamp_value == swiglu_limit:
            clamp_value = activation_func_clamp_value
        else:
            raise ValueError(
                "activation_func_clamp_value and swiglu_limit must match when both are set."
            )

        # 通用
        if clamp_value is not None:
            if hidden_act != "swiglu":
                raise ValueError(
                    "activation_func_clamp_value requires hidden_act='swiglu', "
                    f"hidden_act, got {hidden_act!r}."
                )
            if (
                not math.isfinite(clamp_value)
                or clamp_value <= 0
            ):
                raise ValueError(
                    "activation_func_clamp_value must be finite and greater than zero."
                )
        if hidden_act == "situ" and clamp_value is not None:
            raise ValueError(
                "hidden_act='situ' cannot be combined with "
                "activation_func_clamp_value / swiglu_limit."
            )

        self.hidden_act = hidden_act
        self.activation_situ_beta = activation_situ_beta
        self.activation_situ_linear_beta = activation_situ_linear_beta
        # Write both names into save_pretrained() config.json.  This makes the
        # converted artifact self-describing for Megatron/HF and DeepSeek/SGLang
        # consumers while keeping an absent value completely behavior-neutral.
        self.activation_func_clamp_value = clamp_value
        self.swiglu_limit = clamp_value
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.rotary_percent = rotary_percent
        # Transformers 5.x no longer guarantees that an unknown ``use_cache``
        # entry left in ``**kwargs`` becomes an attribute on PretrainedConfig.
        # The custom generation forward reads ``self.config.use_cache`` when a
        # caller does not pass ``use_cache`` explicitly, so preserve it as an
        # explicit model configuration field.
        self.use_cache = use_cache

        # The formal 32B-A4B checkpoint has no MTP layers. Historical
        # checkpoint metadata may carry a stale MTP loss scale, but it has no
        # model or inference meaning when MTP is absent.
        if int(mtp_num_layers) != 0:
            raise ValueError(
                "UTU-VL-MoE-32B-A4B does not support MTP layers; "
                f"got mtp_num_layers={mtp_num_layers}."
            )
        self.mtp_num_layers = 0
        self.mtp_loss_scaling_factor = 0.3

        # MRoPE
        self.mrope_section = mrope_section if mrope_section is not None else [24, 20, 20]
        self.rope_parameters = dict(rope_parameters) if rope_parameters is not None else {}
        self.rope_parameters.setdefault("rope_type", "default")
        self.rope_parameters.setdefault("rope_theta", rope_theta)
        self.rope_parameters.setdefault("mrope_section", self.mrope_section)
        # MG vlm_patch/models/interleaved_mrope.py 使用 THW 交错布局。
        self.rope_parameters.setdefault("mrope_interleaved", True)

        # 多模态 token IDs
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id

        if vision_embedder_type not in ("native_embedder", "qwen3_vit"):
            raise ValueError(
                "vision_embedder_type must be 'native_embedder' or 'qwen3_vit', "
                f"got {vision_embedder_type!r}."
            )
        self.vision_embedder_type = vision_embedder_type
        self.native_embedder_patch_size = int(native_embedder_patch_size)
        self.native_embedder_pos_emb_size = int(native_embedder_pos_emb_size)
        self.native_embedder_init_std = float(native_embedder_init_std)
        self.native_embedder_position_encoding_type = str(
            native_embedder_position_encoding_type
        )
        self.native_embedder_use_fine_patch = bool(native_embedder_use_fine_patch)
        self.native_embedder_sub_dim = int(native_embedder_sub_dim)
        self.native_embedder_mm_embed_dim = (
            None
            if native_embedder_mm_embed_dim is None
            else int(native_embedder_mm_embed_dim)
        )
        self.native_embedder_conv_kernel_sizes = list(
            native_embedder_conv_kernel_sizes or [3, 5]
        )
        self.native_embedder_mlp_ratio = float(native_embedder_mlp_ratio)
        self.native_embedder_rope_theta = float(native_embedder_rope_theta)
        self.native_embedder_rms_norm_eps = float(native_embedder_rms_norm_eps)
        self.native_embedder_use_pre_conv = bool(native_embedder_use_pre_conv)
        self.native_embedder_pre_conv_kernel_size = int(
            native_embedder_pre_conv_kernel_size
        )
        self.native_embedder_use_coarse_pos_emb = bool(
            native_embedder_use_coarse_pos_emb
        )
        self.native_embedder_coarse_pos_emb_size = int(
            native_embedder_coarse_pos_emb_size
        )
        self.legacy_spatial_merge_size = int(legacy_spatial_merge_size)
        if self.vision_embedder_type == "native_embedder":
            if not self.native_embedder_use_fine_patch:
                raise ValueError(
                    "The formal native_embedder checkpoint requires "
                    "native_embedder_use_fine_patch=true."
                )
            if self.legacy_spatial_merge_size != 2:
                raise ValueError(
                    "The formal native_embedder processor contract requires "
                    "legacy_spatial_merge_size=2."
                )

        # Keep a Qwen3-VL-shaped compatibility config for shared processor/MRoPE
        # helpers. In native mode there is no Qwen ViT module or ViT weight.
        if vision_config is None:
            vision_config = {
                "depth": 27,
                "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152,
                "in_channels": 3,
                "initializer_range": 0.02,
                "intermediate_size": 4304,
                "model_type": "qwen3_vl_moe",
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": hidden_size,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                # The K3 QB submission explicitly disables DeepStack.  Keep
                # the code-level fallback aligned with config.json rather
                # than inheriting Qwen3-VL's [8, 16, 24] default.
                "deepstack_visual_indexes": [],
            }
        if isinstance(vision_config, dict):
            self.vision_config = Qwen3VLVisionConfig(**vision_config)
        elif isinstance(vision_config, Qwen3VLVisionConfig):
            self.vision_config = vision_config
        else:
            self.vision_config = Qwen3VLVisionConfig(**vision_config.to_dict())

        self.vision_config.out_hidden_size = hidden_size
        self.vision_config.spatial_merge_size = (
            1
            if self.vision_embedder_type == "native_embedder"
            else int(self.vision_config.spatial_merge_size)
        )
        if not hasattr(self.vision_config, "deepstack_visual_indexes"):
            self.vision_config.deepstack_visual_indexes = []

        super().__init__(
            ignore_keys_at_rope_validation={"mrope_section", "mrope_interleaved"},
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )

    def to_dict(self):
        output = super().to_dict()
        ignore_keys = output.get("ignore_keys_at_rope_validation")
        if isinstance(ignore_keys, set):
            output["ignore_keys_at_rope_validation"] = sorted(ignore_keys)
        output["vision_config"] = self.vision_config.to_dict()
        return output

    @property
    def text_config(self):
        """Compatibility alias for Qwen3-VL/vLLM helpers."""
        return self


__all__ = ["YoutuVLMoEConfig"]
