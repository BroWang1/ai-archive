# coding=utf-8
"""
UTU-VL MoE HuggingFace 模型实现

架构：由 config 决定规模的 UTU-VL MoE LLM（KDA + Gated MLA hybrid attention +
      sigmoid MoE + Quantile Balancing global top-k；VLM 保留 interleaved
      MRoPE position IDs，正式 MLA 默认 NoPE）+ encoder-free native visual
      embedder（历史 checkpoint 可显式选择 Qwen3-VL ViT）。默认 config 对齐当前验证模型；后续
      scaling up 只需调整 config / checkpoint，不需要改类名。
特性：no deepstack, no SWA, no sink attention, MTP=0
参考：
  - 项目内 Quantile Balancing router 实现
  - transformers.models.qwen3_vl（ViT + MRoPE + 多模态前向流程）
"""

import itertools
import inspect
import math
import hashlib
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import os

from einops import rearrange
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg

try:
    from transformers.utils.generic import check_model_inputs
except ImportError:
    def check_model_inputs(func):
        return func

try:
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from fla.ops.kda import chunk_kda, fused_recurrent_kda
    from fla.ops.utils.index import prepare_cu_seqlens_from_mask
    from fla.utils import tensor_cache
    _FLA_IMPORT_ERROR = None
except ImportError as exc:
    # Keep config-only tooling usable without CUDA/Triton/FLA.  Actual model
    # construction remains fail-fast below: the KDA path must use the same FLA
    # kernels as training and must not silently fall back to a different
    # implementation.
    FusedRMSNormGated = None
    ShortConvolution = None
    chunk_kda = None
    fused_recurrent_kda = None
    prepare_cu_seqlens_from_mask = None
    _FLA_IMPORT_ERROR = exc

    def tensor_cache(func):
        return func

from .configuration_youtu_vl_moe import YoutuVLMoEConfig
from .native_embedder import NativeVisualEmbedder
from .qb_router import select_quantile_topk

MODALITY_PAD = -1
MODALITY_TEXT = 0
MODALITY_VISION = 1
_SGLANG_MM_PAD_SHIFT = 1_000_000
_SGLANG_MM_PAD_MODULUS = 1 << 30


def _sglang_mm_pad_value(feature: torch.Tensor) -> int:
    """Match SGLang v0.5.20's CPU feature hash for PLE-only tokens."""

    snapshot = feature.detach().to("cpu").contiguous()
    hasher = hashlib.sha256()
    hasher.update(memoryview(snapshot.reshape(-1).view(torch.uint8).numpy()))
    feature_hash = int.from_bytes(hasher.digest()[:8], "big", signed=False)
    return _SGLANG_MM_PAD_SHIFT + feature_hash % _SGLANG_MM_PAD_MODULUS


def _replace_mm_placeholder_runs(
    input_ids: torch.Tensor,
    placeholder_token_id: int,
    pad_values: list[int],
) -> torch.Tensor:
    result = input_ids.clone()
    runs = []
    for row_idx, row in enumerate(result):
        mask = row.eq(int(placeholder_token_id))
        previous = torch.cat((torch.zeros(1, dtype=torch.bool, device=row.device), mask[:-1]))
        following = torch.cat((mask[1:], torch.zeros(1, dtype=torch.bool, device=row.device)))
        starts = torch.nonzero(mask & ~previous, as_tuple=False).flatten().tolist()
        ends = torch.nonzero(mask & ~following, as_tuple=False).flatten().tolist()
        runs.extend((row_idx, start, end) for start, end in zip(starts, ends))
    if len(runs) != len(pad_values):
        raise ValueError(
            "Multimodal placeholder/item mismatch for SGLang PLE tokens: "
            f"runs={len(runs)}, pad_values={len(pad_values)}, "
            f"token_id={placeholder_token_id}."
        )
    for (row_idx, start, end), value in zip(runs, pad_values):
        result[row_idx, start : end + 1] = int(value)
    return result


def _build_sglang_ple_input_ids(
    input_ids: torch.Tensor,
    *,
    image_token_id: int,
    pixel_values: Optional[torch.Tensor],
    image_grid_thw: Optional[torch.Tensor],
    video_token_id: Optional[int],
    pixel_values_videos: Optional[torch.Tensor],
    video_grid_thw: Optional[torch.Tensor],
    policy: str = "qwen_pad_value",
    eos_token_id: Optional[int] = None,
) -> torch.Tensor:
    if policy == "deepseek_boundary":
        if eos_token_id is None:
            raise ValueError("deepseek_boundary PLE tokens require eos_token_id")
        result = input_ids.clone()
        vision_mask = result.eq(int(image_token_id))
        if video_token_id is not None:
            vision_mask |= result.eq(int(video_token_id))
        return result.masked_fill(vision_mask, int(eos_token_id))
    if policy != "qwen_pad_value":
        raise ValueError(
            "PLE multimodal policy must be 'qwen_pad_value' or "
            f"'deepseek_boundary', got {policy!r}."
        )
    result = input_ids
    for token_id, features, grids, repeat_temporal in (
        (image_token_id, pixel_values, image_grid_thw, False),
        (video_token_id, pixel_values_videos, video_grid_thw, True),
    ):
        if features is None:
            continue
        if token_id is None or grids is None:
            raise ValueError("Multimodal PLE tokens require token ID and grid_thw metadata.")
        lengths = torch.as_tensor(grids, dtype=torch.long).prod(dim=-1).tolist()
        if sum(int(length) for length in lengths) != int(features.shape[0]):
            raise ValueError(
                "Multimodal feature rows do not match grid_thw for PLE hashing: "
                f"rows={features.shape[0]}, item_rows={lengths}."
            )
        values = []
        offset = 0
        for length in lengths:
            end = offset + int(length)
            values.append(_sglang_mm_pad_value(features[offset:end]))
            offset = end
        if repeat_temporal:
            temporal = torch.as_tensor(grids, dtype=torch.long)[:, 0].tolist()
            values = [
                value
                for value, frame_count in zip(values, temporal)
                for _ in range(int(frame_count))
            ]
        result = _replace_mm_placeholder_runs(result, int(token_id), values)
    return result


class BaseModelOutputWithDeepstackFeatures:
    """Compatibility wrapper for Qwen3-VL vision outputs."""

    def __init__(self, pooler_output=None, deepstack_features=None):
        self.pooler_output = pooler_output
        self.deepstack_features = deepstack_features


def _require_fla_kda() -> None:
    """Require the training-compatible FLA KDA runtime before model creation."""
    if _FLA_IMPORT_ERROR is not None:
        raise ImportError(
            "FLA is required for UTU-VL KDA inference. Install the "
            "training-validated package version, e.g. "
            "`pip install 'flash-linear-attention[cuda]==0.5.2'`; do not use "
            "an unconstrained upgrade."
        ) from _FLA_IMPORT_ERROR


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1, multi_latent_attention=False):
    """Applies Rotary Position Embedding to the query and key tensors.

    Removes the interleaving of cos and sin from GLM

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    if multi_latent_attention:
        # Megatron MLA applies a dedicated interleaving before RoPE:
        #   t = cat(t[..., 0::2], t[..., 1::2], dim=-1)
        # (rope_utils._apply_rotary_pos_emb_bshd with multi_latent_attention=True)
        # This reorders [d0,d1,d2,...] → [d0,d2,...,d1,d3,...] so that cos/sin
        # and rotate_half (non-interleaved) operate on the correctly paired dims.
        q = torch.cat((q[..., 0::2], q[..., 1::2]), dim=-1)
        k = torch.cat((k[..., 0::2], k[..., 1::2]), dim=-1)

    # Apply rotary embeddings on the first half or full tensor
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _call_create_causal_mask_compat(
        config,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        cache_position: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        position_ids: Optional[torch.Tensor],
):
    """Call the causal-mask helper across Transformers v4/v5 signatures."""
    kwargs = {
        "config": config,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }
    sig = inspect.signature(create_causal_mask)
    if "cache_position" in sig.parameters:
        kwargs["cache_position"] = cache_position
    if "inputs_embeds" in sig.parameters:
        kwargs["inputs_embeds"] = inputs_embeds
    else:
        kwargs["input_embeds"] = inputs_embeds
    return create_causal_mask(**kwargs)


def eager_attention_forward(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        scaling: float,
        dropout: float = 0.0,
        **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights.float(), dim=-1).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


# ──────────────────────────────────────────────────────────────────────────────
# RMSNorm
# ──────────────────────────────────────────────────────────────────────────────

@use_kernel_forward_from_hub("RMSNorm")
class YoutuVLRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class YoutuVLGRRMSNorm(nn.Module):
    """GatedResidual's zero-centered per-stream RMSNorm."""

    def __init__(self, hidden_size, eps=1e-6, group_size=None):
        super().__init__()
        if group_size is not None and hidden_size % group_size:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by group_size={group_size}."
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        if self.group_size is not None:
            hidden_states = hidden_states.unflatten(-1, (-1, self.group_size))
        hidden_states = hidden_states * torch.rsqrt(
            hidden_states.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        if self.group_size is not None:
            hidden_states = hidden_states.flatten(-2)
        return (hidden_states * (1.0 + self.weight.float())).to(input_dtype)


class YoutuVLGatedResidual(nn.Module):
    """Training-compatible multi-stream read/inject residual transport.

    The training GR ablation preserves the UTU KDA/MLA attention and QB MoE
    modules.  Only the residual path changes: hidden states carry
    ``hc_count`` streams packed in the final dimension, each sublayer reads a
    gated average, then writes its output back through per-stream gates.
    """

    def __init__(self, config: YoutuVLMoEConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.gr_stream_count
        self.hidden_size = config.hidden_size
        self.hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = YoutuVLGRRMSNorm(
            self.hc_hidden_size,
            eps=config.rms_norm_eps,
            group_size=self.hidden_size,
        )
        self.input_mix_weight_down = nn.Linear(
            self.hc_hidden_size, config.gr_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            config.gr_lowrank, self.hc_hidden_size, bias=False
        )
        self.block_inject_weight = (
            nn.Linear(self.hc_hidden_size, self.hc_count, bias=False)
            if use_combine
            else None
        )

    def forward(self, stream_states: torch.Tensor):
        if stream_states.shape[-1] != self.hc_hidden_size:
            raise ValueError(
                "GatedResidual input width mismatch: expected "
                f"{self.hc_hidden_size}, got {stream_states.shape[-1]}."
            )
        normalized = self.hc_norm(stream_states)
        read_logits = torch.sigmoid(
            self.input_mix_weight_up(
                F.silu(self.input_mix_weight_down(normalized) / self.hc_count)
            )
        ).unflatten(-1, (self.hc_count, self.hidden_size))
        normalized_streams = normalized.unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        mixed = (read_logits * normalized_streams).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        injection_weights = 2.0 * torch.sigmoid(
            self.block_inject_weight(normalized) / self.hc_count
        )
        return mixed, stream_states, injection_weights

    @staticmethod
    def combine(
        sublayer_output: torch.Tensor,
        stream_states: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        return stream_states + (
            sublayer_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        ).flatten(-2)


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PLE_PRIME = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    value = start
    for _ in range(count):
        value += 1
        while not _is_prime(value):
            value += 1
    return value


def _index_select_rows_int32_safe(
    tensor: torch.Tensor,
    flat_indices: torch.Tensor,
    *,
    max_indexable_elements: int = (1 << 31) - 1,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Gather rows without launching a CUDA kernel over a >2^31-element view.

    PyTorch's CUDA ``index_select`` can use 32-bit linear offsets when the
    selected source is a dense rank-2 tensor.  The 32B FP8 Engram weight has
    more than eight billion elements, so valid row IDs can still overflow that
    kernel's linear offset and trigger ``vectorized_gather_kernel`` asserts.

    Slice the source into row blocks whose element count is below the 32-bit
    limit, gather local row IDs, and scatter each result back to the original
    request order.  The scale table is smaller, but using the same helper keeps
    both paths correct for future wider/larger tables.
    """

    if tensor.ndim != 2:
        raise ValueError(
            f"row gather expects a rank-2 tensor, got shape={tuple(tensor.shape)}."
        )
    if max_indexable_elements <= 0:
        raise ValueError("max_indexable_elements must be positive.")

    flat_indices = flat_indices.reshape(-1).long().to(tensor.device)
    if flat_indices.numel():
        min_index = int(flat_indices.min().item())
        max_index = int(flat_indices.max().item())
        if min_index < 0 or max_index >= int(tensor.shape[0]):
            raise IndexError(
                "row gather index outside table bounds: "
                f"min={min_index}, max={max_index}, rows={tensor.shape[0]}."
            )
    if tensor.numel() <= max_indexable_elements:
        selected = tensor.index_select(0, flat_indices)
        return selected if output_dtype is None else selected.to(output_dtype)

    row_width = int(tensor.shape[1])
    rows_per_chunk = max(1, max_indexable_elements // max(row_width, 1))
    output = torch.empty(
        (flat_indices.numel(), row_width),
        dtype=tensor.dtype if output_dtype is None else output_dtype,
        device=tensor.device,
    )
    for row_start in range(0, int(tensor.shape[0]), rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, int(tensor.shape[0]))
        positions = torch.nonzero(
            (flat_indices >= row_start) & (flat_indices < row_end),
            as_tuple=False,
        ).flatten()
        if not positions.numel():
            continue
        local_indices = flat_indices.index_select(0, positions) - row_start
        selected = tensor.narrow(0, row_start, row_end - row_start).index_select(
            0, local_indices
        )
        if output_dtype is not None:
            selected = selected.to(output_dtype)
        output.index_copy_(0, positions, selected)
    return output


class YoutuVLBlockScaledFP8Embedding(nn.Module):
    """E4M3 embedding with one E8M0 scale per row and feature block."""

    def __init__(self, num_embeddings: int, embedding_dim: int, block_size: int) -> None:
        super().__init__()
        if block_size <= 0 or embedding_dim % block_size:
            raise ValueError(
                "FP8 Engram embedding width must be divisible by a positive "
                f"block size: width={embedding_dim}, block_size={block_size}."
            )
        if not hasattr(torch, "float8_e8m0fnu"):
            raise RuntimeError(
                "FP8 Engram requires a PyTorch build with torch.float8_e8m0fnu."
            )
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.block_size = int(block_size)
        self.num_blocks = self.embedding_dim // self.block_size
        self.register_parameter(
            "weight",
            nn.Parameter(
                torch.empty(
                    self.num_embeddings,
                    self.embedding_dim,
                    dtype=torch.float8_e4m3fn,
                ),
                requires_grad=False,
            ),
        )
        self.register_parameter(
            "scale",
            nn.Parameter(
                torch.empty(
                    self.num_embeddings,
                    self.num_blocks,
                    dtype=torch.float8_e8m0fnu,
                ),
                requires_grad=False,
            ),
        )

    @staticmethod
    def _move_fp8_parameter(
        parameter: nn.Parameter,
        target: torch.Tensor,
        dtype: torch.dtype,
    ) -> nn.Parameter:
        if parameter.is_meta and target.device.type != "meta":
            data = torch.empty(parameter.shape, device=target.device, dtype=dtype)
        else:
            data = parameter.to(device=target.device, dtype=dtype)
        return nn.Parameter(data, requires_grad=False)

    def _apply(self, fn, recurse: bool = True):
        # ``model.to(dtype=...)`` must not expand the multi-GiB table to BF16.
        weight = self._parameters.pop("weight")
        scale = self._parameters.pop("scale")
        try:
            result = super()._apply(fn, recurse=recurse)
        finally:
            weight_target = fn(weight.new_empty(0))
            scale_target = fn(scale.new_empty(0))
            self._parameters["weight"] = self._move_fp8_parameter(
                weight, weight_target, torch.float8_e4m3fn
            )
            self._parameters["scale"] = self._move_fp8_parameter(
                scale, scale_target, torch.float8_e8m0fnu
            )
        return result

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat_indices = indices.reshape(-1).long().to(self.weight.device)
        values = _index_select_rows_int32_safe(
            self.weight.detach(), flat_indices, output_dtype=torch.float32
        ).unflatten(-1, (self.num_blocks, self.block_size))
        scales = _index_select_rows_int32_safe(
            self.scale.detach(), flat_indices, output_dtype=torch.float32
        ).unsqueeze(-1)
        output = (values * scales).flatten(-2).to(torch.bfloat16)
        return output.reshape(*indices.shape, self.embedding_dim)


class YoutuVLNgramEmbedding(nn.Module):
    """Hashed N-gram lookup with an incremental per-layer token history."""

    def __init__(
        self, config: YoutuVLMoEConfig, layer_idx: int, ple_layer_index: int
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.ngram_size = int(config.ple_ngram_size)
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = int(config.ple_heads_per_ngram)
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.eos_token_id = int(config.ple_eos_token_id)
        self.head_dim = int(config.ple_embed_dim) // self.ngram_heads

        max_long = (1 << 63) - 1
        half_bound = max(1, (max_long // max(int(config.vocab_size), 1)) // 2)
        base_seed = int(config.ple_seed) + _PLE_PRIME * ple_layer_index
        multipliers = []
        for index in range(self.ngram_size):
            value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
            multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
        # Keep an immutable Python copy. ``from_pretrained(low_cpu_mem_usage)``
        # can construct non-persistent buffers under a meta-device context and
        # later materialize them without their constructor values. That turned
        # prime vocab divisors into zeros (or 0xffffffff-like garbage) only in
        # the full 32B load. These tiny constants are architecture metadata,
        # not checkpoint state, so rebuild them explicitly at hash time.
        self._layer_multiplier_values = tuple(int(value) for value in multipliers)
        self.register_buffer(
            "layer_multipliers", torch.tensor(multipliers, dtype=torch.long), persistent=False
        )

        vocab_sizes, offsets, total_vocab = [], [], 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            vocab_size = _find_nth_prime_after(
                int(config.ple_ngram_vocab_size_base) - 1, global_head_idx + 1
            )
            vocab_sizes.append(vocab_size)
            offsets.append(total_vocab)
            total_vocab += vocab_size
        self._ngram_head_vocab_size_values = tuple(int(value) for value in vocab_sizes)
        self._ngram_head_offset_values = tuple(int(value) for value in offsets)
        divisor = int(config.ple_vocab_size_divisor)
        logical_padded_vocab = ((total_vocab + divisor - 1) // divisor) * divisor
        padded_vocab = int(
            getattr(config, "ple_fp8_table_rows", 0) or logical_padded_vocab
        )
        if padded_vocab < logical_padded_vocab or padded_vocab % divisor:
            raise ValueError(
                "ple_fp8_table_rows must be a divisor-aligned physical row count "
                f">= logical PLE rows ({logical_padded_vocab}), got {padded_vocab}."
            )
        self.logical_num_embeddings = logical_padded_vocab
        self.register_buffer(
            "ngram_heads_vocab_sizes", torch.tensor(vocab_sizes, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "ngram_heads_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False
        )
        if bool(getattr(config, "ple_fp8_storage", False)):
            self.engram_embedding = YoutuVLBlockScaledFP8Embedding(
                padded_vocab,
                self.head_dim,
                int(config.ple_fp8_block_size),
            )
        else:
            self.engram_embedding = nn.Embedding(padded_vocab, self.head_dim)

    def _prefix(self, input_ids: torch.Tensor, cache: Optional[Cache]) -> torch.Tensor:
        batch_size = input_ids.shape[0]
        prefix = None
        if cache is not None and hasattr(cache, "ple_token_states"):
            prefix = cache.ple_token_states.get(self.layer_idx)
        if prefix is None or prefix.shape[0] != batch_size:
            prefix = input_ids.new_full((batch_size, self.context_len), self.eos_token_id)
        else:
            prefix = prefix.to(device=input_ids.device, dtype=torch.long)
        return prefix

    def _compute_ngram_ids(self, history: torch.Tensor, output_length: int) -> torch.Tensor:
        output_device = history.device
        # The full 32B FP8 Engram table has >2^31 elements. Under the high
        # memory pressure of a complete single-GPU HF load, CUDA integer hash
        # intermediates have produced the uint32 sentinel 0xffffffff even
        # though the same inputs compute correctly in isolation. This path is
        # tiny (one int64 stream and 16 hash heads), so use CPU integer
        # arithmetic for the oversized HF table and return only row IDs to
        # CUDA. PyTorch CPU/CUDA int64 overflow/remainder parity is regression
        # tested; SGLang keeps its native fused GPU PLE implementation.
        hash_on_cpu = (
            history.is_cuda
            and self.engram_embedding.weight.numel() > (1 << 31) - 1
        )
        if hash_on_cpu:
            history = history.detach().to("cpu")

        if (
            history.numel()
            and getattr(
                self.config, "ple_multimodal_policy", "qwen_pad_value"
            )
            == "deepseek_boundary"
        ):
            min_token = int(history.min().item())
            max_token = int(history.max().item())
            if min_token < 0 or max_token >= int(self.config.vocab_size):
                raise ValueError(
                    "PLE input token outside tokenizer vocabulary before hashing: "
                    f"min={min_token}, max={max_token}, "
                    f"vocab_size={self.config.vocab_size}."
                )

        batch_size, history_len = history.shape
        positions = torch.arange(history_len, device=history.device, dtype=torch.long)
        eos_positions = torch.where(history == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            (eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]), dim=1
        )
        segment_start = previous_eos + 1
        position_in_segment = positions.unsqueeze(0) - segment_start

        shifted = []
        for shift in range(self.ngram_size):
            source = positions - shift
            gathered = history.gather(
                dim=1, index=source.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
            )
            valid = (source.unsqueeze(0) >= 0) & (position_in_segment >= shift)
            shifted.append(torch.where(valid, gathered, history.new_full((), self.eos_token_id)))

        blocks = []
        multipliers = torch.tensor(
            self._layer_multiplier_values,
            dtype=torch.long,
            device=history.device,
        )
        vocab_sizes_all = torch.tensor(
            self._ngram_head_vocab_size_values,
            dtype=torch.long,
            device=history.device,
        )
        offsets_all = torch.tensor(
            self._ngram_head_offset_values,
            dtype=torch.long,
            device=history.device,
        )
        for ngram_size in range(2, self.ngram_size + 1):
            start = (ngram_size - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * multipliers[0]
            for position in range(1, ngram_size):
                mixed = torch.bitwise_xor(
                    mixed, shifted[position] * multipliers[position]
                )
            lookup_ids = torch.remainder(
                mixed.unsqueeze(-1), vocab_sizes_all[start:end].view(1, 1, -1)
            )
            blocks.append(lookup_ids + offsets_all[start:end].view(1, 1, -1))
        result = torch.cat(blocks, dim=-1)[:, -output_length:]
        if result.numel():
            min_row = int(result.min().item())
            max_row = int(result.max().item())
            if min_row < 0 or max_row >= self.logical_num_embeddings:
                raise IndexError(
                    "PLE hash row outside logical Engram table: "
                    f"min={min_row}, max={max_row}, "
                    f"logical_rows={self.logical_num_embeddings}."
                )
        return result.to(device=output_device)

    def _embed_ngram_ids(self, ngram_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        return self.engram_embedding(
            ngram_ids.to(self.engram_embedding.weight.device)
        ).to(device).flatten(-2)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Optional[Cache],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        prefix = self._prefix(input_ids, cache)
        tokens = input_ids.long()
        if valid_mask is None:
            valid_mask = torch.ones_like(tokens, dtype=torch.bool)
        else:
            if valid_mask.shape != tokens.shape:
                raise ValueError(
                    "PLE valid mask must match input_ids, got "
                    f"{tuple(valid_mask.shape)} vs {tuple(tokens.shape)}."
                )
            valid_mask = valid_mask.to(device=tokens.device, dtype=torch.bool)

        if bool(valid_mask.all()):
            history = torch.cat((prefix, tokens), dim=1)
            if cache is not None and hasattr(cache, "ple_token_states"):
                cache.ple_token_states[self.layer_idx] = history[
                    :, -self.context_len :
                ].detach()
            return self._embed_ngram_ids(
                self._compute_ngram_ids(history, tokens.shape[1]), tokens.device
            )

        # HF generation can batch left- or right-padded prompts. Compact each
        # row before hashing so padding is neither learned context nor cached
        # history, then scatter PLE features back to their physical positions.
        output = None
        next_context = prefix.clone()
        for row_idx in range(tokens.shape[0]):
            positions = torch.nonzero(valid_mask[row_idx], as_tuple=False).flatten()
            row_tokens = tokens[row_idx].index_select(0, positions)
            history = torch.cat((prefix[row_idx], row_tokens), dim=0).unsqueeze(0)
            next_context[row_idx] = history[0, -self.context_len :]
            if not positions.numel():
                continue
            row_output = self._embed_ngram_ids(
                self._compute_ngram_ids(history, row_tokens.numel()), tokens.device
            )[0]
            if output is None:
                output = row_output.new_zeros(
                    tokens.shape[0], tokens.shape[1], row_output.shape[-1]
                )
            output[row_idx].index_copy_(0, positions, row_output)
        if cache is not None and hasattr(cache, "ple_token_states"):
            cache.ple_token_states[self.layer_idx] = next_context.detach()
        if output is None:
            weight = self.engram_embedding.weight
            output_dtype = (
                torch.bfloat16
                if weight.dtype == torch.float8_e4m3fn
                else weight.dtype
            )
            output = torch.zeros(
                tokens.shape[0],
                tokens.shape[1],
                self.ngram_heads * self.head_dim,
                dtype=output_dtype,
                device=tokens.device,
            )
        return output


class YoutuVLNgramPLELayer(nn.Module):
    """N-gram positional feature injection for standard or GR hidden states."""

    def __init__(
        self, config: YoutuVLMoEConfig, layer_idx: int, ple_layer_index: int
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.stream_count = int(config.gr_stream_count) if config.gr_enabled else 1
        self.hidden_size = int(config.hidden_size)
        self.stream_hidden_size = self.stream_count * self.hidden_size
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.conv_dilation = int(config.ple_ngram_size)
        self.state_length = (self.conv_kernel_size - 1) * self.conv_dilation
        self.multimodal_policy = getattr(
            config, "ple_multimodal_policy", "qwen_pad_value"
        )
        self.ple_embedding = YoutuVLNgramEmbedding(config, layer_idx, ple_layer_index)
        self.key_proj = nn.Linear(int(config.ple_embed_dim), self.stream_hidden_size, bias=False)
        self.value_proj = nn.Linear(int(config.ple_embed_dim), self.hidden_size, bias=False)
        self.norm_key = YoutuVLGRRMSNorm(
            self.stream_hidden_size, eps=config.rms_norm_eps, group_size=self.hidden_size
        )
        self.norm_query = YoutuVLGRRMSNorm(
            self.stream_hidden_size, eps=config.rms_norm_eps, group_size=self.hidden_size
        )
        self.norm_conv = YoutuVLGRRMSNorm(
            self.stream_hidden_size, eps=config.rms_norm_eps, group_size=self.hidden_size
        )
        self.conv1d = nn.Conv1d(
            self.stream_hidden_size,
            self.stream_hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=self.stream_hidden_size,
            dilation=self.conv_dilation,
            bias=False,
        )

    def _short_conv(
        self,
        values: torch.Tensor,
        cache: Optional[Cache],
        valid_mask: Optional[torch.Tensor] = None,
        reset_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # values: [B, S, stream_hidden]
        batch_size, sequence_length, _ = values.shape
        conv_input = values.transpose(1, 2)
        state = None
        if cache is not None and hasattr(cache, "ple_conv_states"):
            state = cache.ple_conv_states.get(self.layer_idx)
        if state is None or state.shape[0] != batch_size:
            state = conv_input.new_zeros((batch_size, self.stream_hidden_size, self.state_length))
        else:
            state = state.to(device=conv_input.device, dtype=conv_input.dtype)
        if reset_mask is not None:
            if reset_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "PLE reset mask must match [batch, sequence], got "
                    f"{tuple(reset_mask.shape)} vs {(batch_size, sequence_length)}."
                )
            reset_mask = reset_mask.to(device=values.device, dtype=torch.bool)
            if valid_mask is None:
                valid_mask = torch.ones_like(reset_mask)
            output = values.new_zeros(values.shape)
            running_state = state
            weight = self.conv1d.weight.to(dtype=conv_input.dtype)
            for token_index in range(sequence_length):
                token_valid = valid_mask[:, token_index]
                token_reset = reset_mask[:, token_index] & token_valid
                current = conv_input[:, :, token_index : token_index + 1]
                full = torch.cat((running_state, current), dim=-1)
                token_output = F.silu(
                    F.conv1d(
                        full,
                        weight,
                        bias=None,
                        dilation=self.conv_dilation,
                        groups=self.stream_hidden_size,
                    )
                ).transpose(1, 2)
                emit = token_valid & ~token_reset
                output[:, token_index : token_index + 1] = (
                    token_output * emit[:, None, None].to(dtype=token_output.dtype)
                )
                shifted_state = full[:, :, -self.state_length :]
                running_state = torch.where(
                    token_reset[:, None, None],
                    torch.zeros_like(shifted_state),
                    torch.where(
                        token_valid[:, None, None], shifted_state, running_state
                    ),
                )
            if cache is not None and hasattr(cache, "ple_conv_states"):
                cache.ple_conv_states[self.layer_idx] = running_state.detach()
            return output
        if valid_mask is not None and not bool(valid_mask.all()):
            output = values.new_zeros(values.shape)
            next_state = state.clone()
            for row_idx in range(batch_size):
                positions = torch.nonzero(
                    valid_mask[row_idx], as_tuple=False
                ).flatten()
                if not positions.numel():
                    continue
                row_input = conv_input[row_idx : row_idx + 1].index_select(
                    2, positions
                )
                full = torch.cat((state[row_idx : row_idx + 1], row_input), dim=-1)
                row_output = F.silu(
                    F.conv1d(
                        full,
                        self.conv1d.weight.to(dtype=conv_input.dtype),
                        bias=None,
                        dilation=self.conv_dilation,
                        groups=self.stream_hidden_size,
                    )
                ).transpose(1, 2)
                output[row_idx].index_copy_(0, positions, row_output[0])
                next_state[row_idx] = full[0, :, -self.state_length :]
            if cache is not None and hasattr(cache, "ple_conv_states"):
                cache.ple_conv_states[self.layer_idx] = next_state.detach()
            return output
        full = torch.cat((state, conv_input), dim=-1)
        output = F.silu(
            F.conv1d(
                full,
                self.conv1d.weight.to(dtype=conv_input.dtype),
                bias=None,
                dilation=self.conv_dilation,
                groups=self.stream_hidden_size,
            )
        ).transpose(1, 2)
        if cache is not None and hasattr(cache, "ple_conv_states"):
            cache.ple_conv_states[self.layer_idx] = full[:, :, -self.state_length :].detach()
        return output[:, -sequence_length:, :]

    def forward(
        self,
        stream_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache: Optional[Cache],
        attention_mask: Optional[torch.Tensor] = None,
        modality_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if stream_states.shape[-1] != self.stream_hidden_size:
            raise ValueError(
                "PLE stream width mismatch: expected "
                f"{self.stream_hidden_size}, got {stream_states.shape[-1]}."
            )
        valid_mask = None
        if attention_mask is not None and attention_mask.ndim == 2:
            if (
                attention_mask.shape[0] != input_ids.shape[0]
                or attention_mask.shape[1] < input_ids.shape[1]
            ):
                raise ValueError(
                    "PLE attention mask must cover input_ids, got "
                    f"{tuple(attention_mask.shape)} vs {tuple(input_ids.shape)}."
                )
            valid_mask = attention_mask[:, -input_ids.shape[1] :].to(
                device=input_ids.device, dtype=torch.bool
            )
        vision_mask = None
        if self.multimodal_policy == "deepseek_boundary":
            if modality_id is None:
                raise RuntimeError(
                    "PLE deepseek_boundary policy requires token-level modality_id."
                )
            if modality_id.shape[-1] < input_ids.shape[1]:
                raise ValueError(
                    "PLE modality_id must cover input_ids, got "
                    f"{tuple(modality_id.shape)} vs {tuple(input_ids.shape)}."
                )
            vision_mask = modality_id[:, -input_ids.shape[1] :].to(
                device=input_ids.device
            ).eq(MODALITY_VISION)
            input_ids = input_ids.masked_fill(
                vision_mask, self.ple_embedding.eos_token_id
            )
        embeddings = self.ple_embedding(input_ids, cache, valid_mask)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(
            -1, (self.stream_count, self.hidden_size)
        )
        query = self.norm_query(stream_states).unflatten(
            -1, (self.stream_count, self.hidden_size)
        )
        value = self.value_proj(embeddings)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        if vision_mask is not None:
            gated = gated * (~vision_mask).unsqueeze(-1).to(dtype=gated.dtype)
        conv_output = self._short_conv(
            self.norm_conv(gated), cache, valid_mask, reset_mask=vision_mask
        )
        output = gated + conv_output
        if valid_mask is not None:
            output = output * valid_mask.unsqueeze(-1).to(dtype=output.dtype)
        return output


# ──────────────────────────────────────────────────────────────────────────────
# MRoPE 旋转位置编码（与 MG InterleavedMultimodalRotaryEmbedding 完全一致）
# ──────────────────────────────────────────────────────────────────────────────

class YoutuVLRotaryEmbedding(nn.Module):
    """
    Interleaved Multimodal RoPE（支持 rotary_percent 部分旋转）。
    mrope_section 使用训练配置的 full-channel 约定控制 THW 交错切片
    （[THWTHW...TT]）。切片会自然截断到 rotary_dim//2 个频率对；因此
    section 总和不要求等于频率对数量，例如正式 32B 配置为 [24,20,20]，
    rotary_dim=64。
    与 MG vlm_patch/models/interleaved_mrope.py::InterleavedMultimodalRotaryEmbedding
    逐元素一致（MG 训练用交错布局，非 transformers 官方 Qwen3-VL 的交错也非 Qwen2-VL 的块布局——
    此处与 MG 的 InterleavedMultimodalRotaryEmbedding 完全对齐）。
    """

    def __init__(self, config: YoutuVLMoEConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.mrope_section = config.mrope_section
        # Align to Megatron MLA MRoPE: InterleavedMultimodalRotaryEmbedding is
        # constructed with kv_channels=qk_pos_emb_head_dim and rotary_percent=1.0
        # (multi_latent_attention.py line 173-174).  The generic --rotary-percent
        # flag only applies to non-MLA rope.  Using head_dim*rotary_percent happens
        # to produce the same numeric dim (128*0.5=64 == 64*1.0=64), but the inv_freq
        # divisor must be qk_rope_head_dim (=64), not head_dim (=128), otherwise the
        # frequency spectrum is wrong.
        self.rotary_dim = config.qk_rope_head_dim

        inv_freq = 1.0 / (
                self.rope_theta
                ** (
                        torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
                        / self.rotary_dim
                )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _recompute_inv_freq(self, device=None):
        inv_freq = 1.0 / (
                self.rope_theta
                ** (
                        torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device=device)
                        / self.rotary_dim
                )
        )
        self.inv_freq = inv_freq

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        if self.inv_freq.abs().max() == 0:
            self._recompute_inv_freq(device=x.device)

        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        inv_freq_expanded = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()

        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self._apply_interleaved_mrope(freqs, self.mrope_section)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def _apply_interleaved_mrope(freqs: torch.Tensor, mrope_section: list) -> torch.Tensor:
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THWTHWTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        freqs_t = freqs[0].clone()
        for dim_idx, offset in enumerate((1, 2), start=1):
            length = mrope_section[dim_idx] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim_idx, ..., idx]
        return freqs_t


# ──────────────────────────────────────────────────────────────────────────────
# MoE 组件（sigmoid weighting + Quantile Balancing global top-k + shared experts）
# ──────────────────────────────────────────────────────────────────────────────


def _situ_and_mul(x: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    """Kimi K3 SiTU-GLU on packed ``[gate, up]`` activations."""
    gate, linear = x.float().chunk(2, dim=-1)
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    linear = linear_beta * torch.tanh(linear / linear_beta)
    return (gate * linear).to(dtype=x.dtype)


class YoutuVLMLP(nn.Module):
    def __init__(
        self,
        config: YoutuVLMoEConfig,
        hidden_size=None,
        intermediate_size=None,
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.uses_situ_activation = config.hidden_act == "situ"
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = None if self.uses_situ_activation else F.silu
        self.activation_func_clamp_value = getattr(config, "activation_func_clamp_value", None)
        if self.activation_func_clamp_value is None:
            # ``swiglu_limit`` is the DeepSeek inference-config alias. The
            # local UTU config normally normalizes both names, but retaining
            # this fallback makes remote-code loading robust for an alias-only
            # exported config as well.
            self.activation_func_clamp_value = getattr(config, "swiglu_limit", None)

    def forward(self, x):
        gate = self.gate_proj(x)
        linear = self.up_proj(x)
        if self.uses_situ_activation:
            hidden_states = _situ_and_mul(
                torch.cat((gate, linear), dim=-1),
                float(self.config.activation_situ_beta),
                float(self.config.activation_situ_linear_beta),
            )
        elif self.activation_func_clamp_value is None:
            hidden_states = self.act_fn(gate) * linear
        else:
            clamp_value = self.activation_func_clamp_value
            hidden_states = (
                F.silu(gate.float().clamp(max=clamp_value))
                * linear.float().clamp(min=-clamp_value, max=clamp_value)
            ).to(gate.dtype)
        return self.down_proj(hidden_states)


class YoutuVLTopkRouter(nn.Module):
    """Sigmoid-score-domain Quantile Balancing router with global Top-K selection."""

    def __init__(self, config: YoutuVLMoEConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob

        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, config.hidden_size)))
        bias_shape = (
            (2, self.n_routed_experts)
            if getattr(config, "moe_router_modality_aware_expert_bias", False)
            else (self.n_routed_experts,)
        )
        self.register_buffer(
            "qb_beta",
            torch.zeros(bias_shape, dtype=torch.float32),
        )

    def _apply(self, fn):
        super()._apply(fn)
        # ``qb_beta`` is a persistent Megatron router state, not a model
        # compute dtype tensor. Keep it in fp32 after ``model.to(bfloat16)``.
        if self.qb_beta.dtype != torch.float32:
            self.qb_beta.data = self.qb_beta.data.float()
        return self

    def forward(
            self,
            hidden_states: torch.Tensor,
            qb_route_group: Optional[torch.Tensor] = None,
    ):
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        router_logits = F.linear(hidden_states.float(), self.weight.float())
        scores = router_logits.sigmoid()
        # K3 QB selection is in sigmoid-score space plus the persistent bias.
        # ``scores`` remains unbiased and is used for selected-expert weights.
        topk_indices = select_quantile_topk(
            scores,
            self.qb_beta,
            self.top_k,
            route_group_mask=qb_route_group,
        )
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class YoutuVLMultiModalSharedExperts(nn.Module):
    """Dual shared experts selected by token modality.

    This mirrors ``vlm_patch.models.multimodal_shared_experts.MultiModalSharedExperts``:
    ordinary text tokens select the ``text`` branch, image/video placeholder tokens
    select the ``vision`` branch, and padding tokens select zero shared output.
    Routed experts remain fully shared.
    """

    def __init__(self, config: YoutuVLMoEConfig):
        super().__init__()
        intermediate_size = config.moe_shared_experts_intermediate_size
        self.text = YoutuVLMLP(
            config,
            intermediate_size=intermediate_size,
        )
        self.vision = YoutuVLMLP(
            config,
            intermediate_size=intermediate_size,
        )

    def forward(self, hidden_states: torch.Tensor, modality_id: Optional[torch.Tensor]) -> torch.Tensor:
        if modality_id is None:
            # Generation decode steps and text-only callers are all-text unless
            # a caller explicitly provides placeholder-aligned modality ids.
            modality_id = torch.full(
                hidden_states.shape[:2],
                MODALITY_TEXT,
                dtype=torch.int8,
                device=hidden_states.device,
            )
        if modality_id.shape != hidden_states.shape[:2]:
            raise ValueError(
                "modality_id must align with hidden_states [batch, seq], got "
                f"{tuple(modality_id.shape)} vs {tuple(hidden_states.shape[:2])}"
            )
        modality_id = modality_id.to(device=hidden_states.device)
        text_out = self.text(hidden_states)
        vision_out = self.vision(hidden_states)
        text_mask = (modality_id == MODALITY_TEXT).unsqueeze(-1).to(dtype=text_out.dtype)
        vision_mask = (modality_id == MODALITY_VISION).unsqueeze(-1).to(dtype=vision_out.dtype)
        return text_out * text_mask + vision_out * vision_mask


class YoutuVLMoE(nn.Module):
    """Sigmoid routing MoE + shared experts, with optional routed-expert Latent MoE.

    When ``enable_multimodal_shared_experts`` is true (the MMOE resume config),
    the shared path is split into text/vision branches and selected by token id.
    Routed experts optionally operate in a latent subspace:
    hidden -> optional fc1_latent_proj -> experts -> optional routed RMSNorm
    -> optional fc2_latent_proj. Router and shared-expert branches remain at
    the full hidden size.
    """

    def __init__(self, config: YoutuVLMoEConfig):
        super().__init__()
        self.moe_latent_size = getattr(config, "moe_latent_size", None)
        expert_hidden_size = self.moe_latent_size or config.hidden_size
        self.fc1_latent_proj = None
        self.fc2_latent_proj = None
        self.routed_expert_rmsnorm = None
        if self.moe_latent_size:
            self.fc1_latent_proj = nn.Linear(
                config.hidden_size, self.moe_latent_size, bias=False
            )
            self.fc2_latent_proj = nn.Linear(
                self.moe_latent_size, config.hidden_size, bias=False
            )
        if self.moe_latent_size and getattr(config, "moe_routed_expert_rmsnorm", False):
            self.routed_expert_rmsnorm = YoutuVLRMSNorm(
                expert_hidden_size, eps=config.rms_norm_eps
            )
        self.experts = nn.ModuleList([
            YoutuVLMLP(
                config,
                hidden_size=expert_hidden_size,
                intermediate_size=config.moe_intermediate_size,
            )
            for _ in range(config.n_routed_experts)
        ])
        self.gate = YoutuVLTopkRouter(config)
        if config.n_shared_experts is not None and config.n_shared_experts > 0:
            if getattr(config, "enable_multimodal_shared_experts", False):
                self.shared_experts = YoutuVLMultiModalSharedExperts(config)
            else:
                self.shared_experts = YoutuVLMLP(
                    config,
                    intermediate_size=config.moe_shared_experts_intermediate_size,
                )
        else:
            self.shared_experts = None

    def forward(
            self,
            hidden_states: torch.Tensor,
            modality_id: Optional[torch.Tensor] = None,
            qb_route_group: Optional[torch.Tensor] = None,
    ):
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.gate(
            hidden_states, qb_route_group=qb_route_group
        )
        hidden_states_flat = hidden_states.view(-1, hidden_states.shape[-1])
        expert_input = hidden_states_flat
        if self.fc1_latent_proj is not None:
            expert_input = self.fc1_latent_proj(hidden_states_flat)

        final_hidden_states = torch.zeros(
            expert_input.shape[0],
            expert_input.shape[-1],
            dtype=topk_weights.dtype,
            device=expert_input.device,
        )
        topk = topk_indices.shape[1]
        flat_expert_indices = topk_indices.reshape(-1)
        sorted_route_indices = flat_expert_indices.argsort(stable=True)
        tokens_per_expert = torch.bincount(
            flat_expert_indices, minlength=len(self.experts)
        )

        start_idx = 0
        for expert_idx, num_tokens in enumerate(tokens_per_expert.tolist()):
            end_idx = start_idx + num_tokens
            if num_tokens:
                route_indices = sorted_route_indices[start_idx:end_idx]
                token_indices = torch.div(route_indices, topk, rounding_mode="floor")
                weight_indices = route_indices.remainder(topk)
                expert_output = self.experts[expert_idx](expert_input[token_indices])
                expert_weights = topk_weights[token_indices, weight_indices]
                final_hidden_states.index_add_(
                    0, token_indices, expert_output * expert_weights.unsqueeze(-1)
                )
            start_idx = end_idx

        if self.routed_expert_rmsnorm is not None:
            final_hidden_states = self.routed_expert_rmsnorm(final_hidden_states)
        if self.fc2_latent_proj is not None:
            # Routing weights and their accumulation intentionally stay in
            # fp32.  Cast only at the latent output projection boundary so
            # the activation matches its loaded parameter dtype (e.g. bf16).
            final_hidden_states = self.fc2_latent_proj(
                final_hidden_states.to(dtype=self.fc2_latent_proj.weight.dtype)
            )

        final_hidden_states = final_hidden_states.view(*orig_shape).to(hidden_states.dtype)
        if self.shared_experts is not None:
            if isinstance(self.shared_experts, YoutuVLMultiModalSharedExperts):
                final_hidden_states = final_hidden_states + self.shared_experts(residuals, modality_id)
            else:
                final_hidden_states = final_hidden_states + self.shared_experts(residuals)
        return final_hidden_states


# ──────────────────────────────────────────────────────────────────────────────
# Attention（KDA + Gated MLA hybrid, no SWA, no sink）
# ──────────────────────────────────────────────────────────────────────────────


def _is_kda_layer(config: YoutuVLMoEConfig, layer_idx: int) -> bool:
    return config.linear_attention_pattern[layer_idx] == 1


@tensor_cache
def get_unpad_data(attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    cu_seqlens = prepare_cu_seqlens_from_mask(attention_mask)
    return indices, cu_seqlens


def pad_input(
        hidden_states: torch.Tensor,
        indices: torch.LongTensor,
        batch_size: int,
        seq_len: int,
) -> torch.Tensor:
    out = hidden_states.new_zeros((batch_size * seq_len, *hidden_states.shape[1:]))
    out[indices] = hidden_states
    return out.view(batch_size, seq_len, *hidden_states.shape[1:])


class YoutuVLDynamicCache(DynamicCache):
    """Dynamic cache for mixed KDA/MLA inference.

    KDA layers maintain a convolution state and recurrent KDA state; MLA layers
    use ordinary key/value caches.  This mirrors Kimi's cache shape contract
    while preserving UTU-VL's Megatron-trained KDA parameterization.

    Inherits from ``Cache`` so that ``isinstance(past_key_values, Cache)``
    checks inside transformers (masking_utils, GenerationMixin, etc.) pass.
    The internal storage uses flat per-layer lists rather than the layered
    ``CacheLayerMixin`` structure, so ``__init__`` does **not** call
    ``super().__init__``; all duck-typed methods HF relies on
    (``get_seq_length``, ``get_mask_sizes``, ``reorder_cache``, ``__len__``,
    ``is_sliding``, ``has_previous_state``) are overridden below.
    """

    is_compileable = False

    def __init__(self, config: YoutuVLMoEConfig):
        super().__init__()
        # Intentionally skip Cache.__init__: the base class expects a list of
        # CacheLayerMixin layers or a layer_class_to_replicate, but this hybrid
        # cache stores KDA conv/recurrent states and MLA KV entries in flat
        # parallel lists indexed by layer_idx.
        self.config = config
        self.layer_types = [
            "linear_attention" if _is_kda_layer(config, i) else "full_attention"
            for i in range(config.num_hidden_layers)
        ]
        self.transformer_layers = [
            i for i, layer_type in enumerate(self.layer_types) if layer_type == "full_attention"
        ]
        linear_layers = [
            i for i, layer_type in enumerate(self.layer_types) if layer_type == "linear_attention"
        ]
        self.last_linear_layer = linear_layers[-1] if linear_layers else -1
        self.conv_states = [None for _ in range(config.num_hidden_layers)]
        self.recurrent_states = [None for _ in range(config.num_hidden_layers)]
        self.key_cache = [None for _ in range(config.num_hidden_layers)]
        self.value_cache = [None for _ in range(config.num_hidden_layers)]
        # DSA indexer keys, kept separately from the MLA KV: one MQA head of
        # index_head_dim per token. Stays all-None for a dense-MLA checkpoint.
        self.index_key_cache = [None for _ in range(config.num_hidden_layers)]
        self.ple_conv_states = {}
        self.ple_token_states = {}

    def update_index_key(self, index_key: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Append this step's indexer keys and return the full history.

        index_key: ``[B, 1, T, index_head_dim]``.
        """
        if self.index_key_cache[layer_idx] is None:
            self.index_key_cache[layer_idx] = index_key
        else:
            self.index_key_cache[layer_idx] = torch.cat(
                [self.index_key_cache[layer_idx], index_key], dim=2
            )
        return self.index_key_cache[layer_idx]

    def __len__(self):
        return len(self.layer_types)

    def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            cache_kwargs: Optional[dict] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # cache_kwargs is accepted for compatibility with HF Cache.update callers;
        # MLA does not need the RoPE/cache_position metadata here.
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=2
            )
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def reorder_cache(self, beam_idx: torch.LongTensor):
        for layer_idx in range(len(self.key_cache)):
            if self.key_cache[layer_idx] is not None:
                device = self.key_cache[layer_idx].device
                beam_idx_device = beam_idx.to(device)
                self.key_cache[layer_idx] = self.key_cache[layer_idx].index_select(0, beam_idx_device)
                self.value_cache[layer_idx] = self.value_cache[layer_idx].index_select(0, beam_idx_device)
            if self.index_key_cache[layer_idx] is not None:
                beam_idx_device = beam_idx.to(self.index_key_cache[layer_idx].device)
                self.index_key_cache[layer_idx] = self.index_key_cache[layer_idx].index_select(
                    0, beam_idx_device
                )
            if self.conv_states[layer_idx] is not None:
                device = self.conv_states[layer_idx].device
                beam_idx_device = beam_idx.to(device)
                self.conv_states[layer_idx] = self.conv_states[layer_idx].index_select(0, beam_idx_device)
            if self.recurrent_states[layer_idx] is not None:
                device = self.recurrent_states[layer_idx].device
                beam_idx_device = beam_idx.to(device)
                self.recurrent_states[layer_idx] = self.recurrent_states[layer_idx].index_select(
                    0, beam_idx_device
                )
        for storage in (self.ple_conv_states, self.ple_token_states):
            for layer_idx, value in list(storage.items()):
                storage[layer_idx] = value.index_select(0, beam_idx.to(value.device))

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # take any layer that contains cache and not empty tensor
        if layer_idx not in self.transformer_layers:
            layer_idx = self.transformer_layers[0]

        if len(self.key_cache) <= layer_idx or self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        """Return v5 Cache mask sizes for a query of ``query_length`` tokens."""
        past_seen_tokens = self.get_seq_length(layer_idx)
        kv_length = query_length + past_seen_tokens
        return kv_length, 0

    @property
    def has_previous_state(self):
        """We have a previous state if the last linear (conv) layer was already updated."""
        if self.last_linear_layer == -1:
            return False
        return self.conv_states[self.last_linear_layer] is not None


class YoutuVLIndexer(nn.Module):
    """DSA lightning indexer (DeepSeek-V3.2 layout, bf16, no Hadamard rotation).

    Each indexer head is stored rope-first (``[rope, nope]``), matching V3.2 /
    SGLang.  Megatron trains it nope-first; the converter permutes ``wq_b``,
    ``wk`` and ``k_norm`` rows accordingly, which leaves the scores unchanged.
    Under ``mla_rope_type="nope"`` there are no rotary channels at all, so
    ``rope_dim`` is 0, the permutation is the identity, and the split below is
    skipped — matching MCore's ``DSALightningIndexer`` (dsa_mla.py).

    ``score[t, s] = sum_h w[t, h] * relu(q[t, h] . k[s])`` with
    ``w = weights_proj(x) * n_heads**-0.5 * head_dim**-0.5``.
    """

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = 0 if config.mla_rope_type == "nope" else config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.weight_scale = self.n_heads ** -0.5 * self.head_dim ** -0.5
        if self.head_dim < self.rope_dim:
            raise ValueError("index_head_dim must cover qk_rope_head_dim.")

        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=config.rms_norm_eps)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)

    def forward(self, hidden_states: torch.Tensor, q_latent: torch.Tensor, cos, sin):
        """hidden_states: [B, T, H]; q_latent: normalized q latent [B, T, q_lora_rank].

        Returns q [B, n_heads, T, D], k [B, 1, T, D] and fp32 head weights [B, T, n_heads].
        """
        batch_size, seq_len, _ = hidden_states.shape
        q = self.wq_b(q_latent).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.wk(hidden_states)).view(batch_size, 1, seq_len, self.head_dim)
        if self.rope_dim:
            q_rot, q_pass = torch.split(q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
            k_rot, k_pass = torch.split(k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
            q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin, multi_latent_attention=True)
            q = torch.cat((q_rot, q_pass), dim=-1)
            k = torch.cat((k_rot, k_pass), dim=-1)
        weights = self.weights_proj(hidden_states).float() * self.weight_scale
        return q, k, weights

    def scores(self, q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, head_chunk: int = 8):
        """q [B, H, R, D], k [B, 1, S, D], weights [B, R, H] -> fp32 logits [B, R, S]."""
        batch_size, n_heads, rows, _ = q.shape
        logits = torch.zeros(
            (batch_size, rows, k.shape[-2]), dtype=torch.float32, device=q.device
        )
        k_t = k.float().transpose(-1, -2)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        # bf16 operands are exact in TF32, matching the fp32-accumulating training kernel.
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            for h0 in range(0, n_heads, head_chunk):
                h1 = min(h0 + head_chunk, n_heads)
                act = torch.matmul(q[:, h0:h1].float(), k_t).relu_()
                logits += (act * weights[:, :, h0:h1].transpose(1, 2).unsqueeze(-1)).sum(1)
                del act
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return logits


class YoutuVLMLAAttention(nn.Module):
    """Megatron MLA-compatible attention.

    Non-KDA layers in the training script use ``--multi-latent-attention`` with
    q-lora rank 512, kv-lora rank 512, qk/nope dim 128, RoPE dim 64, v dim 128,
    plus a head-wise output gate.  Parameter names intentionally match the
    generic Megatron MLA synchronizer: q_a/q_b/kv_a/kv_b/o_proj/g_proj.
    """

    def __init__(self, config: YoutuVLMoEConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank

        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.mla_rope_type = getattr(config, "mla_rope_type", "nope")
        self.scaling = self.q_head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        if self.q_lora_rank is not None:
            self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
            self.q_a_layernorm = YoutuVLRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank,
                self.num_heads * self.q_head_dim,
                bias=False
            )
        else:
            self.q_proj = nn.Linear(
                self.hidden_size, self.num_heads * self.q_head_dim, bias=False
            )

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = YoutuVLRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )

        self.mla_output_gate_type = getattr(config, "mla_output_gate_type", "head_wise")
        if getattr(config, "attention_output_gate", False):
            if self.mla_output_gate_type == "channel_wise":
                self.g_proj = nn.Linear(
                    self.hidden_size, self.num_heads * self.v_head_dim, bias=False
                )
            elif self.mla_output_gate_type == "head_wise":
                self.g_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
            else:
                raise ValueError(
                    f"Unsupported mla_output_gate_type={self.mla_output_gate_type!r}; "
                    "expected 'head_wise' or 'channel_wise'."
                )
        else:
            self.g_proj = None
        self.attn_implementation = getattr(
            config, "mla_attn_implementation", getattr(config, "_attn_implementation", "eager")
        )

        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)

        if getattr(config, "index_topk", None) is not None:
            if self.q_lora_rank is None:
                raise ValueError("The DSA indexer reads the q latent and requires q_lora_rank.")
            self.indexer = YoutuVLIndexer(config)
        else:
            self.indexer = None

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple,
            attention_mask: Optional[torch.Tensor],
            past_key_values: Optional[Cache] = None,
            cache_position: Optional[torch.LongTensor] = None,
            **kwargs,
    ):
        batch_size, seq_len, _ = hidden_states.shape
        query_shape = (batch_size, seq_len, -1, self.q_head_dim)
        key_shape = (batch_size, seq_len, -1, self.qk_nope_head_dim + self.v_head_dim)

        q_latent = None
        if self.q_lora_rank is not None:
            # Kept as a local: the DSA indexer reads this same latent.
            q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
            q_states = self.q_b_proj(q_latent)
        else:
            q_states = self.q_proj(hidden_states)
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_b_proj(self.kv_a_layernorm(k_pass)).view(key_shape).transpose(1, 2)
        k_pass, value_states = torch.split(k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot = k_rot.view(batch_size, 1, seq_len, self.qk_rope_head_dim)

        if self.mla_rope_type == "mrope":
            cos, sin = position_embeddings
            q_rot, k_rot = apply_rotary_pos_emb(
                q_rot, k_rot, cos, sin, multi_latent_attention=True
            )
        elif self.mla_rope_type == "nope":
            # Match MCore's _NoopRotaryEmbedding: retain the learned
            # qk_rope_head_dim channels but apply no positional rotation.
            cos = sin = None
        else:
            raise ValueError(
                f"Unsupported mla_rope_type={self.mla_rope_type!r}; "
                "expected 'mrope' or 'nope'."
            )
        # k_rot is MQA (1 head) but k_pass has num_heads.  Expand k_rot to
        # match num_heads before concatenation, matching Megatron MLA
        # (multi_latent_attention.py: k_pos_emb.expand(..., num_heads, ...)).
        k_rot = k_rot.expand(batch_size, self.num_heads, seq_len, self.qk_rope_head_dim)
        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)

        if past_key_values is not None:
            cache_kwargs = {"cache_position": cache_position}
            if cos is not None:
                cache_kwargs.update({"sin": sin, "cos": cos})
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        if self.indexer is not None:
            index_q, index_k, index_w = self.indexer(hidden_states, q_latent, cos, sin)
            if past_key_values is not None:
                if not hasattr(past_key_values, "update_index_key"):
                    raise TypeError("DSA inference requires YoutuVLDynamicCache.")
                index_k = past_key_values.update_index_key(index_k, self.layer_idx)
            if key_states.shape[-2] > self.indexer.index_topk:
                attn_output = self._dsa_sparse_attention(
                    query_states, key_states, value_states, index_q, index_k, index_w, attention_mask
                )
                return self._gate_and_project(attn_output, hidden_states)

        is_flash_attention = self.attn_implementation == "flash_attention_2"
        if is_flash_attention and attention_mask is not None and attention_mask.dim() != 2:
            # Transformers FA2 expects a 2D padding mask (or None).  A 4D eager
            # causal mask makes FA2 enter the wrong varlen path and produces
            # invalid cu_seqlens.  Causality is already represented by
            # module.is_causal, so drop non-2D masks defensively here as well.
            attention_mask = None
        if is_flash_attention and attention_mask is not None:
            attention_mask = attention_mask.to(device=query_states.device, dtype=torch.bool)
            if bool(torch.all(attention_mask)):
                attention_mask = None
        pad_value_for_flash = is_flash_attention and self.q_head_dim != self.v_head_dim
        if pad_value_for_flash:
            value_states = F.pad(value_states, [0, self.q_head_dim - self.v_head_dim])

        attention_interface = eager_attention_forward
        if self.attn_implementation != "eager" and self.attn_implementation in ALL_ATTENTION_FUNCTIONS:
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.attn_implementation]

        attn_output, _ = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        if pad_value_for_flash:
            attn_output = attn_output[:, :, :, : self.v_head_dim]

        return self._gate_and_project(attn_output, hidden_states)

    def _gate_and_project(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """attn_output [B, T, H, Dv] -> gated o_proj output [B, T, hidden].

        Shared by the dense and DSA paths so the head-wise gate has one
        implementation.
        """
        batch_size, seq_len, _ = hidden_states.shape
        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(hidden_states).float()).to(attn_output.dtype)
            if self.mla_output_gate_type == "head_wise":
                gate = gate.unsqueeze(-1)
            else:
                gate = gate.view(batch_size, seq_len, self.num_heads, self.v_head_dim)
            attn_output = attn_output * gate

        attn_output = attn_output.reshape(batch_size, seq_len, self.num_heads * self.v_head_dim)
        return self.o_proj(attn_output)

    def _dsa_valid_keys(self, attention_mask, r0: int, r1: int, past_len: int, kv_len: int, device):
        """Causal (+ padding) key validity for query rows ``[r0, r1)``: bool ``[B or 1, R, S]``."""
        if attention_mask is not None and attention_mask.dim() == 4:
            mask = attention_mask[:, 0, r0:r1, :kv_len]
            return mask if mask.dtype == torch.bool else mask == 0
        q_pos = torch.arange(past_len + r0, past_len + r1, device=device)
        valid = (torch.arange(kv_len, device=device)[None, :] <= q_pos[:, None]).unsqueeze(0)
        if attention_mask is not None:
            valid = valid & attention_mask[:, None, :kv_len].to(device=device, dtype=torch.bool)
        return valid

    def _dsa_sparse_attention(self, query, key, value, index_q, index_k, index_w, attention_mask):
        """Top-k sparse attention (Megatron DSA): each query attends to the ``index_topk``
        causal keys with the highest indexer score.

        query/key [B, H, T|S, Dq], value [B, H, S, Dv], index_q [B, Hi, T, Di],
        index_k [B, 1, S, Di], index_w [B, T, Hi].  Returns [B, T, H, Dv].
        """
        batch_size, num_heads, q_len, _ = query.shape
        kv_len = key.shape[-2]
        past_len = kv_len - q_len
        topk = self.indexer.index_topk
        budget = int(os.environ.get("YOUTU_DSA_HF_CHUNK_ELEMS", str(1 << 28)))
        rows = max(1, min(q_len, budget // (batch_size * max(num_heads, 8) * kv_len)))
        output = query.new_empty((batch_size, q_len, num_heads, value.shape[-1]))
        for r0 in range(0, q_len, rows):
            r1 = min(r0 + rows, q_len)
            s_end = past_len + r1
            valid = self._dsa_valid_keys(attention_mask, r0, r1, past_len, s_end, query.device)
            logits = self.indexer.scores(
                index_q[:, :, r0:r1], index_k[:, :, :s_end], index_w[:, r0:r1]
            )
            logits = logits.masked_fill(~valid, float("-inf"))
            top_vals, top_idx = logits.topk(min(topk, s_end), dim=-1, sorted=False)
            del logits
            keep = torch.zeros(
                (batch_size, r1 - r0, s_end), dtype=torch.bool, device=query.device
            ).scatter_(-1, top_idx, top_vals > float("-inf"))
            # Fully padded query rows: attend to themselves to avoid NaNs.
            empty = ~keep.any(-1)
            if bool(empty.any()):
                diag = torch.arange(past_len + r0, s_end, device=query.device)
                keep[:, torch.arange(r1 - r0, device=query.device), diag] |= empty
            out = F.scaled_dot_product_attention(
                query[:, :, r0:r1],
                key[:, :, :s_end],
                value[:, :, :s_end],
                attn_mask=keep.unsqueeze(1),
                scale=self.scaling,
            )
            output[:, r0:r1] = out.transpose(1, 2)
        return output


class YoutuVLCausalDepthwiseConv1d(nn.Conv1d):
    """Pure-PyTorch fallback matching FLA ``ShortConvolution`` semantics.

    ``ShortConvolution`` subclasses ``nn.Conv1d`` and stores weights as
    ``[channels, 1, kernel]``.  Its forward accepts/returns batch-major
    ``[B, T, D]`` tensors, applies causal depthwise convolution, truncates to
    the original sequence length and includes the configured activation inside
    the module.  Keep the same weight shape and call convention so converted
    weights are compatible with both the fused FLA path and this fallback.
    """

    def __init__(
            self,
            channels: int,
            kernel_size: int,
            bias: bool = False,
            activation: str | None = "silu",
    ):
        super().__init__(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=bias,
            padding=kernel_size - 1,
        )
        self.hidden_size = channels
        self.activation = activation
        if activation is not None and activation not in ("silu", "swish"):
            raise ValueError(f"Activation `{activation}` not supported by fallback short conv.")

    def forward(
            self,
            x: torch.Tensor,
            residual: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
            cache: Optional[torch.Tensor] = None,
            output_final_state: bool = False,
            cu_seqlens: Optional[torch.LongTensor] = None,
            **unused_kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if mask is not None:
            if cu_seqlens is not None:
                raise ValueError("`mask` and `cu_seqlens` cannot be provided at the same time.")
            x = x.mul(mask.unsqueeze(-1))

        # Decoding step path: B*T == N (one token per sequence).
        # This mirrors FLA ShortConvolution.step().
        B, T, D = x.shape
        N = B if cu_seqlens is None else len(cu_seqlens) - 1
        if B * T == N:
            if cache is None:
                cache = x.new_zeros(N, D, self.kernel_size[0])
            cache = torch.roll(cache, shifts=-1, dims=-1)
            cache[:, :, -1] = x.view(N, T, D)[:, 0, :]
            y_t = (cache * self.weight.squeeze(1).unsqueeze(0)).sum(dim=-1)
            if self.bias is not None:
                y_t = y_t + self.bias
            if residual is not None:
                y_t = y_t + residual.view(N, T, D)[:, 0, :]
            if self.activation in ("silu", "swish"):
                y_t = F.silu(y_t)
            y = y_t.view(B, T, D)
            return y, (cache if output_final_state else None)

        if cu_seqlens is not None:
            # Varlen prefill path: x is [1, total_len, D], split into N segments.
            # Produce per-segment conv_state [N, D, W] when output_final_state=True,
            # matching FLA ShortConvolution's varlen behavior.
            if x.size(0) != 1:
                raise ValueError("Fallback short conv with cu_seqlens expects x shape [1, T, D].")
            boundaries = cu_seqlens.detach().cpu().tolist()
            segments = []
            final_states = []
            for seg_idx, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                if end <= start:
                    # Empty segment: zero-length output, zero state
                    segments.append(x.new_empty(1, 0, D))
                    if output_final_state:
                        final_states.append(x.new_zeros(D, self.kernel_size[0]))
                    continue
                seg_x = x[:, start:end, :]
                seg_cache = cache[seg_idx] if (cache is not None and seg_idx < cache.shape[0]) else None
                if seg_cache is None:
                    seg_cache = seg_x.new_zeros(D, self.kernel_size[0])
                seg_outputs = []
                for t in range(seg_x.size(1)):
                    seg_cache = torch.roll(seg_cache, shifts=-1, dims=-1)
                    seg_cache[:, -1] = seg_x[0, t, :]
                    y_t = (seg_cache * self.weight.squeeze(1)).sum(dim=-1)
                    if self.bias is not None:
                        y_t = y_t + self.bias
                    if self.activation in ("silu", "swish"):
                        y_t = F.silu(y_t)
                    seg_outputs.append(y_t.unsqueeze(0))
                segments.append(torch.cat(seg_outputs, dim=1))
                if output_final_state:
                    final_states.append(seg_cache)
            if not segments:
                empty = x.new_empty(1, 0, D)
                final = torch.stack(final_states, dim=0) if output_final_state else None
                return empty, final
            y = torch.cat(segments, dim=1).contiguous()
            final = torch.stack(final_states, dim=0) if output_final_state else None
            return y, final

        if cache is not None or output_final_state:
            # Batched prefill path without cu_seqlens: [B, T, D] with [B, D, W] cache.
            if cache is None:
                cache = x.new_zeros(x.size(0), x.size(-1), self.kernel_size[0])
            outputs = []
            for t in range(x.size(1)):
                cache = torch.roll(cache, shifts=-1, dims=-1)
                cache[:, :, -1] = x[:, t, :]
                y_t = (cache * self.weight.squeeze(1).unsqueeze(0)).sum(dim=-1)
                if self.bias is not None:
                    y_t = y_t + self.bias
                if residual is not None:
                    y_t = y_t + residual[:, t, :]
                if self.activation in ("silu", "swish"):
                    y_t = F.silu(y_t)
                outputs.append(y_t.unsqueeze(1))
            return torch.cat(outputs, dim=1), (cache if output_final_state else None)

        # No-cache forward: standard causal depthwise conv
        seq_len = x.size(1)
        y = super().forward(x.transpose(1, 2))[..., :seq_len].transpose(1, 2).contiguous()
        if residual is not None:
            y = y + residual
        if self.activation in ("silu", "swish"):
            y = F.silu(y)
        return y, None


class YoutuVLKDAAttention(nn.Module):
    """FLA-backed Kimi Delta Attention forward path matching Megatron KDA.

    KDA inference keeps its own convolution and recurrent states in
    ``YoutuVLDynamicCache``.  MLA layers in the same decoder keep standard KV
    cache entries through the same hybrid cache object.
    """

    def __init__(self, config: YoutuVLMoEConfig, layer_idx: int):
        super().__init__()
        _require_fla_kda()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.conv_size = config.short_conv_kernel_size

        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim

        self.projection_size = self.num_heads * self.head_dim

        self.kda_gate_lower_bound = config.kda_gate_lower_bound
        self.safe_gate = self.kda_gate_lower_bound is not None

        self.qkv_proj = nn.Linear(self.hidden_size, 3 * self.projection_size, bias=False)
        self.use_fla_short_conv = (
                getattr(config, "kda_use_fla_short_conv", True) and ShortConvolution is not None
        )

        if self.use_fla_short_conv:
            self.conv1d = ShortConvolution(
                hidden_size=3 * self.projection_size,
                kernel_size=self.conv_size,
                bias=False,
                activation="silu",
            )
        else:
            self.conv1d = YoutuVLCausalDepthwiseConv1d(
                channels=3 * self.projection_size,
                kernel_size=self.conv_size,
                bias=False,
                activation="silu",
            )

        self.A_log = nn.Parameter(torch.log(torch.empty(
            self.num_heads, dtype=torch.float32).uniform_(1, 16)))

        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, self.projection_size, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)

        self.use_full_rank_gate = getattr(config, "use_full_rank_gate", True)
        if self.use_full_rank_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.projection_size, bias=False)
        else:
            self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
            self.g_b_proj = nn.Linear(self.head_dim, self.projection_size, bias=True)

        self.dt_bias = nn.Parameter(torch.empty(self.projection_size, dtype=torch.float32))
        self.use_fused_rmsnorm_gated = (
                getattr(config, "kda_use_fused_rmsnorm_gated", True)
                and FusedRMSNormGated is not None
        )
        if self.use_fused_rmsnorm_gated:
            self.out_norm = FusedRMSNormGated(
                self.head_dim, eps=config.rms_norm_eps, activation="sigmoid"
            )
        else:
            self.out_norm = YoutuVLRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.projection_size, self.hidden_size, bias=False)

    def _apply_short_conv(
            self,
            qkv: torch.Tensor,
            cache: Optional[torch.Tensor] = None,
            output_final_state: bool = False,
            cu_seqlens: Optional[torch.LongTensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        # qkv: [batch, seq, channels].  FLA ShortConvolution and the fallback both
        # include the SiLU activation internally and return [batch, seq, channels].
        out, conv_state = self.conv1d(
            qkv,
            cache=cache,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )
        return out, conv_state

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            cache_params: YoutuVLDynamicCache | None = None,
            **kwargs,
    ):
        if attention_mask is not None:
            if attention_mask.dim() != 2:
                attention_mask = kwargs.get("padding_mask")
            if attention_mask is not None and attention_mask.dim() != 2:
                raise ValueError(
                    "KDA attention_mask must be a 0/1 padding mask of shape [batch, seq]; "
                    "causal 4D masks are only for MLA layers."
                )

        # Save original batch/seq before unpadding; pad_input needs the original
        # padded shape to scatter valid tokens back to [B, S, H].
        orig_batch_size, orig_seq_len, _ = hidden_states.shape
        use_cache = cache_params is not None

        indices = None
        cu_seqlens = kwargs.get("cu_seqlens")
        if attention_mask is not None:
            # When generation decodes one step with cache, TextModel passes None.
            # For prefill with padding, unpad so ShortConvolution/chunk_kda do not
            # mix padding tokens into recurrent state.
            indices, cu_seqlens = get_unpad_data(attention_mask[:, -orig_seq_len:])
            hidden_states = rearrange(hidden_states, "b s ... -> (b s) ...")[indices].unsqueeze(0)

        conv_state = None
        recurrent_state = None
        if use_cache:
            conv_state = cache_params.conv_states[self.layer_idx]
            recurrent_state = cache_params.recurrent_states[self.layer_idx]

        qkv_proj_states = self.qkv_proj(hidden_states)

        qkv, conv_state = self._apply_short_conv(
            qkv_proj_states,
            cache=conv_state,
            output_final_state=use_cache,
            cu_seqlens=cu_seqlens,
        )
        # qkv is unpadded: [1, num_valid, C] (or [B, seq, C] without unpad)
        batch_size, seq_len, _ = qkv.shape
        query, key, value = torch.split(
            qkv, [self.projection_size, self.projection_size, self.projection_size], dim=-1
        )

        query = query.view(batch_size, seq_len, self.num_heads, self.head_dim).contiguous()
        key = key.view(batch_size, seq_len, self.num_heads, self.head_dim).contiguous()
        value = value.view(batch_size, seq_len, self.num_heads, self.head_dim).contiguous()

        f_a = self.f_a_proj(hidden_states)
        g_decay = self.f_b_proj(f_a).view(batch_size, seq_len, self.num_heads, self.head_dim).contiguous()

        beta = self.b_proj(hidden_states).float()

        use_fused_recurrent = use_cache and seq_len == 1 and fused_recurrent_kda is not None

        if use_fused_recurrent:
            core_attn_out, recurrent_state = fused_recurrent_kda(
                q=query,
                k=key,
                v=value,
                g=g_decay,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                lower_bound=self.kda_gate_lower_bound,
                transpose_state_layout=True,
                cu_seqlens=cu_seqlens,
            )
        else:
            core_attn_out, recurrent_state = chunk_kda(
                q=query,
                k=key,
                v=value,
                g=g_decay,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=self.safe_gate,
                lower_bound=self.kda_gate_lower_bound,
                transpose_state_layout=True,
                cu_seqlens=cu_seqlens,
            )

        if use_cache:
            cache_params.conv_states[self.layer_idx] = conv_state
            cache_params.recurrent_states[self.layer_idx] = recurrent_state

        if self.use_full_rank_gate:
            output_gate = self.g_proj(hidden_states)
        else:
            output_gate = self.g_b_proj(self.g_a_proj(hidden_states))

        output_gate = output_gate.view(
            batch_size, seq_len, self.num_heads, self.head_dim
        )
        if self.use_fused_rmsnorm_gated:
            norm_out = self.out_norm(core_attn_out, output_gate)
        else:
            norm_out = self.out_norm(core_attn_out.reshape(-1, self.head_dim)).view_as(core_attn_out)
            norm_out = norm_out * torch.sigmoid(output_gate.float()).to(norm_out.dtype)
        norm_out = norm_out.reshape(batch_size, seq_len, self.projection_size)
        output = self.out_proj(norm_out)

        if indices is not None:
            output = pad_input(output.squeeze(0), indices, orig_batch_size, orig_seq_len)
        return output


def build_youtu_vl_attention(config: YoutuVLMoEConfig, layer_idx: int) -> nn.Module:
    if _is_kda_layer(config, layer_idx):
        return YoutuVLKDAAttention(config=config, layer_idx=layer_idx)
    return YoutuVLMLAAttention(config=config, layer_idx=layer_idx)


# ──────────────────────────────────────────────────────────────────────────────
# Decoder Layer
# ──────────────────────────────────────────────────────────────────────────────

class YoutuVLDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: YoutuVLMoEConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = build_youtu_vl_attention(config=config, layer_idx=layer_idx)
        self.is_linear_attn = isinstance(self.self_attn, YoutuVLKDAAttention)

        if layer_idx >= config.first_k_dense_replace:
            self.mlp = YoutuVLMoE(config)
        else:
            self.mlp = YoutuVLMLP(config)

        self.gr_enabled = bool(getattr(config, "gr_enabled", False))
        self.ple = (
            YoutuVLNgramPLELayer(
                config,
                layer_idx=layer_idx,
                ple_layer_index=config.ple_layer_ids.index(layer_idx + 1),
            )
            if (layer_idx + 1) in getattr(config, "ple_layer_ids", [])
            else None
        )
        if self.gr_enabled:
            self.attn_hyper_connection = YoutuVLGatedResidual(config, use_combine=True)
            self.mlp_hyper_connection = YoutuVLGatedResidual(config, use_combine=True)
        else:
            self.input_layernorm = YoutuVLRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_attention_layernorm = YoutuVLRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[Cache] = None,
            use_cache: Optional[bool] = None,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[tuple] = None,
            modality_id: Optional[torch.Tensor] = None,
            qb_route_group: Optional[torch.Tensor] = None,
            ple_input_ids: Optional[torch.LongTensor] = None,
            **kwargs,
    ) -> torch.Tensor:
        if self.gr_enabled:
            if self.ple is not None:
                if ple_input_ids is None:
                    raise ValueError("PLE requires input IDs for every selected decoder layer.")
                hidden_states = hidden_states + self.ple(
                    hidden_states,
                    ple_input_ids,
                    past_key_values,
                    attention_mask,
                    modality_id,
                )
            attn_input, streams, injection = self.attn_hyper_connection(hidden_states)
            if self.is_linear_attn:
                attn_output = self.self_attn(
                    hidden_states=attn_input,
                    attention_mask=attention_mask,
                    cache_params=past_key_values,
                    **kwargs,
                )
            else:
                attn_output = self.self_attn(
                    hidden_states=attn_input,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
            hidden_states = YoutuVLGatedResidual.combine(
                attn_output, streams, injection
            )

            mlp_input, streams, injection = self.mlp_hyper_connection(hidden_states)
            if isinstance(self.mlp, YoutuVLMoE):
                mlp_output = self.mlp(
                    mlp_input,
                    modality_id=modality_id,
                    qb_route_group=qb_route_group,
                )
            else:
                mlp_output = self.mlp(mlp_input)
            return YoutuVLGatedResidual.combine(mlp_output, streams, injection)

        if self.ple is not None:
            if ple_input_ids is None:
                raise ValueError("PLE requires input IDs for every selected decoder layer.")
            hidden_states = hidden_states + self.ple(
                hidden_states,
                ple_input_ids,
                past_key_values,
                attention_mask,
                modality_id,
            )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if os.environ.get("UTU_DEBUG_NAN") and self.layer_idx == 0:
            print(
                f"[L0] after input_ln: nan={torch.isnan(hidden_states).sum().item()} max={hidden_states.abs().max().item():.3f}",
                flush=True)

        if self.is_linear_attn:
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                cache_params=past_key_values,
                **kwargs,
            )
        else:
            # MRoPE is precomputed by YoutuVLMoETextModel and passed as
            # position_embeddings; MLA/FA2 must not receive 3D position ids.
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if isinstance(self.mlp, YoutuVLMoE):
            hidden_states = self.mlp(
                hidden_states,
                modality_id=modality_id,
                qb_route_group=qb_route_group,
            )
        else:
            hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


# ──────────────────────────────────────────────────────────────────────────────
# LLM（含 MRoPE Rotary Embedding）
# ──────────────────────────────────────────────────────────────────────────────

class YoutuVLMoETextModel(PreTrainedModel):
    """仅 LLM 部分（无 ViT），带 MRoPE 位置编码。"""

    config_class = YoutuVLMoEConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["YoutuVLDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_attention_backend = False
    _can_record_outputs = {}
    _no_placement_params = [
        "ple.ple_embedding.engram_embedding.weight",
        "ple.ple_embedding.engram_embedding.scale",
    ]

    def __init__(self, config: YoutuVLMoEConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([
            YoutuVLDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        ])
        self.gr_enabled = bool(getattr(config, "gr_enabled", False))
        self.norm = (
            None
            if self.gr_enabled
            else YoutuVLRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        )
        self.hyper_connection_mixer = (
            YoutuVLGatedResidual(config, use_combine=False)
            if self.gr_enabled
            else None
        )
        self.rotary_emb = YoutuVLRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @check_model_inputs
    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[Cache] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            cache_position: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            modality_id: Optional[torch.Tensor] = None,
            qb_route_group: Optional[torch.Tensor] = None,
            ple_input_ids: Optional[torch.LongTensor] = None,
            **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Exactly one of input_ids or inputs_embeds must be specified")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = YoutuVLDynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_position_ids = position_ids if position_ids.ndim == 2 else None
        causal_mask = _call_create_causal_mask_compat(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=causal_position_ids,
        )

        if attention_mask is not None and attention_mask.dim() == 2:
            # FlashAttention expects a 2D padding mask (or None), not the 4D
            # eager causal mask.  Causality is provided via module.is_causal.
            flash_attn_mask = None if bool(torch.all(attention_mask == 1)) else attention_mask
        else:
            flash_attn_mask = None

        # KDA recurrence only needs the 2D padding mask for prefill. During
        # cached decode there is no need to mask/zero recurrent states.
        if cache_position.numel() > 0 and int(cache_position[0].item()) > 0:
            linear_attn_mask = None
        else:
            linear_attn_mask = flash_attn_mask

        hidden_states = inputs_embeds
        if self.gr_enabled:
            hidden_states = hidden_states.repeat(
                1, 1, self.config.gr_stream_count
            )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        needs_ple_modality = bool(getattr(self.config, "ple_layer_ids", [])) and (
            getattr(self.config, "ple_multimodal_policy", "qwen_pad_value")
            == "deepseek_boundary"
        )
        if (
            getattr(self.config, "enable_multimodal_shared_experts", False)
            or needs_ple_modality
        ):
            if modality_id is None:
                modality_id = torch.full(
                    hidden_states.shape[:2],
                    MODALITY_TEXT,
                    dtype=torch.int8,
                    device=hidden_states.device,
                )
            else:
                modality_id = modality_id.to(device=hidden_states.device, dtype=torch.int8)
                if modality_id.shape != hidden_states.shape[:2]:
                    raise ValueError(
                        "modality_id must align with decoder hidden states [batch, seq], got "
                        f"{tuple(modality_id.shape)} vs {tuple(hidden_states.shape[:2])}"
                    )

        if getattr(self.config, "moe_router_modality_aware_expert_bias", False):
            if qb_route_group is None:
                qb_route_group = torch.zeros(
                    hidden_states.shape[:2],
                    dtype=torch.bool,
                    device=hidden_states.device,
                )
            else:
                qb_route_group = qb_route_group.to(
                    device=hidden_states.device, dtype=torch.bool
                )
                if qb_route_group.ndim == 1:
                    if qb_route_group.shape[0] != hidden_states.shape[0]:
                        raise ValueError(
                            "1-D qb_route_group must contain one flag per batch row, got "
                            f"{tuple(qb_route_group.shape)} for batch "
                            f"{hidden_states.shape[0]}"
                        )
                    qb_route_group = qb_route_group[:, None].expand(
                        -1, hidden_states.shape[1]
                    )
                elif qb_route_group.ndim == 2:
                    if (
                        qb_route_group.shape[0] != hidden_states.shape[0]
                        or qb_route_group.shape[1] < hidden_states.shape[1]
                    ):
                        raise ValueError(
                            "qb_route_group must align with decoder hidden states, got "
                            f"{tuple(qb_route_group.shape)} vs "
                            f"{tuple(hidden_states.shape[:2])}"
                        )
                    qb_route_group = qb_route_group[:, -hidden_states.shape[1]:]
                else:
                    raise ValueError(
                        "qb_route_group must be [batch] or [batch, seq], got "
                        f"{tuple(qb_route_group.shape)}"
                    )
        for decoder_layer in self.layers:
            if decoder_layer.is_linear_attn:
                layer_mask = linear_attn_mask
            elif getattr(decoder_layer.self_attn, "attn_implementation", None) == "flash_attention_2":
                layer_mask = flash_attn_mask
            else:
                layer_mask = causal_mask
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                modality_id=modality_id,
                qb_route_group=qb_route_group,
                ple_input_ids=input_ids if ple_input_ids is None else ple_input_ids,
                **kwargs,
            )

        if self.gr_enabled:
            assert self.hyper_connection_mixer is not None
            hidden_states = self.hyper_connection_mixer(hidden_states)
        else:
            assert self.norm is not None
            hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


# ──────────────────────────────────────────────────────────────────────────────
# 多模态 Model（LLM + ViT）
# ──────────────────────────────────────────────────────────────────────────────

class YoutuVLMoEModel(PreTrainedModel):
    """
    UTU-VL MoE 多模态模型骨干：
    - self.language_model: YoutuVLMoETextModel（UTU-VL MoE LLM）
    - self.native_embedder: formal encoder-free raw-patch frontend；或
    - self.visual: explicitly selected historical Qwen3-VL ViT + merger
    """

    config_class = YoutuVLMoEConfig
    base_model_prefix = "model"
    # 含 Qwen3VLVisionBlock：accelerate device_map 需要视觉块作为 split 点，
    # 否则 self.visual 被当成不透明块，视觉权重（如 pos_embed）不会被加载/放置，
    # 前向时报 "Cannot copy out of meta tensor; no data!"。对齐上游 Qwen3VL 做法。
    _no_split_modules = [
        "YoutuVLDecoderLayer",
        "Qwen3VLVisionBlock",
        "NativeVisualEmbedder",
        "NativeConvBlock",
    ]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_attention_backend = False
    _no_placement_params = [
        "ple.ple_embedding.engram_embedding.weight",
        "ple.ple_embedding.engram_embedding.scale",
    ]

    def __init__(self, config: YoutuVLMoEConfig):
        config._attn_implementation_internal = getattr(
            config, "mla_attn_implementation", "flash_attention_2"
        )
        super().__init__(config)
        self.language_model = YoutuVLMoETextModel(config)
        self.visual = None
        self.native_embedder = None
        if config.vision_embedder_type == "native_embedder":
            self.native_embedder = NativeVisualEmbedder(
                patch_size=config.native_embedder_patch_size,
                hidden_size=config.hidden_size,
                pos_emb_size=config.native_embedder_pos_emb_size,
                init_std=config.native_embedder_init_std,
                dtype=torch.bfloat16,
                position_encoding_type=config.native_embedder_position_encoding_type,
                use_fine_patch=config.native_embedder_use_fine_patch,
                sub_dim=config.native_embedder_sub_dim,
                mm_embed_dim=config.native_embedder_mm_embed_dim,
                conv_kernel_sizes=config.native_embedder_conv_kernel_sizes,
                mlp_ratio=config.native_embedder_mlp_ratio,
                rope_theta=config.native_embedder_rope_theta,
                rms_norm_eps=config.native_embedder_rms_norm_eps,
                use_pre_conv=config.native_embedder_use_pre_conv,
                pre_conv_kernel_size=config.native_embedder_pre_conv_kernel_size,
                use_coarse_pos_emb=config.native_embedder_use_coarse_pos_emb,
                coarse_pos_emb_size=config.native_embedder_coarse_pos_emb_size,
            )
        else:
            self.visual = Qwen3VLVisionModel._from_config(config.vision_config)
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.language_model.embed_tokens = value

    def get_image_features(
            self,
            pixel_values: torch.FloatTensor,
            image_grid_thw: torch.LongTensor,
            pixel_position_ids: Optional[torch.LongTensor] = None,
            pixel_fine_grid_thw: Optional[torch.LongTensor] = None,
            **kwargs,
    ) -> BaseModelOutputWithDeepstackFeatures:
        if self.native_embedder is not None:
            if pixel_position_ids is None or pixel_fine_grid_thw is None:
                raise ValueError(
                    "native_embedder inference requires pixel_position_ids and "
                    "pixel_fine_grid_thw from YoutuVLMoEProcessor."
                )
            image_embeds = self.native_embedder(
                pixel_values=pixel_values,
                pixel_position_ids=pixel_position_ids,
                image_grid_thw=image_grid_thw,
                pixel_fine_grid_thw=pixel_fine_grid_thw,
            )
            split_sizes = image_grid_thw.prod(-1).tolist()
            if sum(int(size) for size in split_sizes) != image_embeds.shape[0]:
                raise ValueError(
                    "native_embedder output rows do not match coarse image grids: "
                    f"rows={image_embeds.shape[0]}, grids={split_sizes}."
                )
            return BaseModelOutputWithDeepstackFeatures(
                pooler_output=torch.split(
                    image_embeds, [int(size) for size in split_sizes]
                ),
                deepstack_features=None,
            )

        assert self.visual is not None
        pixel_values = pixel_values.type(self.visual.dtype)
        raw_vision_output = self.visual(pixel_values, grid_thw=image_grid_thw, **kwargs)
        if isinstance(raw_vision_output, tuple):
            pooler_output = raw_vision_output[0]
            deepstack_features = raw_vision_output[1] if len(raw_vision_output) > 1 else None
            vision_output = BaseModelOutputWithDeepstackFeatures(
                pooler_output=pooler_output,
                deepstack_features=deepstack_features,
            )
        else:
            vision_output = raw_vision_output
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()
        image_embeds = torch.split(vision_output.pooler_output, [int(s) for s in split_sizes])
        vision_output.pooler_output = image_embeds
        return vision_output

    # ── MRoPE 位置 ID 计算 ────────────────────────────────────────────────────

    @staticmethod
    def _get_vision_position_ids(
            start_position: int,
            grid_thw,
            spatial_merge_size: int = 2,
            device=None,
    ) -> torch.Tensor:
        llm_grid_t = grid_thw[0].item()
        llm_grid_h = grid_thw[1].item() // spatial_merge_size
        llm_grid_w = grid_thw[2].item() // spatial_merge_size

        # Keep the exact THW flattening used by
        # ``vlm_patch.data.vlm_collator.get_vision_position_ids`` during
        # training. Images normally have T=1, but retaining the generic T>1
        # formulation is important after video grids are normalized to
        # per-frame [1, H, W] entries in ``get_rope_index``.
        pos_t = torch.arange(llm_grid_t, dtype=torch.long, device=device)
        pos_h = torch.arange(llm_grid_h, dtype=torch.long, device=device) + start_position
        pos_w = torch.arange(llm_grid_w, dtype=torch.long, device=device) + start_position
        pos_w = pos_w.repeat(llm_grid_h * llm_grid_t)
        pos_h = pos_h.repeat_interleave(llm_grid_w).repeat(llm_grid_t)
        pos_t = pos_t.repeat_interleave(llm_grid_h * llm_grid_w) + start_position
        return torch.stack([pos_t, pos_h, pos_w], dim=0)

    def get_rope_index(
            self,
            input_ids: torch.LongTensor,
            mm_token_type_ids: torch.IntTensor,
            image_grid_thw: Optional[torch.LongTensor] = None,
            video_grid_thw: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            **kwargs,
    ):
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        # Training expands a video [T, H, W] grid into T independent
        # single-frame grids before assigning MRoPE positions. The processor
        # likewise inserts one video-token span per frame (with timestamp/text
        # tokens between spans). Keep this normalization here so each
        # consecutive video span consumes one [1, H, W] grid, matching
        # ``vlm_patch.data.vlm_collator.compute_mrope_position_ids`` and
        # Qwen3-VL's reference get_rope_index implementation.
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(
                video_grid_thw, video_grid_thw[:, 0], dim=0
            ).clone()
            video_grid_thw[:, 0] = 1

        position_ids = torch.zeros(
            3, input_ids.shape[0], input_ids.shape[1],
            dtype=input_ids.dtype, device=input_ids.device,
        )
        mrope_position_deltas = []

        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                mask = attention_mask[batch_idx].bool()
                current_input_ids = current_input_ids[mask]
                input_token_type = input_token_type[mask]

            groups = []
            for key, grp in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                grp = list(grp)
                groups.append((key, grp[0][0], grp[-1][0] + 1))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in groups:
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device)
                        .view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                else:
                    grid_thw = next(grid_iters[modality_type])
                    vision_pos = self._get_vision_position_ids(
                        current_pos, grid_thw,
                        spatial_merge_size=spatial_merge_size,
                        device=input_ids.device,
                    )
                    llm_pos_ids_list.append(vision_pos)
                    current_pos += max(grid_thw[1], grid_thw[2]).item() // spatial_merge_size

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions
            else:
                position_ids[:, batch_idx] = llm_positions
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))

        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas

    def _canonicalize_mm_token_type_ids(
            self,
            input_ids: Optional[torch.LongTensor],
            mm_token_type_ids: Optional[torch.IntTensor],
            image_grid_thw: Optional[torch.LongTensor],
            video_grid_thw: Optional[torch.LongTensor],
    ) -> Optional[torch.IntTensor]:
        """Align processor modality labels with the training token convention.

        The training collator derives modality directly from both image and
        video placeholder ids.  Current ``Qwen3VLProcessor`` only populates
        ``mm_token_type_ids`` for image placeholders when that optional field
        is requested, so accepting it verbatim would silently classify video
        spans as text.  Re-stamp known placeholder ids from the actual input
        ids while retaining any caller-provided labels elsewhere.
        """
        if input_ids is None or (image_grid_thw is None and video_grid_thw is None):
            return mm_token_type_ids

        if mm_token_type_ids is None:
            mm_token_type_ids = torch.zeros_like(
                input_ids, dtype=torch.int32, device=input_ids.device
            )
        else:
            if mm_token_type_ids.shape != input_ids.shape:
                raise ValueError(
                    "mm_token_type_ids must align with input_ids, got "
                    f"{tuple(mm_token_type_ids.shape)} vs {tuple(input_ids.shape)}"
                )
            mm_token_type_ids = mm_token_type_ids.to(
                device=input_ids.device, dtype=torch.int32
            ).clone()

        if image_grid_thw is not None:
            mm_token_type_ids.masked_fill_(input_ids == self.config.image_token_id, 1)
        if video_grid_thw is not None and self.config.video_token_id is not None:
            mm_token_type_ids.masked_fill_(input_ids == self.config.video_token_id, 2)
        return mm_token_type_ids

    def compute_3d_position_ids(
            self,
            input_ids,
            inputs_embeds,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=None,
            past_key_values=None,
            mm_token_type_ids=None,
    ):
        past_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        can_compute = (
                input_ids is not None
                and mm_token_type_ids is not None
                and (image_grid_thw is not None or video_grid_thw is not None)
        )

        if can_compute and (self.rope_deltas is None or past_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                mm_token_type_ids=mm_token_type_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
            )
            self.rope_deltas = rope_deltas
        elif self.rope_deltas is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = position_ids.view(1, batch_size, -1).repeat(3, 1, 1).to(inputs_embeds.device)
            else:
                position_ids = torch.arange(past_length, past_length + seq_length)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
            delta = self.rope_deltas.repeat_interleave(batch_size // self.rope_deltas.shape[0], dim=0)
            position_ids = position_ids + delta.to(inputs_embeds.device)
        else:
            position_ids = None
        return position_ids

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, video_features=None):
        if input_ids is None:
            special_image_mask = (inputs_embeds == self.get_input_embeddings()(
                torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )).all(-1)
            if self.config.video_token_id is not None:
                special_video_mask = (inputs_embeds == self.get_input_embeddings()(
                    torch.tensor(self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
                )).all(-1)
            else:
                special_video_mask = torch.zeros(inputs_embeds.shape[:-1], dtype=torch.bool,
                                                 device=inputs_embeds.device)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            if self.config.video_token_id is not None:
                special_video_mask = input_ids == self.config.video_token_id
            else:
                special_video_mask = torch.zeros_like(input_ids, dtype=torch.bool)

        special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        special_video_mask = special_video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        return special_image_mask, special_video_mask

    def build_decoder_modality_id(
            self,
            input_ids: Optional[torch.LongTensor],
            inputs_embeds: torch.FloatTensor,
            attention_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Build token-level modality ids for dual shared experts.

        Shape is batch-major ``[batch, seq]`` to match this HF implementation.
        It intentionally classifies the token itself: only image/video
        placeholder tokens are vision; ordinary text inside a VL sample remains
        text.  Padding positions select zero shared-expert output.
        """
        needs_ple_modality = bool(getattr(self.config, "ple_layer_ids", [])) and (
            getattr(self.config, "ple_multimodal_policy", "qwen_pad_value")
            == "deepseek_boundary"
        )
        if not (
            getattr(self.config, "enable_multimodal_shared_experts", False)
            or needs_ple_modality
        ):
            return None

        if input_ids is not None:
            modality_id = torch.full_like(
                input_ids,
                fill_value=MODALITY_TEXT,
                dtype=torch.int8,
                device=input_ids.device,
            )
            vision_mask = input_ids == self.config.image_token_id
            if self.config.video_token_id is not None:
                vision_mask = vision_mask | (input_ids == self.config.video_token_id)
        else:
            modality_id = torch.full(
                inputs_embeds.shape[:2],
                fill_value=MODALITY_TEXT,
                dtype=torch.int8,
                device=inputs_embeds.device,
            )
            image_token_embed = self.get_input_embeddings()(
                torch.tensor(self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            vision_mask = (inputs_embeds == image_token_embed).all(-1)
            if self.config.video_token_id is not None:
                video_token_embed = self.get_input_embeddings()(
                    torch.tensor(self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
                vision_mask = vision_mask | (inputs_embeds == video_token_embed).all(-1)

        modality_id = torch.where(
            vision_mask,
            torch.full_like(modality_id, MODALITY_VISION),
            modality_id,
        )

        if attention_mask is not None and attention_mask.shape[-1] == modality_id.shape[-1]:
            pad_mask = ~attention_mask.to(device=modality_id.device, dtype=torch.bool)
            modality_id = torch.where(
                pad_mask,
                torch.full_like(modality_id, MODALITY_PAD),
                modality_id,
            )
        return modality_id.contiguous()

    def build_qb_route_group(
            self,
            input_ids: Optional[torch.LongTensor],
            inputs_embeds: torch.FloatTensor,
            past_key_values: Optional[Cache] = None,
            qb_route_group: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Build Megatron-aligned token-level text/vision QB route groups."""
        if not getattr(self.config, "moe_router_modality_aware_expert_bias", False):
            return None
        if qb_route_group is not None:
            return qb_route_group

        if input_ids is not None:
            vision_mask = input_ids == self.config.image_token_id
            if self.config.video_token_id is not None:
                vision_mask = vision_mask | (
                    input_ids == self.config.video_token_id
                )
        else:
            image_token_embed = self.get_input_embeddings()(
                torch.tensor(
                    self.config.image_token_id,
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
            )
            vision_mask = (inputs_embeds == image_token_embed).all(-1)
            if self.config.video_token_id is not None:
                video_token_embed = self.get_input_embeddings()(
                    torch.tensor(
                        self.config.video_token_id,
                        dtype=torch.long,
                        device=inputs_embeds.device,
                    )
                )
                vision_mask = vision_mask | (
                    inputs_embeds == video_token_embed
                ).all(-1)
        return vision_mask.to(dtype=torch.bool).contiguous()

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[Cache] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            pixel_values: Optional[torch.Tensor] = None,
            pixel_values_videos: Optional[torch.FloatTensor] = None,
            image_grid_thw: Optional[torch.LongTensor] = None,
            video_grid_thw: Optional[torch.LongTensor] = None,
            pixel_position_ids: Optional[torch.LongTensor] = None,
            pixel_fine_grid_thw: Optional[torch.LongTensor] = None,
            mm_token_type_ids: Optional[torch.IntTensor] = None,
            cache_position: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            qb_route_group: Optional[torch.Tensor] = None,
            **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Exactly one of input_ids or inputs_embeds must be specified")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        decoder_modality_id = self.build_decoder_modality_id(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        qb_route_group = self.build_qb_route_group(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            qb_route_group=qb_route_group,
        )
        ple_input_ids = input_ids
        past_ple_state = bool(
            past_key_values is not None
            and getattr(past_key_values, "ple_token_states", {})
        )
        if input_ids is not None and not past_ple_state:
            ple_input_ids = _build_sglang_ple_input_ids(
                input_ids,
                image_token_id=int(self.config.image_token_id),
                pixel_values=pixel_values,
                image_grid_thw=(
                    pixel_fine_grid_thw
                    if pixel_fine_grid_thw is not None
                    else image_grid_thw
                ),
                video_token_id=getattr(self.config, "video_token_id", None),
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                policy=getattr(
                    self.config, "ple_multimodal_policy", "qwen_pad_value"
                ),
                eos_token_id=int(self.config.ple_eos_token_id),
            )

        # ── 视觉编码 ──────────────────────────────────────────────────────────
        if pixel_values is not None:
            image_out = self.get_image_features(
                pixel_values,
                image_grid_thw,
                pixel_position_ids=pixel_position_ids,
                pixel_fine_grid_thw=pixel_fine_grid_thw,
            )
            image_embeds = torch.cat(image_out.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_out = self.get_image_features(pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_out.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        mm_token_type_ids = self._canonicalize_mm_token_type_ids(
            input_ids=input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
        )

        # ── 计算 3D MRoPE 位置 ID ─────────────────────────────────────────────
        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        # ── LLM 前向 ─────────────────────────────────────────────────────────
        return self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            use_cache=use_cache,
            modality_id=decoder_modality_id,
            qb_route_group=qb_route_group,
            ple_input_ids=ple_input_ids,
            **kwargs,
        )


# ──────────────────────────────────────────────────────────────────────────────
# 顶层 CausalLM 模型
# ──────────────────────────────────────────────────────────────────────────────

class YoutuVLMoEForConditionalGeneration(PreTrainedModel, GenerationMixin):
    """
    UTU-VL MoE 多模态生成模型。
    """

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    config_class = YoutuVLMoEConfig
    _tied_weights_keys = []
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = [
        "YoutuVLDecoderLayer",
        "Qwen3VLVisionBlock",
        "NativeVisualEmbedder",
        "NativeConvBlock",
    ]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_attention_backend = False
    _no_placement_params = [
        "ple.ple_embedding.engram_embedding.weight",
        "ple.ple_embedding.engram_embedding.scale",
    ]

    def __init__(self, config: YoutuVLMoEConfig):
        config._attn_implementation_internal = getattr(
            config, "mla_attn_implementation", "flash_attention_2"
        )
        super().__init__(config)
        self.model = YoutuVLMoEModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    @can_return_tuple
    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[Cache] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            pixel_values: Optional[torch.Tensor] = None,
            pixel_values_videos: Optional[torch.FloatTensor] = None,
            image_grid_thw: Optional[torch.LongTensor] = None,
            video_grid_thw: Optional[torch.LongTensor] = None,
            pixel_position_ids: Optional[torch.LongTensor] = None,
            pixel_fine_grid_thw: Optional[torch.LongTensor] = None,
            mm_token_type_ids: Optional[torch.IntTensor] = None,
            cache_position: Optional[torch.LongTensor] = None,
            logits_to_keep: Union[int, torch.Tensor] = 0,
            use_cache: Optional[bool] = None,
            qb_route_group: Optional[torch.Tensor] = None,
            **kwargs,
    ) -> CausalLMOutputWithPast:
        # ``use_cache`` is serialized in config.json.  Use a True fallback for
        # already-converted artifacts that still contain an older custom
        # configuration class from before Transformers 5 stopped materializing
        # arbitrary kwargs as attributes.
        use_cache = use_cache if use_cache is not None else getattr(
            self.config, "use_cache", True
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            pixel_position_ids=pixel_position_ids,
            pixel_fine_grid_thw=pixel_fine_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            cache_position=cache_position,
            use_cache=use_cache,
            qb_route_group=qb_route_group,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=None,
            attention_mask=None,
            inputs_embeds=None,
            cache_position=None,
            position_ids=None,
            use_cache=True,
            pixel_values=None,
            pixel_values_videos=None,
            image_grid_thw=None,
            video_grid_thw=None,
            pixel_position_ids=None,
            pixel_fine_grid_thw=None,
            mm_token_type_ids=None,
            qb_route_group=None,
            is_first_iteration=False,
            **kwargs,
    ):
        # Do not instantiate the KDA hybrid cache before calling the base
        # prepare helper on the first prefill step: some transformers versions
        # treat any non-None cache as a decode step and may slice input_ids.
        # YoutuVLMoETextModel.forward creates YoutuVLDynamicCache for the prefill
        # when use_cache=True; subsequent decode calls receive that cache here.
        try:
            _past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        except Exception:
            _past_seen = 0
        _is_decode = _past_seen > 0

        extra = dict(kwargs)
        try:
            import inspect as _inspect
            base_sig = _inspect.signature(super().prepare_inputs_for_generation)
            if "is_first_iteration" in base_sig.parameters:
                extra["is_first_iteration"] = is_first_iteration
        except Exception:
            pass

        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            pixel_position_ids=pixel_position_ids,
            pixel_fine_grid_thw=pixel_fine_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            **extra,
        )
        if past_key_values is not None:
            # Some transformers versions only special-case Cache subclasses.
            # Preserve our KDA hybrid cache explicitly.
            model_inputs["past_key_values"] = past_key_values
        model_inputs["use_cache"] = use_cache
        if qb_route_group is not None:
            model_inputs["qb_route_group"] = qb_route_group

        if _is_decode:
            # ── Decode step ────────────────────────────────────────────────
            if use_cache:
                model_inputs["pixel_values"] = None
                model_inputs["pixel_values_videos"] = None
            model_inputs["image_grid_thw"] = None
            model_inputs["video_grid_thw"] = None
            model_inputs["pixel_position_ids"] = None
            model_inputs["pixel_fine_grid_thw"] = None
            model_inputs["mm_token_type_ids"] = None

            batch_size = input_ids.shape[0]
            device = input_ids.device

            step_ids = model_inputs.get("input_ids", input_ids)
            step_len = int(step_ids.shape[1]) if step_ids is not None and step_ids.ndim == 2 else 1
            decode_cache_position = torch.arange(
                _past_seen, _past_seen + step_len, device=device, dtype=torch.long
            )
            model_inputs["cache_position"] = decode_cache_position

            if self.model.rope_deltas is not None:
                delta = self.model.rope_deltas.to(device)
                if delta.ndim == 1:
                    delta = delta.view(-1, 1)
                if delta.shape[0] != batch_size:
                    if batch_size % delta.shape[0] != 0:
                        raise RuntimeError(
                            f"rope_deltas batch mismatch: {delta.shape[0]} vs {batch_size}"
                        )
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                delta = delta.view(1, batch_size, 1).long()
            else:
                delta = torch.zeros((1, batch_size, 1), device=device, dtype=torch.long)

            base_pos = decode_cache_position.view(1, 1, step_len).expand(3, batch_size, step_len)
            model_inputs["position_ids"] = base_pos + delta
        else:
            # ── Prefill step ───────────────────────────────────────────────
            _ids = input_ids

            mm_token_type_ids = self.model._canonicalize_mm_token_type_ids(
                input_ids=_ids,
                mm_token_type_ids=mm_token_type_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
            )

            has_vision = (
                    _ids is not None
                    and mm_token_type_ids is not None
                    and (image_grid_thw is not None or video_grid_thw is not None)
            )
            if has_vision:
                vision_positions, rope_deltas = self.model.get_rope_index(
                    _ids,
                    mm_token_type_ids=mm_token_type_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                )
                self.model.rope_deltas = rope_deltas
                model_inputs["position_ids"] = vision_positions
            else:
                _pos_2d = model_inputs.get("position_ids")
                if _pos_2d is None:
                    seq_len = input_ids.shape[1]
                    _pos_2d = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(
                        input_ids.shape[0], -1
                    )
                model_inputs["position_ids"] = _pos_2d[None, ...].expand(3, -1, -1).clone()
                self.model.rope_deltas = torch.zeros(
                    input_ids.shape[0], 1, dtype=torch.long, device=input_ids.device
                )

        return model_inputs


__all__ = [
    "YoutuVLMoEConfig",
    "YoutuVLMoEForConditionalGeneration",
    "YoutuVLMoEModel",
    "YoutuVLMoETextModel",
]
