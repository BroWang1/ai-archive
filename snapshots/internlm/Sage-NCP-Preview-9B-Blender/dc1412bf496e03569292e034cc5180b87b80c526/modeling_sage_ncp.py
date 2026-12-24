"""SageNCP for Transformers.

The encoder, concept predictor and decoder share a full-prefix generation
path. Concept vectors use raw logits and MLA uses YaRN positional encoding.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_sage_ncp import SageNCPConfig, validate_yarn

try:  # Optional for CPU/local-only model loading.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CUDA inference dependency
    triton = None
    tl = None


# BF16 normalization kernels used by the Transformers reference.
if triton is not None:

    @triton.jit
    def _general_norm(
        x_ptr,
        weight_ptr,
        output_ptr,
        eps: tl.constexpr,
        width: tl.constexpr,
        vector: tl.constexpr,
    ):
        row = tl.program_id(0)
        lane = tl.arange(0, 32)
        acc = tl.full((32,), 0, tl.float32)
        for chunk in tl.static_range(width // (32 * vector)):
            for element in tl.static_range(vector):
                offset = lane * vector + chunk * 32 * vector + element
                value = tl.load(x_ptr + row * width + offset).to(tl.float32)
                acc = tl.fma(value, value, acc)
        for step in tl.static_range(5):
            acc = acc + tl.gather(acc, lane ^ (1 << step), 0)
        reciprocal_std = tl.rsqrt(tl.fma(acc, 1.0 / width, eps))
        for chunk in tl.static_range(width // (32 * vector)):
            for element in tl.static_range(vector):
                offset = lane * vector + chunk * 32 * vector + element
                value = tl.load(x_ptr + row * width + offset).to(tl.float32)
                gamma = tl.load(weight_ptr + offset).to(tl.float32) + 1.0
                tl.store(
                    output_ptr + row * width + offset,
                    (reciprocal_std * value) * gamma,
                )


    @triton.jit
    def _tuned_norm(
        x_ptr,
        weight_ptr,
        output_ptr,
        eps: tl.constexpr,
        width: tl.constexpr,
    ):
        row = tl.program_id(0)
        lane = tl.arange(0, 32)
        mean = tl.full((32,), 0, tl.float32)
        for chunk in tl.static_range(width // 256):
            for element in tl.static_range(8):
                offset = lane * 8 + chunk * 256 + element
                mean += tl.load(x_ptr + row * width + offset).to(tl.float32)
        for step in tl.static_range(5):
            mean = mean + tl.gather(mean, lane ^ (1 << step), 0)
        mean *= 1.0 / width
        second_moment = tl.full((32,), 0, tl.float32)
        for chunk in tl.static_range(width // 256):
            for element in tl.static_range(8):
                offset = lane * 8 + chunk * 256 + element
                delta = (
                    tl.load(x_ptr + row * width + offset).to(tl.float32) - mean
                )
                second_moment = tl.fma(delta, delta, second_moment)
        for step in tl.static_range(5):
            second_moment = second_moment + tl.gather(
                second_moment, lane ^ (1 << step), 0
            )
        reciprocal_std = tl.rsqrt(
            tl.fma(second_moment, 1.0 / width, mean * mean) + eps
        )
        for chunk in tl.static_range(width // 256):
            for element in tl.static_range(8):
                offset = lane * 8 + chunk * 256 + element
                value = tl.load(x_ptr + row * width + offset).to(tl.float32)
                gamma = tl.load(weight_ptr + offset).to(tl.float32) + 1.0
                tl.store(
                    output_ptr + row * width + offset,
                    (reciprocal_std * value) * gamma,
                )


def zero_rmsnorm_cuda(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Match TE 2.14.1 zero-centered BF16 RMSNorm for validated widths."""

    if triton is None:
        raise RuntimeError("CUDA RMSNorm requires the pinned Triton runtime")
    width = x.shape[-1]
    rows = x.numel() // width
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or width not in (128, 512, 1536, 4096)
    ):
        raise ValueError(
            "native RMSNorm is pinned to CUDA BF16 widths 128/512/1536/4096"
        )
    x = x.contiguous()
    weight = weight.contiguous()
    output = torch.empty_like(x)
    # Q-rank 1536 and GDN width 128 have no tuned launcher.  The aligned
    # 512/4096 paths use TE's two-pass tuned reduction when rows are /4.
    if width in (512, 4096) and rows % 4 == 0:
        _tuned_norm[(rows,)](x, weight, output, eps, width, num_warps=1)
    else:
        vector = 4 if width == 128 else 8
        _general_norm[(rows,)](
            x, weight, output, eps, width, vector, num_warps=1
        )
    return output


def yarn_frequencies(config, device):
    s = validate_yarn(config.rope_parameters)
    width = int(config.qk_pos_emb_head_dim * config.mla_rotary_percent)
    base = float(config.rotary_base)
    if width <= 0 or width % 2 or not math.isfinite(base) or base <= 1:
        raise ValueError('invalid YaRN rotary dimension/base')
    power = base ** (torch.arange(0, width, 2, dtype=torch.float32, device=device) / width)
    extra, inter = 1.0 / power, 1.0 / (s['factor'] * power)
    correction = lambda rotations: width * math.log(s['original_max_position_embeddings'] / (rotations * 2 * math.pi)) / (2 * math.log(base))
    low, high = correction(s['beta_fast']), correction(s['beta_slow'])
    if s.get('truncate', True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, width - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(width // 2, dtype=torch.float32, device=device) - low) / (high - low)).clamp(0, 1)
    # Match the inspected export's operation order, including the double
    # subtraction in FP32. Algebraic simplification can alter a rounding edge.
    extrapolation_weight = 1 - ramp
    inv_freq = extra if s['factor'] == 1.0 else inter * (1 - extrapolation_weight) + extra * extrapolation_weight
    return inv_freq, float(s['attention_factor'])


class YaRNRotary(nn.Module):
    """Reference calculation first; optional precomputed table is opt-in."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        scaling = validate_yarn(config.rope_parameters)
        self.attention_scale_multiplier = 1.0
        self.amplitude = scaling['attention_factor']
        self.register_buffer('_inv_freq', None, persistent=False)
        self.register_buffer('_cos', None, persistent=False)
        self.register_buffer('_sin', None, persistent=False)

    def _apply(self, fn, recurse=True):
        # nn.Module.to(bfloat16) must not silently quantize the FP32 frequency
        # grid. Invalidate derived tables; prepare them again on the final
        # device/dtype (the serving loader does so after loading the weights).
        self._inv_freq = self._cos = self._sin = None
        return super()._apply(fn, recurse=recurse)

    def _angles(self, positions, dtype):
        if self._inv_freq is None or self._inv_freq.device != positions.device:
            self._inv_freq, _ = yarn_frequencies(self.config, positions.device)
        phase = positions.float().unsqueeze(-1) * self._inv_freq
        phase = torch.cat((phase, phase), dim=-1)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    def prepare_cache(self, max_tokens, *, device, dtype):
        if max_tokens <= 0 or max_tokens > self.config.max_position_embeddings:
            raise ValueError('YaRN cache exceeds configured context')
        self._cos, self._sin = self._angles(torch.arange(max_tokens, device=device), dtype)

    def forward(self, x, positions):
        width = int(self.config.qk_pos_emb_head_dim * self.config.mla_rotary_percent)
        if self._cos is not None:
            if self._cos.device != x.device or self._cos.dtype != x.dtype:
                raise ValueError('prepare the YaRN cache after moving/casting the model')
            cos, sin = self._cos[positions], self._sin[positions]
        else:
            cos, sin = self._angles(positions, x.dtype)
        part = x[..., :width]
        part = torch.cat((part[..., 0::2], part[..., 1::2]), dim=-1)
        first, second = part.chunk(2, dim=-1)
        rotated = (part * cos.unsqueeze(-2) + torch.cat((-second, first), dim=-1) * sin.unsqueeze(-2)) * self.amplitude
        return torch.cat((rotated, x[..., width:]), dim=-1)


_MAX_CROSS_MUDD_SOURCES = 25
_COMPILED_CROSS_ROUTER_CACHE: dict[tuple[int, int, str], object] = {}


def _cross_router_eager(
    current_raw: Tensor,
    norm_weight: Tensor,
    w1: Tensor,
    w2: Tensor,
    static_logits: Tensor,
    eps: float,
    num_sources: int,
    current_inv_rms: Tensor | None = None,
) -> Tensor:
    """Mirror the pinned source Cross-MUDD controller exactly."""

    scale = _effective_weight(norm_weight)
    router_hidden = (
        F.rms_norm(
            current_raw,
            (current_raw.shape[-1],),
            scale,
            eps,
        )
        if current_inv_rms is None
        else current_raw * current_inv_rms * scale
    )
    logits = F.linear(F.gelu(F.linear(router_hidden, w1)), w2)
    logits = logits + static_logits.reshape(1, 1, -1)
    return torch.softmax(
        logits.view(*current_raw.shape[:2], 4, num_sources), dim=-1
    )


def _get_compiled_cross_router(
    hidden_size: int,
    num_sources: int,
    mode: str,
):
    key = (int(hidden_size), int(num_sources), str(mode))
    compiled = _COMPILED_CROSS_ROUTER_CACHE.get(key)
    if compiled is None:

        def route(
            current_raw,
            norm_weight,
            w1,
            w2,
            static_logits,
            eps,
            current_inv_rms=None,
        ):
            return _cross_router_eager(
                current_raw,
                norm_weight,
                w1,
                w2,
                static_logits,
                eps,
                num_sources,
                current_inv_rms,
            )

        compile_kwargs = {"fullgraph": True, "dynamic": False}
        if mode.strip().lower() not in {"", "none"}:
            compile_kwargs["mode"] = mode
        compiled = torch.compile(route, **compile_kwargs)
        _COMPILED_CROSS_ROUTER_CACHE[key] = compiled
    return compiled


if triton is not None:

    @triton.jit
    def _cross_mudd_mul(a, b, bf16: tl.constexpr, fp16: tl.constexpr):
        value = a.to(tl.float32) * b.to(tl.float32)
        if bf16:
            value = value.to(tl.bfloat16).to(tl.float32)
        elif fp16:
            value = value.to(tl.float16).to(tl.float32)
        return value

    @triton.jit
    def _cross_mudd_scaled_fwd(
        weights,
        scale,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
        s12,
        s13,
        s14,
        s15,
        s16,
        s17,
        s18,
        s19,
        s20,
        s21,
        s22,
        s23,
        s24,
        out0,
        out1,
        out2,
        out3,
        nsrc: tl.constexpr,
        hidden: tl.constexpr,
        block: tl.constexpr,
        bf16: tl.constexpr,
        fp16: tl.constexpr,
    ):
        """Training-identical scaled four-role Cross-MUDD read."""

        sources = (
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            s16,
            s17,
            s18,
            s19,
            s20,
            s21,
            s22,
            s23,
            s24,
        )
        row = tl.program_id(0)
        hidden_block = tl.program_id(1)
        offsets = hidden_block * block + tl.arange(0, block)
        mask = offsets < hidden
        pointer = row * hidden + offsets
        weight_pointer = row * 4 * nsrc
        learned_scale = tl.load(scale + offsets, mask=mask, other=0)
        value0 = tl.zeros((block,), dtype=tl.float32)
        value1 = tl.zeros((block,), dtype=tl.float32)
        value2 = tl.zeros((block,), dtype=tl.float32)
        value3 = tl.zeros((block,), dtype=tl.float32)
        for source_index in tl.static_range(0, 25):
            if nsrc > source_index:
                source = tl.load(
                    sources[source_index] + pointer, mask=mask, other=0
                )
                scaled = _cross_mudd_mul(source, learned_scale, bf16, fp16)
                value0 += _cross_mudd_mul(
                    scaled,
                    tl.load(weights + weight_pointer + source_index),
                    bf16,
                    fp16,
                )
                value1 += _cross_mudd_mul(
                    scaled,
                    tl.load(weights + weight_pointer + nsrc + source_index),
                    bf16,
                    fp16,
                )
                value2 += _cross_mudd_mul(
                    scaled,
                    tl.load(
                        weights + weight_pointer + 2 * nsrc + source_index
                    ),
                    bf16,
                    fp16,
                )
                value3 += _cross_mudd_mul(
                    scaled,
                    tl.load(
                        weights + weight_pointer + 3 * nsrc + source_index
                    ),
                    bf16,
                    fp16,
                )
        tl.store(out0 + pointer, value0, mask=mask)
        tl.store(out1 + pointer, value1, mask=mask)
        tl.store(out2 + pointer, value2, mask=mask)
        tl.store(out3 + pointer, value3, mask=mask)

    @triton.jit
    def _cross_mudd_post_gate_residual_fwd(
        update,
        current,
        post_scale,
        gate,
        output,
        hidden: tl.constexpr,
        block: tl.constexpr,
        eps: tl.constexpr,
        bf16: tl.constexpr,
        fp16: tl.constexpr,
    ):
        """Training-identical PostNorm, scalar gate, and residual update."""

        row = tl.program_id(0)
        offsets = tl.arange(0, block)
        mask = offsets < hidden
        pointer = row * hidden + offsets
        value = tl.load(update + pointer, mask=mask, other=0).to(tl.float32)
        current_value = tl.load(current + pointer, mask=mask, other=0).to(
            tl.float32
        )
        gamma = tl.load(post_scale + offsets, mask=mask, other=0)
        gate_value = tl.load(gate)
        inverse_rms = tl.rsqrt(tl.sum(value * value, axis=0) / hidden + eps)
        normalized = _cross_mudd_mul(
            value * inverse_rms, gamma, bf16, fp16
        )
        gated = _cross_mudd_mul(normalized, gate_value, bf16, fp16)
        tl.store(output + pointer, current_value + gated, mask=mask)

    @triton.jit
    def _cross_mudd_dual_post_gate_residual_fwd(
        update0,
        update1,
        current,
        post_scale0,
        post_scale1,
        gate0,
        gate1,
        output,
        hidden: tl.constexpr,
        block: tl.constexpr,
        eps0: tl.constexpr,
        eps1: tl.constexpr,
        bf16: tl.constexpr,
        fp16: tl.constexpr,
    ):
        """Training-identical pair of decoder Cross-MUDD residual updates."""

        row = tl.program_id(0)
        offsets = tl.arange(0, block)
        mask = offsets < hidden
        pointer = row * hidden + offsets
        value0 = tl.load(update0 + pointer, mask=mask, other=0).to(tl.float32)
        value1 = tl.load(update1 + pointer, mask=mask, other=0).to(tl.float32)
        current_value = tl.load(current + pointer, mask=mask, other=0).to(
            tl.float32
        )
        gamma0 = tl.load(post_scale0 + offsets, mask=mask, other=0)
        gamma1 = tl.load(post_scale1 + offsets, mask=mask, other=0)
        gate_value0 = tl.load(gate0)
        gate_value1 = tl.load(gate1)
        inverse_rms0 = tl.rsqrt(
            tl.sum(value0 * value0, axis=0) / hidden + eps0
        )
        inverse_rms1 = tl.rsqrt(
            tl.sum(value1 * value1, axis=0) / hidden + eps1
        )
        normalized0 = _cross_mudd_mul(
            value0 * inverse_rms0, gamma0, bf16, fp16
        )
        normalized1 = _cross_mudd_mul(
            value1 * inverse_rms1, gamma1, bf16, fp16
        )
        gated0 = _cross_mudd_mul(normalized0, gate_value0, bf16, fp16)
        gated1 = _cross_mudd_mul(normalized1, gate_value1, bf16, fp16)
        intermediate = current_value + gated0
        if bf16:
            intermediate = intermediate.to(tl.bfloat16).to(tl.float32)
        elif fp16:
            intermediate = intermediate.to(tl.float16).to(tl.float32)
        tl.store(output + pointer, intermediate + gated1, mask=mask)


def _triton_cross_mudd_streams(
    weights: Tensor,
    candidate_pool: tuple[Tensor, ...],
    source_scale: Tensor,
    post_scale: Tensor,
    gates: Tensor,
    streams: tuple[Tensor, Tensor, Tensor, Tensor],
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run the pinned source's forward-only fused Cross-MUDD kernels."""

    if triton is None or not weights.is_cuda:
        raise RuntimeError("Triton Cross-MUDD parity requires CUDA and triton")
    if not 2 <= len(candidate_pool) <= _MAX_CROSS_MUDD_SOURCES:
        raise ValueError("unsupported Cross-MUDD source count")
    shape = candidate_pool[0].shape
    hidden = shape[-1]
    nsrc = len(candidate_pool)
    unit_sources = tuple(
        (
            source
            * torch.rsqrt(
                source.float().square().mean(dim=-1, keepdim=True) + eps
            ).to(source.dtype)
        )
        .reshape(-1, hidden)
        .contiguous()
        for source in candidate_pool
    )
    return _triton_cross_mudd_unit_streams(
        weights,
        unit_sources,
        source_scale,
        post_scale,
        gates,
        streams,
        eps,
        output_shape=shape,
    )


def _triton_cross_mudd_unit_streams(
    weights: Tensor,
    unit_sources: tuple[Tensor, ...],
    source_scale: Tensor,
    post_scale: Tensor,
    gates: Tensor,
    streams: tuple[Tensor, Tensor, Tensor, Tensor],
    eps: float,
    *,
    output_shape: torch.Size | tuple[int, ...] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fuse Cross-MUDD mix/post after source normalization is complete.

    This boundary is useful for serving batches: the source RMS reduction can
    retain each request's accepted row shape, while the row-independent Triton
    mix/post kernels consume a packed same-width batch.  The public wrapper
    above keeps its original behavior by normalizing first and delegating here.
    """

    if triton is None or not weights.is_cuda:
        raise RuntimeError("Triton Cross-MUDD parity requires CUDA and triton")
    if not 2 <= len(unit_sources) <= _MAX_CROSS_MUDD_SOURCES:
        raise ValueError("unsupported Cross-MUDD source count")
    shape = tuple(output_shape or unit_sources[0].shape)
    hidden = shape[-1]
    nsrc = len(unit_sources)
    expected_values = math.prod(shape)
    for source in unit_sources:
        if source.numel() != expected_values:
            raise ValueError("normalized Cross-MUDD source shapes differ")
    if any(stream.numel() != expected_values for stream in streams):
        raise ValueError("Cross-MUDD stream shapes differ")
    unit_sources = tuple(
        source.reshape(-1, hidden).contiguous() for source in unit_sources
    )
    weight_matrix = weights.reshape(-1, 4, nsrc).contiguous()
    if weight_matrix.shape[0] * hidden != expected_values:
        raise ValueError("Cross-MUDD weights do not match packed rows")
    source_pointers = unit_sources + (unit_sources[0],) * (
        _MAX_CROSS_MUDD_SOURCES - nsrc
    )
    mixed = tuple(torch.empty_like(unit_sources[0]) for _ in range(4))
    mix_block = min(256, triton.next_power_of_2(hidden))
    _cross_mudd_scaled_fwd[
        (weight_matrix.shape[0], triton.cdiv(hidden, mix_block))
    ](
        weight_matrix,
        source_scale.contiguous(),
        *source_pointers,
        *mixed,
        nsrc=nsrc,
        hidden=hidden,
        block=mix_block,
        bf16=weights.dtype == torch.bfloat16,
        fp16=weights.dtype == torch.float16,
        num_warps=4,
    )
    stream_matrices = tuple(
        stream.reshape(-1, hidden).contiguous() for stream in streams
    )
    outputs = tuple(torch.empty_like(unit_sources[0]) for _ in range(4))
    post_block = triton.next_power_of_2(hidden)
    for role in range(4):
        _cross_mudd_post_gate_residual_fwd[(weight_matrix.shape[0],)](
            mixed[role],
            stream_matrices[role],
            post_scale[role].contiguous(),
            gates[role].contiguous(),
            outputs[role],
            hidden=hidden,
            block=post_block,
            eps=eps,
            bf16=weights.dtype == torch.bfloat16,
            fp16=weights.dtype == torch.float16,
            num_warps=8,
        )
    return tuple(output.reshape(shape) for output in outputs)  # type: ignore[return-value]


def _triton_dual_cross_mudd_streams(
    weights0: Tensor,
    candidate_pool0: tuple[Tensor, ...],
    source_scale0: Tensor,
    post_scale0: Tensor,
    gates0: Tensor,
    eps0: float,
    weights1: Tensor,
    candidate_pool1: tuple[Tensor, ...],
    source_scale1: Tensor,
    post_scale1: Tensor,
    gates1: Tensor,
    eps1: float,
    streams: tuple[Tensor, Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run the pinned source's fused pair of decoder Cross-MUDD routes."""

    if triton is None or not weights0.is_cuda:
        raise RuntimeError("Triton dual Cross-MUDD parity requires CUDA and triton")
    if not 2 <= len(candidate_pool0) <= _MAX_CROSS_MUDD_SOURCES:
        raise ValueError("unsupported first Cross-MUDD source count")
    if not 2 <= len(candidate_pool1) <= _MAX_CROSS_MUDD_SOURCES:
        raise ValueError("unsupported second Cross-MUDD source count")
    shape = candidate_pool0[0].shape
    if candidate_pool1[0].shape != shape:
        raise ValueError("dual Cross-MUDD candidate banks have different shapes")
    hidden = shape[-1]

    def prepare_sources(candidate_pool: tuple[Tensor, ...], eps: float):
        return tuple(
            (
                source
                * torch.rsqrt(
                    source.float().square().mean(dim=-1, keepdim=True) + eps
                ).to(source.dtype)
            )
            .reshape(-1, hidden)
            .contiguous()
            for source in candidate_pool
        )

    unit_sources0 = prepare_sources(candidate_pool0, eps0)
    unit_sources1 = prepare_sources(candidate_pool1, eps1)
    nsrc0 = len(unit_sources0)
    nsrc1 = len(unit_sources1)
    weight_matrix0 = weights0.reshape(-1, 4, nsrc0).contiguous()
    weight_matrix1 = weights1.reshape(-1, 4, nsrc1).contiguous()
    source_pointers0 = unit_sources0 + (unit_sources0[0],) * (
        _MAX_CROSS_MUDD_SOURCES - nsrc0
    )
    source_pointers1 = unit_sources1 + (unit_sources1[0],) * (
        _MAX_CROSS_MUDD_SOURCES - nsrc1
    )
    mixed0 = tuple(torch.empty_like(unit_sources0[0]) for _ in range(4))
    mixed1 = tuple(torch.empty_like(unit_sources1[0]) for _ in range(4))
    mix_block = min(256, triton.next_power_of_2(hidden))
    _cross_mudd_scaled_fwd[
        (weight_matrix0.shape[0], triton.cdiv(hidden, mix_block))
    ](
        weight_matrix0,
        source_scale0.contiguous(),
        *source_pointers0,
        *mixed0,
        nsrc=nsrc0,
        hidden=hidden,
        block=mix_block,
        bf16=weights0.dtype == torch.bfloat16,
        fp16=weights0.dtype == torch.float16,
        num_warps=4,
    )
    _cross_mudd_scaled_fwd[
        (weight_matrix1.shape[0], triton.cdiv(hidden, mix_block))
    ](
        weight_matrix1,
        source_scale1.contiguous(),
        *source_pointers1,
        *mixed1,
        nsrc=nsrc1,
        hidden=hidden,
        block=mix_block,
        bf16=weights1.dtype == torch.bfloat16,
        fp16=weights1.dtype == torch.float16,
        num_warps=4,
    )

    stream_matrices = tuple(
        stream.reshape(-1, hidden).contiguous() for stream in streams
    )
    outputs = tuple(torch.empty_like(unit_sources0[0]) for _ in range(4))
    post_block = triton.next_power_of_2(hidden)
    for role in range(4):
        _cross_mudd_dual_post_gate_residual_fwd[(weight_matrix0.shape[0],)](
            mixed0[role],
            mixed1[role],
            stream_matrices[role],
            post_scale0[role].contiguous(),
            post_scale1[role].contiguous(),
            gates0[role].contiguous(),
            gates1[role].contiguous(),
            outputs[role],
            hidden=hidden,
            block=post_block,
            eps0=eps0,
            eps1=eps1,
            bf16=weights0.dtype == torch.bfloat16,
            fp16=weights0.dtype == torch.float16,
            num_warps=8,
        )
    return tuple(output.reshape(shape) for output in outputs)  # type: ignore[return-value]


def _effective_weight(weight: Tensor) -> Tensor:
    """Megatron/TE zero-centered gamma stores ``effective - 1``."""

    return weight + 1.0


def _numerics_enabled(name: str) -> bool:
    return os.environ.get(name, "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _eager_zero_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (y * _effective_weight(weight).float()).to(x.dtype)


def _zero_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    # A global TE replacement is not training-identical for this architecture:
    # GDN, MLA, fused MLP and stack-final norms each have their own pinned
    # execution path below.  Keep this broad compatibility path opt-in.
    if x.is_cuda and os.environ.get(
        "SAGE_NCP_TE_RMS", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}:
        return zero_rmsnorm_cuda(x, weight, eps)
    if os.environ.get("SAGE_NCP_TORCH_RMS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        # The pinned MUDD row-sliced projections normalize their routed inputs
        # with F.rms_norm before the section GEMMs.  Keep this as a diagnostic
        # switch until end-to-end parity selects the final default.
        return F.rms_norm(
            x,
            (weight.numel(),),
            _effective_weight(weight),
            eps,
        )
    return _eager_zero_rms_norm(x, weight, eps)


def _mudd_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Match MuddRMSNorm's native ``torch.nn.functional.rms_norm`` path."""

    if not _numerics_enabled("SAGE_NCP_MUDD_RMS"):
        return _eager_zero_rms_norm(x, weight, eps)
    return F.rms_norm(
        x,
        (weight.numel(),),
        _effective_weight(weight),
        eps,
    )


def _te_zero_rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Run Transformer Engine's native zero-centered RMSNorm kernel.

    The training GDN applies ``transformer_engine.pytorch.RMSNorm`` to the
    delta-rule output immediately before the SiLU gate.  Calling TE's low-level
    kernel here keeps the exported parameter name unchanged while reproducing
    that one training-time operator exactly.  This path is deliberately scoped
    to the GDN output norm; enabling a TE-like replacement for every RMSNorm
    changes unrelated branches and has already been ruled out by parity tests.
    """

    if not x.is_cuda:
        raise RuntimeError("Transformer Engine RMSNorm parity requires CUDA")
    try:
        # Importing the package first registers its bundled ``wheel_lib``
        # directory, where the pybind extension is installed in the pinned
        # training environment.
        import transformer_engine  # noqa: F401
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.constants import TE_DType
    except ImportError as error:  # pragma: no cover - cluster CUDA dependency
        raise RuntimeError(
            "SAGE_NCP_GDN_TE_OUT_NORM requires Transformer Engine"
        ) from error

    shape = x.shape
    matrix = x.contiguous().view(-1, shape[-1])
    result = tex.rmsnorm_fwd(
        matrix,
        weight.contiguous().view(-1),
        float(eps),
        None,
        None,
        TE_DType[matrix.dtype],
        0,
        True,
    )
    output = result[0] if isinstance(result, (tuple, list)) else result
    return output.view(shape)


class ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        return _zero_rms_norm(x, self.weight, self.eps)


class MuddRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        return _mudd_rms_norm(x, self.weight, self.eps)


def _unit_l2_cuda(x: Tensor) -> Tensor:
    import triton
    from fla.modules.l2norm import l2norm_fwd_kernel

    shape = x.shape
    matrix = x.contiguous().view(-1, shape[-1])
    rows, width = matrix.shape
    if width != 128:
        raise ValueError("validated CUDA L2 policy requires 128-wide heads")
    output = torch.empty_like(matrix)
    reciprocal_std = torch.empty(rows, dtype=torch.float32, device=x.device)
    l2norm_fwd_kernel.fn[(triton.cdiv(rows, 32),)](
        x=matrix,
        y=output,
        rstd=reciprocal_std,
        eps=1.0e-6,
        T=rows,
        D=width,
        BD=128,
        NB=triton.cdiv(rows, 2048 * 32),
        BT=32,
        num_warps=4,
        num_stages=3,
    )
    return output.view(shape)


def _unit_l2(x: Tensor) -> Tensor:
    if x.is_cuda and _numerics_enabled("SAGE_NCP_FLA_L2"):
        return _unit_l2_cuda(x)
    return (
        x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1.0e-6)
    ).to(x.dtype)


def _fused_swiglu_reference(gate: Tensor, up: Tensor) -> Tensor:
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


@lru_cache(maxsize=1)
def _fla_gdn_kernels():
    try:
        if any(
            version(package) != "0.5.1"
            for package in ("flash-linear-attention", "fla-core")
        ):
            raise ImportError("FLA version differs from the pinned training runtime")
        from fla.modules.convolution import causal_conv1d
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except (ImportError, PackageNotFoundError) as error:  # pragma: no cover
        raise RuntimeError(
            "CUDA SageNCP GDN requires flash-linear-attention; "
            "the torch recurrence is intentionally limited to CPU parity tests"
        ) from error
    return causal_conv1d, chunk_gated_delta_rule


@lru_cache(maxsize=1)
def _flash_attention_kernel():
    try:
        if version("flash-attn-3") != "3.0.0":
            raise ImportError(
                "FlashAttention-3 version differs from the training runtime"
            )
        try:
            from flash_attn_3.flash_attn_interface import flash_attn_func
        except ModuleNotFoundError as error:
            if error.name != "flash_attn_3.flash_attn_interface":
                raise
            # The stable-ABI FA3 source wheel exports the Python interface at
            # top level and only its _C extension inside flash_attn_3. Keep the
            # same pinned FA3 version; this is not an FA2/SDPA fallback.
            from flash_attn_interface import flash_attn_func
    except (ImportError, PackageNotFoundError) as error:  # pragma: no cover
        raise RuntimeError(
            "CUDA MLA requires the pinned flash-attn-3==3.0.0 runtime"
        ) from error
    return flash_attn_func


def _delta_rule_reference(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor
) -> Tensor:
    """Small-input FP32 oracle matching the causal gated-delta recurrence."""

    state = torch.zeros(
        q.shape[0],
        q.shape[2],
        q.shape[3],
        v.shape[3],
        device=q.device,
        dtype=torch.float32,
    )
    outputs = []
    for index in range(q.shape[1]):
        state = state * g[:, index].float().exp()[..., None, None]
        key = k[:, index].float()
        residual = v[:, index].float() - torch.einsum("bhk,bhkv->bhv", key, state)
        state = (
            state
            + key[..., None]
            * (residual * beta[:, index].float()[..., None])[..., None, :]
        )
        outputs.append(
            torch.einsum(
                "bhk,bhkv->bhv",
                q[:, index].float() / math.sqrt(q.shape[-1]),
                state,
            )
        )
    return torch.stack(outputs, dim=1).to(v.dtype)


class MUDDGatedDeltaNet(nn.Module):
    """GDN whose semantic projection rows read independent Q/K/V streams."""

    def __init__(self, config: SageNCPConfig) -> None:
        super().__init__()
        self.config = config
        self.key_width = config.linear_num_key_heads * config.linear_key_head_dim
        self.value_width = config.linear_num_value_heads * config.linear_value_head_dim
        self.in_proj = nn.Linear(
            config.hidden_size,
            2 * self.key_width
            + 2 * self.value_width
            + 2 * config.linear_num_value_heads,
            bias=False,
        )
        self.conv1d = nn.Conv1d(
            2 * self.key_width + self.value_width,
            2 * self.key_width + self.value_width,
            config.linear_conv_kernel_dim,
            groups=2 * self.key_width + self.value_width,
            padding=config.linear_conv_kernel_dim - 1,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(config.linear_num_value_heads))
        self.dt_bias = nn.Parameter(torch.zeros(config.linear_num_value_heads))
        self.out_norm = ZeroCenteredRMSNorm(
            config.linear_value_head_dim, config.layernorm_epsilon
        )
        self.out_proj = nn.Linear(self.value_width, config.hidden_size, bias=False)

    @property
    def split_sizes(self) -> tuple[int, ...]:
        c = self.config
        return (
            self.key_width,
            self.key_width,
            self.value_width,
            self.value_width,
            c.linear_num_value_heads,
            c.linear_num_value_heads,
        )

    def _routed_projection(
        self, q_input: Tensor, k_input: Tensor, v_input: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        weights = self.in_proj.weight.split(self.split_sizes, dim=0)
        # Training ownership: Q owns query/z/beta/alpha, K owns key, V owns value.
        query = F.linear(q_input, weights[0])
        key = F.linear(k_input, weights[1])
        value = F.linear(v_input, weights[2])
        z = F.linear(q_input, weights[3])
        beta = F.linear(q_input, weights[4])
        alpha = F.linear(q_input, weights[5])
        trace_sink = getattr(self, "_parity_trace_sink", None)
        if trace_sink is not None:
            trace_prefix = getattr(self, "_parity_trace_prefix", "encoder.00")
            trace_sink[f"{trace_prefix}.gdn_projected"] = (
                torch.cat((query, key, value, z, beta, alpha), dim=-1)
                .detach()
                .to(torch.bfloat16)
                .cpu()
            )
        return query, key, value, z, beta, alpha

    def forward(self, q_input: Tensor, k_input: Tensor, v_input: Tensor) -> Tensor:
        c = self.config
        trace_sink = getattr(self, "_parity_trace_sink", None)
        trace_prefix = getattr(self, "_parity_trace_prefix", "encoder.00")

        def trace(name: str, value: Tensor) -> None:
            if trace_sink is not None:
                trace_sink[f"{trace_prefix}.gdn_{name}"] = (
                    value.detach().to(torch.bfloat16).cpu()
                )

        def trace_layout(name: str, value: Tensor) -> None:
            if trace_sink is not None:
                trace_sink[f"{trace_prefix}.gdn_{name}_layout"] = torch.tensor(
                    (
                        *value.stride(),
                        value.storage_offset(),
                        int(value.is_contiguous()),
                    ),
                    dtype=torch.int64,
                )

        query, key, value, z, beta, alpha = self._routed_projection(
            q_input, k_input, v_input
        )
        if os.environ.get("SAGE_NCP_GDN_PACK_PROJECTION", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            # The source row-sliced projection materializes all six sections
            # in one concatenated allocation and only then takes the QKV view.
            # FLA's short-sequence convolution is sensitive to that storage
            # contract for a handful of BF16 boundary values, so retain the
            # complete projection instead of building a separate QKV tensor.
            projected = torch.cat((query, key, value, z, beta, alpha), dim=-1)
            qkv, z, beta, alpha = projected.split(
                (
                    2 * self.key_width + self.value_width,
                    self.value_width,
                    c.linear_num_value_heads,
                    c.linear_num_value_heads,
                ),
                dim=-1,
            )
        else:
            qkv = torch.cat((query, key, value), dim=-1)
        trace("preconv", qkv)
        trace("conv_weight", self.conv1d.weight.squeeze(1))
        trace_layout("preconv", qkv)
        trace_layout("conv_weight", self.conv1d.weight.squeeze(1))
        if qkv.is_cuda:
            causal_conv1d, chunk_gated_delta_rule = _fla_gdn_kernels()
            qkv, _ = causal_conv1d(
                qkv,
                self.conv1d.weight.squeeze(1),
                bias=None,
                activation="silu",
                initial_state=None,
                output_final_state=False,
                cu_seqlens=None,
            )
        else:
            qkv = F.silu(
                self.conv1d(qkv.transpose(1, 2))[..., : qkv.shape[1]]
            ).transpose(1, 2)
        trace("conv", qkv)
        # Keep an explicit post-convolution alias so the teacher/HF report can
        # distinguish the FLA boundary from later QK reshaping and L2 norm.
        trace("postconv", qkv)
        trace_layout("postconv", qkv)

        query_key, value = qkv.split((2 * self.key_width, self.value_width), dim=-1)
        query_key = query_key.reshape(
            *qkv.shape[:2],
            2 * c.linear_num_key_heads,
            c.linear_key_head_dim,
        )
        value = value.reshape(
            *qkv.shape[:2],
            c.linear_num_value_heads,
            c.linear_value_head_dim,
        )
        query_key = _unit_l2(query_key)
        query, key = query_key.split(c.linear_num_key_heads, dim=2)
        repeats = c.linear_num_value_heads // c.linear_num_key_heads
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)
        decay = -self.A_log.float().exp() * F.softplus(alpha.float() + self.dt_bias)
        beta = beta.sigmoid()
        trace("q", query)
        trace("k", key)
        trace("v", value)
        trace("g", decay)
        trace("beta", beta)
        trace("gate", z.reshape_as(value))
        if qkv.is_cuda:
            _, chunk_gated_delta_rule = _fla_gdn_kernels()
            chunk_gated_delta_rule = getattr(
                self, "_ncp_vllm029_chunk_rule", chunk_gated_delta_rule
            )
            output, _ = chunk_gated_delta_rule(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                g=decay.contiguous(),
                beta=beta.contiguous(),
                use_qk_l2norm_in_kernel=False,
            )
        else:
            output = _delta_rule_reference(query, key, value, decay, beta)
        trace("core", output)
        if os.environ.get("SAGE_NCP_GDN_TE_OUT_NORM", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            normalized = _te_zero_rms_norm(
                output, self.out_norm.weight, self.out_norm.eps
            )
        else:
            normalized = self.out_norm(output)
        output = (
            normalized.float() * F.silu(z.reshape_as(output).float())
        ).to(qkv.dtype)
        output = output.flatten(-2)
        trace("norm_gate", output)
        output = self.out_proj(output)
        trace("out_proj", output)
        return output


class MUDDQKNormedMLA(nn.Module):
    """QK-normalized MLA with YaRN on the positional slice."""

    def apply_rope(self, x: Tensor, positions: Tensor) -> Tensor:
        return self._ncp_rotary(x, positions)

    def attention_scale(self) -> float:
        scale = 1.0 / math.sqrt(self.config.qk_head_dim + self.config.qk_pos_emb_head_dim)
        return scale * self._ncp_rotary.attention_scale_multiplier

    def __init__(self, config: SageNCPConfig) -> None:
        super().__init__()
        self.config = config
        self._ncp_rotary = YaRNRotary(config)
        self.q_down = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(config.q_lora_rank, config.layernorm_epsilon)
        self.q_up = nn.Linear(
            config.q_lora_rank,
            config.num_attention_heads
            * (config.qk_head_dim + config.qk_pos_emb_head_dim),
            bias=False,
        )
        self.kv_down = nn.Linear(
            config.hidden_size,
            config.kv_lora_rank + config.qk_pos_emb_head_dim,
            bias=False,
        )
        self.kv_norm = ZeroCenteredRMSNorm(
            config.kv_lora_rank, config.layernorm_epsilon
        )
        self.kv_up = nn.Linear(
            config.kv_lora_rank,
            config.num_attention_heads * (config.qk_head_dim + config.v_head_dim),
            bias=False,
        )
        self.q_content_norm = nn.RMSNorm(
            config.qk_head_dim, eps=config.layernorm_epsilon
        )
        self.k_content_norm = nn.RMSNorm(
            config.qk_head_dim, eps=config.layernorm_epsilon
        )
        self.q_pos_norm = nn.RMSNorm(
            config.qk_pos_emb_head_dim, eps=config.layernorm_epsilon
        )
        self.k_pos_norm = nn.RMSNorm(
            config.qk_pos_emb_head_dim, eps=config.layernorm_epsilon
        )
        self.out_proj = nn.Linear(
            config.num_attention_heads * config.v_head_dim,
            config.hidden_size,
            bias=False,
        )

    @staticmethod
    def _te_classes():
        try:
            import transformer_engine  # noqa: F401
            from transformer_engine.pytorch import LayerNormLinear, Linear
        except ImportError as error:  # pragma: no cover - cluster CUDA dependency
            raise RuntimeError(
                "SAGE_NCP_TE_MLA_PROJ requires Transformer Engine"
            ) from error
        return Linear, LayerNormLinear

    def _te_linear(self, name: str, linear: nn.Linear, hidden: Tensor) -> Tensor:
        if not hidden.is_cuda:
            raise RuntimeError("Transformer Engine MLA parity requires CUDA")
        cache = self.__dict__.setdefault("_te_mla_modules", {})
        module = cache.get(name)
        if module is None:
            Linear, _ = self._te_classes()
            module = Linear(
                linear.in_features,
                linear.out_features,
                bias=False,
                return_bias=False,
                params_dtype=hidden.dtype,
                device=hidden.device,
            ).eval()
            module.weight = linear.weight
            cache[name] = module
        output = module(hidden)
        return output[0] if isinstance(output, (tuple, list)) else output

    def _te_norm_linear(
        self,
        name: str,
        norm: ZeroCenteredRMSNorm,
        linear: nn.Linear,
        hidden: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if not hidden.is_cuda:
            raise RuntimeError("Transformer Engine MLA parity requires CUDA")
        cache = self.__dict__.setdefault("_te_mla_modules", {})
        module = cache.get(name)
        if module is None:
            _, LayerNormLinear = self._te_classes()
            module = LayerNormLinear(
                linear.in_features,
                linear.out_features,
                eps=norm.eps,
                bias=False,
                normalization="RMSNorm",
                return_bias=False,
                return_layernorm_output=True,
                params_dtype=hidden.dtype,
                zero_centered_gamma=True,
                device=hidden.device,
            ).eval()
            module.weight = linear.weight
            module.layer_norm_weight = norm.weight
            cache[name] = module
        output, normalized = module(hidden)
        return output, normalized

    def forward(self, q_input: Tensor, k_input: Tensor, v_input: Tensor) -> Tensor:
        del v_input  # The training MLA derives both K and V from the routed K stream.
        c = self.config
        trace_sink = getattr(self, "_parity_trace_sink", None)
        trace_prefix = getattr(self, "_parity_trace_prefix", "encoder.03")

        def trace(name: str, value: Tensor) -> None:
            if trace_sink is not None:
                trace_sink[f"{trace_prefix}.mla_{name}"] = (
                    value.detach().to(torch.bfloat16).cpu()
                )

        use_te = os.environ.get("SAGE_NCP_TE_MLA_PROJ", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if use_te:
            q_down = self._te_linear("q_down", self.q_down, q_input)
            query, q_normalized = self._te_norm_linear(
                "q_up", self.q_norm, self.q_up, q_down
            )
            kv_down = self._te_linear("kv_down", self.kv_down, k_input)
            latent, key_pos = kv_down.split(
                (c.kv_lora_rank, c.qk_pos_emb_head_dim), dim=-1
            )
            kv_up, kv_normalized = self._te_norm_linear(
                "kv_up", self.kv_norm, self.kv_up, latent
            )
            trace("q_down", q_down)
            trace("q_norm", q_normalized)
            trace("q_up", query)
            trace("kv_down", kv_down)
            trace("kv_norm", kv_normalized)
            trace("kv_up", kv_up)
        else:
            query = self.q_up(self.q_norm(self.q_down(q_input)))
            latent, key_pos = self.kv_down(k_input).split(
                (c.kv_lora_rank, c.qk_pos_emb_head_dim), dim=-1
            )
            kv_up = self.kv_up(self.kv_norm(latent))
        query = query.reshape(
            *q_input.shape[:2], c.num_attention_heads, -1
        )
        key, value = (
            kv_up.reshape(*k_input.shape[:2], c.num_attention_heads, -1)
            .split((c.qk_head_dim, c.v_head_dim), dim=-1)
        )
        query_content, query_pos = query.split(
            (c.qk_head_dim, c.qk_pos_emb_head_dim), dim=-1
        )
        positions = torch.arange(q_input.shape[1], device=q_input.device).unsqueeze(0)
        query_pos = self.apply_rope(self.q_pos_norm(query_pos), positions)
        key_pos = self.apply_rope(
            self.k_pos_norm(key_pos.unsqueeze(2)), positions
        ).expand(-1, -1, c.num_attention_heads, -1)
        query = torch.cat((self.q_content_norm(query_content), query_pos), dim=-1)
        key = torch.cat((self.k_content_norm(key), key_pos), dim=-1)
        scale = self.attention_scale()
        if query.is_cuda and _numerics_enabled("SAGE_NCP_FA3"):
            output = _flash_attention_kernel()(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                softmax_scale=scale,
                causal=True,
                window_size=(-1, -1),
                num_splits=1,
                deterministic=False,
            )
        else:
            output = F.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                is_causal=True,
                scale=scale,
            ).transpose(1, 2)
        output = output.reshape(*q_input.shape[:2], -1)
        if use_te:
            output = self._te_linear("out_proj", self.out_proj, output)
            trace("out_proj", output)
            return output
        return self.out_proj(output)


class SageNCPLayer(nn.Module):
    _swiglu = staticmethod(_fused_swiglu_reference)

    def __init__(self, config: SageNCPConfig, index: int) -> None:
        super().__init__()
        self.input_norm = ZeroCenteredRMSNorm(
            config.hidden_size, config.layernorm_epsilon
        )
        self.attention = (
            MUDDQKNormedMLA(config) if index % 4 == 3 else MUDDGatedDeltaNet(config)
        )
        self.post_norm = ZeroCenteredRMSNorm(
            config.hidden_size, config.layernorm_epsilon
        )
        self.fc1 = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=False
        )
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.self_attn_output_norm = MuddRMSNorm(
            config.hidden_size, config.layernorm_epsilon
        )
        self.mlp_output_norm = MuddRMSNorm(
            config.hidden_size, config.layernorm_epsilon
        )

    def _te_mlp_fc1(self, hidden: Tensor) -> Tensor:
        """Reproduce training's fused TE RMSNorm + FC1 operation.

        Megatron fuses the pre-MLP zero-centered RMSNorm into the first
        column-parallel linear.  Keeping the two operations separate changes
        the BF16 GEMM path even when the normalized input is mathematically
        equivalent.  Build the inference-only TE module lazily so ordinary
        CPU/local-only loading still has no Transformer Engine dependency, and
        alias the already-loaded HF parameters instead of duplicating weights.
        """

        module = self.__dict__.get("_te_mlp_fc1_module")
        if module is None:
            if not hidden.is_cuda:
                raise RuntimeError("Transformer Engine fused MLP parity requires CUDA")
            try:
                import transformer_engine  # noqa: F401
                from transformer_engine.pytorch import LayerNormLinear
            except ImportError as error:  # pragma: no cover - cluster CUDA dependency
                raise RuntimeError(
                    "SAGE_NCP_TE_MLP_FC1 requires Transformer Engine"
                ) from error
            module = LayerNormLinear(
                self.fc1.in_features,
                self.fc1.out_features,
                eps=self.post_norm.eps,
                bias=False,
                normalization="RMSNorm",
                return_bias=False,
                params_dtype=hidden.dtype,
                zero_centered_gamma=True,
                device=hidden.device,
            ).eval()
            module.weight = self.fc1.weight
            module.layer_norm_weight = self.post_norm.weight
            # Deliberately bypass Module registration: the canonical state
            # remains ``post_norm.weight`` + ``fc1.weight`` and the lazy TE
            # execution wrapper must not add duplicate checkpoint keys.
            object.__setattr__(self, "_te_mlp_fc1_module", module)
        output = module(hidden)
        return output[0] if isinstance(output, (tuple, list)) else output

    def forward(self, streams: tuple[Tensor, Tensor, Tensor, Tensor]) -> Tensor:
        q_stream, k_stream, v_stream, residual = streams
        use_gdn_torch_input_norm = (
            isinstance(self.attention, MUDDGatedDeltaNet)
            and os.environ.get("SAGE_NCP_GDN_TORCH_INPUT_NORM", "1")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        use_mla_te_input_norm = (
            isinstance(self.attention, MUDDQKNormedMLA)
            and os.environ.get("SAGE_NCP_MLA_TE_INPUT_NORM", "1")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        if use_gdn_torch_input_norm:
            effective_weight = _effective_weight(self.input_norm.weight)
            q_input = F.rms_norm(
                q_stream,
                (self.input_norm.weight.numel(),),
                effective_weight,
                self.input_norm.eps,
            )
            k_input = F.rms_norm(
                k_stream,
                (self.input_norm.weight.numel(),),
                effective_weight,
                self.input_norm.eps,
            )
            v_input = F.rms_norm(
                v_stream,
                (self.input_norm.weight.numel(),),
                effective_weight,
                self.input_norm.eps,
            )
        elif use_mla_te_input_norm:
            q_input = _te_zero_rms_norm(
                q_stream, self.input_norm.weight, self.input_norm.eps
            )
            k_input = _te_zero_rms_norm(
                k_stream, self.input_norm.weight, self.input_norm.eps
            )
            v_input = _te_zero_rms_norm(
                v_stream, self.input_norm.weight, self.input_norm.eps
            )
        else:
            q_input = self.input_norm(q_stream)
            k_input = self.input_norm(k_stream)
            v_input = self.input_norm(v_stream)
        attention = self.attention(
            q_input,
            k_input,
            v_input,
        )
        attention = self.self_attn_output_norm(attention)
        hidden = residual + attention
        if os.environ.get("SAGE_NCP_TE_MLP_FC1", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            fc1 = self._te_mlp_fc1(hidden)
        else:
            fc1 = self.fc1(self.post_norm(hidden))
        gate, up = fc1.chunk(2, dim=-1)
        mlp = self.fc2(self._swiglu(gate, up))
        return hidden + self.mlp_output_norm(mlp)


class SelfMUDDRoute(nn.Module):
    def __init__(
        self,
        config: SageNCPConfig,
        layer_index: int,
        depth: int,
    ) -> None:
        super().__init__()
        zero_index = layer_index - 1
        self.num_sources = 2 + zero_index // config.self_mudd_block_size
        self.final_only_r = layer_index == depth
        self.compute_streams = 1 if self.final_only_r else 4
        router_width = self.num_sources if self.final_only_r else 4 * self.num_sources
        self.eps = config.mudd_epsilon
        self.source_norm = MuddRMSNorm(config.hidden_size, self.eps)
        self.router_norm = MuddRMSNorm(config.hidden_size, self.eps)
        self.post_norm = nn.Parameter(
            torch.full((self.compute_streams, config.hidden_size), -0.999)
        )
        self.router_w1 = nn.Linear(config.hidden_size, router_width, bias=False)
        self.router_w2 = nn.Linear(
            router_width, self.compute_streams * self.num_sources, bias=False
        )
        self.static_weight = nn.Parameter(
            torch.zeros(self.compute_streams, self.num_sources)
        )

    def forward(
        self, current_raw: Tensor, history_raw: tuple[Tensor, ...]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if len(history_raw) + 1 != self.num_sources:
            raise ValueError(
                f"Self-MUDD expected {self.num_sources - 1} history sources, "
                f"got {len(history_raw)}"
            )
        hidden = F.gelu(self.router_w1(self.router_norm(current_raw)))
        weights = self.router_w2(hidden) + self.static_weight.reshape(1, 1, -1)
        weights = weights.reshape(
            *current_raw.shape[:2], self.compute_streams, self.num_sources
        ).softmax(dim=-1)
        sources = tuple(
            self.source_norm(source) for source in (*history_raw, current_raw)
        )
        mixed = tuple(
            sum(
                source * weights[..., role, source_index : source_index + 1]
                for source_index, source in enumerate(sources)
            )
            for role in range(self.compute_streams)
        )
        outputs = tuple(
            current_raw + _mudd_rms_norm(value, self.post_norm[role], self.eps)
            for role, value in enumerate(mixed)
        )
        if self.final_only_r:
            return (outputs[0],) * 4
        return outputs  # type: ignore[return-value]


class CrossMUDDRoute(nn.Module):
    def __init__(self, config: SageNCPConfig, num_sources: int) -> None:
        super().__init__()
        self.num_sources = int(num_sources)
        self.eps = config.cross_mudd_epsilon
        width = 4 * self.num_sources
        self.router_norm_weight = nn.Parameter(torch.zeros(config.hidden_size))
        self.source_norm_weight = nn.Parameter(torch.zeros(config.hidden_size))
        self.post_norm_weight = nn.Parameter(torch.zeros(4, config.hidden_size))
        self.router_w1 = nn.Linear(config.hidden_size, width, bias=False)
        self.router_w2 = nn.Linear(width, width, bias=False)
        self.static_logits = nn.Parameter(torch.zeros(4, self.num_sources))
        self.gate_param = nn.Parameter(torch.full((4,), math.atanh(0.02)))

    def route_weights(
        self, current_raw: Tensor, current_inv_rms: Tensor | None = None
    ) -> Tensor:
        router_hidden = (
            _mudd_rms_norm(current_raw, self.router_norm_weight, self.eps)
            if current_inv_rms is None
            else current_raw
            * current_inv_rms
            * _effective_weight(self.router_norm_weight)
        )
        local_router = getattr(self, "_ncp_vllm029_cross_router", None)
        if local_router is not None:
            weights = local_router(
                current_raw, self.router_norm_weight, self.router_w1.weight,
                self.router_w2.weight, self.static_logits, self.eps, current_inv_rms,
            )
        elif os.environ.get(
            "SAGE_NCP_COMPILE_CROSS_ROUTER", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            mode = os.environ.get(
                "SAGE_NCP_CROSS_ROUTER_COMPILE_MODE",
                "max-autotune-no-cudagraphs",
            )
            weights = _get_compiled_cross_router(
                current_raw.shape[-1], self.num_sources, mode
            )(
                current_raw,
                self.router_norm_weight,
                self.router_w1.weight,
                self.router_w2.weight,
                self.static_logits,
                self.eps,
                current_inv_rms,
            )
        else:
            weights = self.router_w2(F.gelu(self.router_w1(router_hidden)))
            weights = (
                (weights + self.static_logits.reshape(1, 1, -1))
                .reshape(*current_raw.shape[:2], 4, self.num_sources)
                .softmax(dim=-1)
            )
        trace_sink = getattr(self, "_parity_trace_sink", None)
        trace_prefix = getattr(
            self, "_parity_trace_prefix", "predictor.00.cross"
        )
        if trace_sink is not None:
            trace_sink[f"{trace_prefix}_router_hidden"] = (
                router_hidden.detach().to(torch.bfloat16).cpu()
            )
            trace_sink[f"{trace_prefix}_weights"] = (
                weights.detach().to(torch.bfloat16).cpu()
            )
            if current_inv_rms is not None:
                trace_sink[f"{trace_prefix}_current_inv_rms"] = (
                    current_inv_rms.detach().to(torch.bfloat16).cpu()
                )
        return weights

    def forward(
        self,
        current_raw: Tensor,
        candidate_pool: tuple[Tensor, ...],
        streams: tuple[Tensor, Tensor, Tensor, Tensor],
        current_inv_rms: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if len(candidate_pool) != self.num_sources:
            raise ValueError(
                f"Cross-MUDD expected {self.num_sources} sources, "
                f"got {len(candidate_pool)}"
            )
        weights = self.route_weights(current_raw, current_inv_rms)
        gates = torch.tanh(self.gate_param)
        if os.environ.get("SAGE_NCP_TRITON_CROSS_MUDD", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return _triton_cross_mudd_streams(
                weights,
                candidate_pool,
                _effective_weight(self.source_norm_weight),
                _effective_weight(self.post_norm_weight),
                gates,
                streams,
                self.eps,
            )
        sources = tuple(
            _mudd_rms_norm(source, self.source_norm_weight, self.eps)
            for source in candidate_pool
        )
        outputs = []
        for role, stream in enumerate(streams):
            mixed = sum(
                source * weights[..., role, index : index + 1]
                for index, source in enumerate(sources)
            )
            delta = gates[role] * _mudd_rms_norm(
                mixed, self.post_norm_weight[role], self.eps
            )
            outputs.append(stream + delta)
        return tuple(outputs)  # type: ignore[return-value]


class PredictedConceptInjection(nn.Module):
    def __init__(self, config: SageNCPConfig) -> None:
        super().__init__()
        self.norm = MuddRMSNorm(
            config.hidden_size, config.concept_route_epsilon
        )
        self.final_diag = nn.Parameter(torch.full((config.hidden_size,), 0.05))

    def forward(self, concept: Tensor) -> Tensor:
        # The pinned source uses MuddRMSNorm's native F.rms_norm path here
        # (with its independent 1e-5 epsilon), not the eager approximation
        # used by the general route diagnostics.
        normalized = F.rms_norm(
            concept,
            (self.norm.weight.numel(),),
            _effective_weight(self.norm.weight),
            self.norm.eps,
        )
        return normalized * self.final_diag


class MUDDRoutes(nn.Module):
    def __init__(self, config: SageNCPConfig) -> None:
        super().__init__()
        self.routes = nn.ModuleDict(
            {
                "encoder": nn.ModuleList(
                    SelfMUDDRoute(config, index + 1, config.encoder_layers)
                    for index in range(config.encoder_layers)
                ),
                "predictor": nn.ModuleList(
                    SelfMUDDRoute(config, index + 1, config.predictor_layers)
                    for index in range(config.predictor_layers)
                ),
                "decoder": nn.ModuleList(
                    SelfMUDDRoute(config, index + 1, config.decoder_layers)
                    for index in range(config.decoder_layers)
                ),
            }
        )


class SageNCPStack(nn.Module):
    def __init__(
        self,
        config: SageNCPConfig,
        stage: str,
        depth: int,
        self_routes: nn.ModuleList,
        cross_source_counts: tuple[int, ...] = (),
        inject_concept: bool = False,
    ) -> None:
        super().__init__()
        self.stage = stage
        self.block_size = config.self_mudd_block_size
        self.route_norm_eps = config.layernorm_epsilon
        self.layers = nn.ModuleList(
            SageNCPLayer(config, index) for index in range(depth)
        )
        self.final_norm = ZeroCenteredRMSNorm(
            config.hidden_size, config.layernorm_epsilon
        )
        object.__setattr__(self, "_self_routes", self_routes)
        if cross_source_counts:
            route_groups = [
                nn.ModuleList(
                    CrossMUDDRoute(config, source_count) for _ in range(depth)
                )
                for source_count in cross_source_counts
            ]
        else:
            route_groups = []
        self.cross_route_groups = nn.ModuleList(route_groups)
        self.concept_routes = (
            nn.ModuleList(PredictedConceptInjection(config) for _ in range(depth))
            if inject_concept
            else None
        )

    def forward(
        self,
        hidden_states: Tensor,
        *,
        cross_banks: tuple[tuple[Tensor, ...], ...] = (),
        aligned_predicted_concept: Tensor | None = None,
        return_layer_states: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        if len(cross_banks) != len(self.cross_route_groups):
            raise ValueError("cross route and bank counts differ")
        streams = (hidden_states,) * 4
        self_history: tuple[Tensor, ...] = (hidden_states,)
        raw_outputs = []
        for index, layer in enumerate(self.layers):
            current_raw = layer(streams)
            if return_layer_states:
                raw_outputs.append(current_raw)
            streams = self._self_routes[index](current_raw, self_history)
            shared_cross_inv_rms = None
            if self.cross_route_groups and os.environ.get(
                "SAGE_NCP_SHARE_CROSS_INV_RMS", "1"
            ).strip().lower() in {"1", "true", "yes", "on"}:
                shared_cross_inv_rms = torch.rsqrt(
                    current_raw.float().square().mean(dim=-1, keepdim=True)
                    + self.route_norm_eps
                ).to(dtype=current_raw.dtype)
            dual_cross = (
                self.stage == "decoder"
                and len(self.cross_route_groups) == 2
                and os.environ.get(
                    "SAGE_NCP_TRITON_DUAL_CROSS_MUDD", "0"
                ).strip().lower()
                in {"1", "true", "yes", "on"}
            )
            if dual_cross:
                route0 = self.cross_route_groups[0][index]
                route1 = self.cross_route_groups[1][index]
                bank0, bank1 = cross_banks
                if len(bank0) != route0.num_sources or len(bank1) != route1.num_sources:
                    raise ValueError("dual Cross-MUDD source count mismatch")
                streams = _triton_dual_cross_mudd_streams(
                    route0.route_weights(current_raw, shared_cross_inv_rms),
                    bank0,
                    _effective_weight(route0.source_norm_weight),
                    _effective_weight(route0.post_norm_weight),
                    torch.tanh(route0.gate_param),
                    route0.eps,
                    route1.route_weights(current_raw, shared_cross_inv_rms),
                    bank1,
                    _effective_weight(route1.source_norm_weight),
                    _effective_weight(route1.post_norm_weight),
                    torch.tanh(route1.gate_param),
                    route1.eps,
                    streams,
                )
            else:
                for routes, bank in zip(self.cross_route_groups, cross_banks):
                    streams = routes[index](
                        current_raw, bank, streams, shared_cross_inv_rms
                    )
            if self.concept_routes is not None:
                if aligned_predicted_concept is None:
                    raise ValueError("decoder concept injection requires concepts")
                delta = self.concept_routes[index](aligned_predicted_concept)
                streams = tuple(stream + delta for stream in streams)
            if index % self.block_size == self.block_size - 1:
                self_history = (*self_history, current_raw)
        # Megatron executes the stack-final zero-centered RMSNorm through
        # Transformer Engine.  This boundary is numerically significant for
        # ConceptLM because the encoder result is mean-pooled into the HLM
        # predictor and the predictor result is decoded into the concept
        # injection.  The TE kernel is therefore the source-compatible
        # default; the environment switch remains only as an explicit
        # compatibility override.
        if os.environ.get("SAGE_NCP_TE_FINAL_NORM", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            output = _te_zero_rms_norm(
                streams[3], self.final_norm.weight, self.final_norm.eps
            )
        else:
            output = self.final_norm(streams[3])
        return output, tuple(raw_outputs) if return_layer_states else ()


def _mean_pool_chunks(x: Tensor, chunk_size: int) -> Tensor:
    if x.shape[1] % chunk_size:
        raise ValueError("chunk pooling requires a divisible sequence")
    return x.reshape(x.shape[0], -1, chunk_size, x.shape[2]).mean(dim=2)


def _block_end_summaries(
    raw_layer_outputs: tuple[Tensor, ...], block_size: int
) -> tuple[Tensor, ...]:
    """Match ConceptLM Cross-MUDD's block-end source selection exactly."""

    if block_size <= 0:
        return raw_layer_outputs
    indices = list(range(block_size - 1, len(raw_layer_outputs), block_size))
    if len(raw_layer_outputs) % block_size:
        indices.append(len(raw_layer_outputs) - 1)
    return tuple(raw_layer_outputs[index] for index in indices)


def _align_concepts(x: Tensor, chunk_size: int, token_length: int) -> Tensor:
    positions = torch.arange(token_length, device=x.device)
    indices = torch.div(positions + 1, chunk_size, rounding_mode="floor") - 1
    valid = (indices >= 0) & (indices < x.shape[1])
    # Boolean indexed assignment is not legal while a CUDA stream is being
    # captured.  The clamped gather plus where has the same alignment contract
    # (including exact zeros before the first complete concept chunk), is fully
    # static for one token-length bucket, and makes the accepted forward CUDA
    # Graph compatible.
    gathered = x.index_select(1, indices.clamp(0, x.shape[1] - 1))
    return torch.where(
        valid.view(1, -1, 1), gathered, torch.zeros_like(gathered)
    )


class SageNCPBackbone(nn.Module):
    def __init__(self, config: SageNCPConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.mudd = MUDDRoutes(config)
        self.encoder = SageNCPStack(
            config,
            "encoder",
            config.encoder_layers,
            self.mudd.routes["encoder"],
        )
        self.predictor = SageNCPStack(
            config,
            "predictor",
            config.predictor_layers,
            self.mudd.routes["predictor"],
            cross_source_counts=(config.encoder_cross_num_sources,),
        )
        self.decoder = SageNCPStack(
            config,
            "decoder",
            config.decoder_layers,
            self.mudd.routes["decoder"],
            cross_source_counts=(
                config.encoder_cross_num_sources,
                config.predictor_cross_num_sources,
            ),
            inject_concept=True,
        )
        self.prediction_heads = nn.ModuleList(
            nn.Linear(config.hidden_size, config.codebook_size)
            for _ in range(config.num_codebooks)
        )
        codebook_width = config.hidden_size // config.num_codebooks
        self.codebooks = nn.ParameterList(
            nn.Parameter(torch.zeros(config.codebook_size, codebook_width))
            for _ in range(config.num_codebooks)
        )
        self.fusion_encoder_norm = nn.RMSNorm(
            config.hidden_size, eps=config.layernorm_epsilon
        )
        self.fusion_repeated_norm = nn.RMSNorm(
            config.hidden_size, eps=config.layernorm_epsilon
        )
        self.fusion_alpha = nn.Parameter(torch.ones(()))

    def concept_weights(self, logits: Tensor) -> Tensor:
        """Use the predictor logits directly as weights over the codebook."""
        return logits

    def predict_concept(self, predicted_hidden: Tensor) -> Tensor:
        """Shared by full-prefix HF and incremental/prefill vLLM execution."""
        logits = torch.stack(
            [head(predicted_hidden) for head in self.prediction_heads], dim=2
        )
        weights = self.concept_weights(logits)
        return torch.einsum(
            "bshn,hnd->bshd", weights, torch.stack(tuple(self.codebooks))
        ).flatten(-2)

    def forward(self, input_ids: Tensor) -> Tensor:
        c = self.config
        original_length = input_ids.shape[1]
        if original_length > c.max_position_embeddings:
            raise ValueError("prefix exceeds the trained context contract")
        padded_length = max(
            2 * c.chunk_size,
            math.ceil(original_length / c.chunk_size) * c.chunk_size,
        )
        if padded_length != original_length:
            input_ids = F.pad(
                input_ids,
                (0, padded_length - original_length),
                value=c.pad_token_id,
            )
        token_input = self.embed_tokens(input_ids)
        encoded, encoder_raw = self.encoder(token_input, return_layer_states=True)
        predictor_input = _mean_pool_chunks(encoded, c.chunk_size)
        encoder_summaries = _block_end_summaries(
            encoder_raw, c.cross_mudd_block_size
        )
        # Only block ends feed the cross banks. Keeping every layer output
        # through the decoder raises the peak for long prefill.
        del encoder_raw
        encoder_cross_bank = tuple(
            _mean_pool_chunks(source, c.chunk_size)
            for source in (token_input, *encoder_summaries)
        )
        predicted_hidden, predictor_raw = self.predictor(
            predictor_input,
            cross_banks=(encoder_cross_bank,),
            return_layer_states=True,
        )
        predicted = self.predict_concept(predicted_hidden)
        aligned_predicted = _align_concepts(predicted, c.chunk_size, padded_length)
        del predicted_hidden, predicted
        decoder_input = self.fusion_encoder_norm(encoded) + (
            self.fusion_alpha * self.fusion_repeated_norm(aligned_predicted)
        )
        del encoded
        encoder_decoder_bank = (token_input, *encoder_summaries)
        predictor_summaries = _block_end_summaries(
            predictor_raw, c.cross_mudd_block_size
        )
        del predictor_raw
        predictor_decoder_bank = tuple(
            _align_concepts(source, c.chunk_size, padded_length)
            for source in (predictor_input, *predictor_summaries)
        )
        del predictor_summaries
        decoded, _ = self.decoder(
            decoder_input,
            cross_banks=(encoder_decoder_bank, predictor_decoder_bank),
            aligned_predicted_concept=aligned_predicted,
        )
        return decoded[:, :original_length]


class SageNCPForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = SageNCPConfig
    backbone_class = SageNCPBackbone
    base_model_prefix = "model"
    supports_gradient_checkpointing = False

    def __init__(self, config: SageNCPConfig) -> None:
        super().__init__(config)
        self.model = self.backbone_class(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        del kwargs
        # Full-prefix generation still needs the mask: forward must reject
        # padding before it can affect positions, GDN state or concept chunks.
        return {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        use_cache: bool = False,
        labels: Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        del kwargs
        if use_cache:
            raise ValueError("SageNCP pure-HF reference has no KV/state cache")
        if labels is not None:
            raise ValueError("SageNCP is inference-only")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise ValueError("SageNCP supports unpadded inference only")
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a nonempty [batch, sequence] tensor")
        return CausalLMOutput(logits=self.lm_head(self.model(input_ids)))


__all__ = [
    "CrossMUDDRoute",
    "SageNCPConfig",
    "SageNCPForCausalLM",
    "PredictedConceptInjection",
    "SelfMUDDRoute",
    "MuddRMSNorm",
    "ZeroCenteredRMSNorm",
]
