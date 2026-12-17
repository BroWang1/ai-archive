"""Model-local fused lookup for block-scaled FP8 Engram rows.

The CUDA kernel is adapted from SGLang v0.5.21's DeepSeek-V4.1 Engram
gather. Unlike the upstream kernel, this variant masks to ``dim`` inside a
power-of-two Triton block so both the 128-wide 32B-A4B heads and independently
versioned UTU variants are supported. Non-CUDA and explicitly disabled paths
use the bit-equivalent PyTorch implementation.
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only conversion/test environments.
    triton = None
    tl = None


_E8M0_ZERO = 2.0**-127
_TRUE = {"1", "true", "yes", "on", "auto"}
_FALSE = {"0", "false", "no", "off"}


def _fused_gather_enabled() -> bool:
    value = os.environ.get("UTU_FP8_ENGRAM_FUSED_GATHER", "1").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(
        "UTU_FP8_ENGRAM_FUSED_GATHER must be one of "
        f"0/1/auto/true/false, got {value!r}."
    )


if triton is not None:

    @triton.jit
    def _fp8_engram_gather_kernel(
        weight_ptr,
        scale_ptr,
        ids_ptr,
        output_ptr,
        row_lo,
        row_hi,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SCALE_BLOCK: tl.constexpr,
        E8M0_ZERO: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        global_id = tl.load(ids_ptr + row).to(tl.int64)
        owned = (global_id >= row_lo) & (global_id < row_hi)
        local_id = tl.where(owned, global_id - row_lo, 0)

        weight = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
        scale = scale_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
        offsets = tl.arange(0, BLOCK_D)
        valid = owned & (offsets < DIM)
        values = tl.load(
            weight + local_id * DIM + offsets, mask=valid, other=0.0
        ).to(tl.float32)
        exponents = tl.load(
            scale + local_id * (DIM // SCALE_BLOCK) + offsets // SCALE_BLOCK,
            mask=valid,
            other=0,
        ).to(tl.int32)
        scales = (exponents << 23).to(tl.float32, bitcast=True)
        scales = tl.where(exponents == 0, E8M0_ZERO, scales)
        output = tl.where(valid, values * scales, 0.0)
        tl.store(
            output_ptr + row * DIM + offsets,
            output.to(tl.bfloat16),
            mask=offsets < DIM,
        )


def can_fuse_fp8_engram_gather(
    weight: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    block_size: int,
) -> bool:
    return (
        triton is not None
        and _fused_gather_enabled()
        and torch.version.hip is None
        and weight.is_cuda
        and scale.is_cuda
        and ids.is_cuda
        and weight.dtype == torch.float8_e4m3fn
        and scale.dtype == torch.float8_e8m0fnu
        and ids.dtype in (torch.int32, torch.int64)
        and weight.ndim == 2
        and block_size > 0
        and weight.shape[1] % block_size == 0
        and scale.shape == (weight.shape[0], weight.shape[1] // block_size)
        and weight.shape[1] <= 1024
        and weight.is_contiguous()
        and scale.is_contiguous()
        and ids.is_contiguous()
    )


def _torch_fp8_engram_gather(
    weight: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    block_size: int,
    row_lo: int,
    row_hi: int,
) -> torch.Tensor:
    dim = weight.shape[1]
    num_blocks = dim // block_size
    flat_ids = ids.reshape(-1).long().to(weight.device)
    owned = (flat_ids >= row_lo) & (flat_ids < row_hi)
    local_ids = (flat_ids - row_lo).masked_fill(~owned, 0)
    values = weight.index_select(0, local_ids).float().unflatten(
        -1, (num_blocks, block_size)
    )
    scales = scale.index_select(0, local_ids).float().unsqueeze(-1)
    output = (values * scales).flatten(-2).to(torch.bfloat16)
    output.masked_fill_(~owned.unsqueeze(-1), 0)
    return output.reshape(*ids.shape, dim)


def fp8_engram_gather(
    weight: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    block_size: int,
    *,
    row_lo: int = 0,
    row_hi: int | None = None,
) -> torch.Tensor:
    """Gather/dequantize global row IDs from one TP-local Engram shard."""

    if weight.ndim != 2 or block_size <= 0 or weight.shape[1] % block_size:
        raise ValueError(
            "FP8 Engram gather requires [rows, dim] weight with dim divisible "
            f"by block_size, got weight={tuple(weight.shape)}, block={block_size}."
        )
    expected_scale = (weight.shape[0], weight.shape[1] // block_size)
    if tuple(scale.shape) != expected_scale:
        raise ValueError(
            "FP8 Engram scale shape mismatch: "
            f"expected {expected_scale}, got {tuple(scale.shape)}."
        )
    row_hi = row_lo + weight.shape[0] if row_hi is None else int(row_hi)
    flat_ids = ids.reshape(-1).to(device=weight.device, dtype=torch.long).contiguous()
    if can_fuse_fp8_engram_gather(weight, scale, flat_ids, block_size):
        output = torch.empty(
            (flat_ids.numel(), weight.shape[1]),
            dtype=torch.bfloat16,
            device=weight.device,
        )
        if flat_ids.numel():
            block_d = triton.next_power_of_2(weight.shape[1])
            _fp8_engram_gather_kernel[(flat_ids.numel(),)](
                # Pass raw addresses like SGLang v0.5.21's native Engram
                # kernel. Triton's argument binder does not recognize
                # torch.float8_e8m0fnu tensors in the SGLang 0.5.20 runtime.
                weight.data_ptr(),
                scale.data_ptr(),
                flat_ids,
                output,
                int(row_lo),
                row_hi,
                DIM=weight.shape[1],
                BLOCK_D=block_d,
                SCALE_BLOCK=block_size,
                E8M0_ZERO=_E8M0_ZERO,
                num_warps=4,
            )
        return output.reshape(*ids.shape, weight.shape[1])
    return _torch_fp8_engram_gather(
        weight, scale, ids, block_size, int(row_lo), row_hi
    )
