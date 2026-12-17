# SPDX-License-Identifier: Apache-2.0
"""bf16 GEMV for decode-size (T <= 2) linears.

At one token cuBLAS picks gemv / skinny nvjet kernels that launch too few CTAs
(e.g. 24-32 for a 2048x512 weight) to reach HBM bandwidth.  This kernel gives
each CTA BLOCK_N full rows, so a 2048-row weight spreads over ~512 CTAs.
fp32 accumulation, bf16 output (same rounding point as cuBLAS).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from .utu_opt import PDL

MAX_ROWS = 2


@triton.jit
def _gemv_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    N,
    stride_x,
    K: tl.constexpr,
    T: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PDL: tl.constexpr = False,
):
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < N
    acc0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_N], dtype=tl.float32)
    if K <= BLOCK_K:
        # Weights are constant: under PDL they stream in while the producer
        # of x is still finishing.
        k = tl.arange(0, BLOCK_K)
        mask_k = k < K
        w = tl.load(
            w_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        x0 = tl.load(x_ptr + k, mask=mask_k, other=0.0).to(tl.float32)
        acc0 += tl.sum(w * x0[None, :], axis=1)
        if T == 2:
            x1 = tl.load(x_ptr + stride_x + k, mask=mask_k, other=0.0).to(tl.float32)
            acc1 += tl.sum(w * x1[None, :], axis=1)
    else:
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        for k0 in tl.static_range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            mask_k = k < K
            w = tl.load(
                w_ptr + n[:, None] * K + k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            x0 = tl.load(x_ptr + k, mask=mask_k, other=0.0).to(tl.float32)
            acc0 += tl.sum(w * x0[None, :], axis=1)
            if T == 2:
                x1 = tl.load(x_ptr + stride_x + k, mask=mask_k, other=0.0).to(tl.float32)
                acc1 += tl.sum(w * x1[None, :], axis=1)
    dtype = y_ptr.dtype.element_ty
    tl.store(y_ptr + n, acc0.to(dtype), mask=mask_n)
    if T == 2:
        tl.store(y_ptr + N + n, acc1.to(dtype), mask=mask_n)


def supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and x.shape[1] == weight.shape[1]
        and x.stride(1) == 1
        and weight.is_contiguous()
    )


# (BLOCK_N, BLOCK_K, num_warps) by next_power_of_2(K), from tools/bench_gemv.py
# sweeps on H200 with cold weights.
_CONFIGS = {
    128: (16, 128, 4),
    256: (8, 256, 4),
    512: (4, 256, 4),
    1024: (2, 1024, 4),
    2048: (2, 2048, 4),
}
# Above this size cuBLAS reaches HBM bandwidth by itself (e.g. lm_head).
MAX_WEIGHT_BYTES = 32 << 20


def _default_config(n: int, k: int):
    k2 = triton.next_power_of_2(k)
    if k2 in _CONFIGS:
        return _CONFIGS[k2]
    if k2 < 128:
        return (32, k2, 4)
    return (2, 2048, 4)


def gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    config=None,
    pdl: Optional[bool] = None,
    launch_pdl: Optional[bool] = None,
) -> torch.Tensor:
    """``pdl``: compile the griddepcontrol wait/trigger; ``launch_pdl``: also
    launch as a programmatic dependent (only pays off after a PDL kernel)."""
    t, k = x.shape
    n = weight.shape[0]
    if out is None:
        out = torch.empty((t, n), dtype=x.dtype, device=x.device)
    block_n, block_k, warps = config or _default_config(n, k)
    pdl = PDL if pdl is None else pdl
    launch_pdl = pdl if launch_pdl is None else (pdl and launch_pdl)
    _gemv_kernel[(triton.cdiv(n, block_n),)](
        x,
        weight,
        out,
        n,
        x.stride(0),
        K=k,
        T=t,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        PDL=pdl,
        num_warps=warps,
        launch_pdl=launch_pdl,
    )
    return out


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(x, weight)`` without bias, GEMV for decode-size inputs."""
    if supported(x, weight):
        return gemv(x, weight)
    return torch.nn.functional.linear(x, weight)


_patched_classes = {}


def _gemv_method_class(base: type) -> type:
    cls = _patched_classes.get(base)
    if cls is None:

        def apply(self, layer, x, bias=None):
            if bias is None and getattr(layer, "_utu_gemv", False) and supported(x, layer.weight):
                return gemv(x, layer.weight, pdl=PDL and layer._utu_pdl)
            return base.apply(self, layer, x, bias)

        cls = type(f"UtuGemv{base.__name__}", (base,), {"apply": apply})
        _patched_classes[base] = cls
    return cls


def _pdl_isolated(name: str, is_mla: bool) -> bool:
    """Linears whose decode neighbours on both sides are non-PDL kernels.

    A lone PDL kernel between two ordinary kernels is slower (bench_pdl.py).
    On sm90 SGLang's JIT all-reduce, situ_and_mul and KDA decode kernels are
    PDL launches themselves, so only MLA q_b (flashinfer q_a RMSNorm before,
    cuBLAS W_kc bmm after) is isolated.
    """
    return is_mla and name.endswith("self_attn.q_b_proj")


def install(root: torch.nn.Module) -> int:
    """Route bias-free bf16 linears under ``root`` (one decoder layer) through
    ``gemv`` at T <= 2.

    The quant method keeps its class hierarchy (isinstance checks still hold);
    only layers flagged here take the GEMV path, so a quant-method instance
    shared with e.g. the LM head is unaffected for those layers.
    """
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    attn = getattr(root, "self_attn", None)
    is_mla = attn is not None and hasattr(attn, "kv_lora_rank")
    count = 0
    for name, module in root.named_modules():
        qm = getattr(module, "quant_method", None)
        weight = getattr(module, "weight", None)
        if (
            not isinstance(qm, UnquantizedLinearMethod)
            or not isinstance(weight, torch.Tensor)
            or weight.dim() != 2
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.numel() * 2 > MAX_WEIGHT_BYTES
            or getattr(module, "bias", None) is not None
        ):
            continue
        if type(qm) not in set(_patched_classes.values()):
            qm.__class__ = _gemv_method_class(type(qm))
        module._utu_gemv = True
        module._utu_pdl = not _pdl_isolated(name, is_mla)
        count += 1
    return count
