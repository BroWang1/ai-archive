# SPDX-License-Identifier: Apache-2.0
"""Decode-size (T <= 2) routed-expert MoE for the bf16 SiTU-GLU experts.

At bs=1 the SGLang Triton path is six launches (local-id remap, align,
gate_up GEMM, SiTU, down GEMM, top-k sum) whose GEMMs run far below HBM
bandwidth.  Here:

* ``_moe_gate_up_situ_kernel``: grid (slot, I / BLOCK_I).  CTAs of slots whose
  expert is not on this rank exit at once; the rest read BLOCK_I gate and up
  rows, apply SiTU and write the bf16 activation.
* ``_moe_down_kernel``: grid (H / BLOCK_H, slot); local slots write their
  router-weighted down projection to a per-slot partial.
* ``RoutedPartial.combine``: top-k sum x routed scaling (+ the shared-expert
  output), i.e. the runner's sum pass merged with the ``routed + shared`` add
  that follows it anyway.

Prefill (``prefill_moe``, T > MAX_ROWS): SGLang's runner sizes every
intermediate as T * topk rows and sorts the non-local (token, expert) pairs
into expert_id = -1 blocks, for which both GEMMs store zeros; SiTU and the
top-k sum then sweep all T * topk rows although only ~1/8 of the pairs are
local on an EP8 rank.  Here the align drops non-local pairs
(``ignore_invalid_expert``), the same Triton GEMMs run on local pairs only,
SiTU gathers just the sorted local rows and ``RoutedPartial.combine`` sums
only local slots.

Rounding mirrors the runner: gate/up and the SiTU product are bf16, each
weighted expert output is rounded to bf16 before the fp32 top-k sum and the
routed scaling factor; the routed sum is rounded to bf16 before adding shared.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .utu_opt import PDL

MAX_ROWS = 2


@triton.jit
def _moe_gate_up_situ_kernel(
    x_ptr,
    w13_ptr,
    ids_ptr,
    act_ptr,
    expert_offset,
    beta,
    linear_beta,
    E_LOCAL: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_I: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        # Trigger only after the wait: _moe_down_kernel relies on the router
        # having completed once it is allowed to launch.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    slot = tl.program_id(0)
    local = tl.load(ids_ptr + slot) - expert_offset
    if (local < 0) | (local >= E_LOCAL):
        return
    i = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_h = tl.arange(0, H)
    base = w13_ptr + local.to(tl.int64) * (2 * I * H)
    x = tl.load(x_ptr + (slot // TOPK) * H + offs_h).to(tl.float32)
    wg = tl.load(base + i[:, None] * H + offs_h[None, :]).to(tl.float32)
    wu = tl.load(base + (I + i[:, None]) * H + offs_h[None, :]).to(tl.float32)
    dtype = act_ptr.dtype.element_ty
    gate = tl.sum(wg * x[None, :], axis=1).to(dtype).to(tl.float32)
    up = tl.sum(wu * x[None, :], axis=1).to(dtype).to(tl.float32)
    gate = beta * libdevice.tanh(gate / beta) * tl.sigmoid(gate)
    if HAS_LINEAR_BETA:
        up = linear_beta * libdevice.tanh(up / linear_beta)
    tl.store(act_ptr + slot * I + i, (gate * up).to(dtype))


@triton.jit
def _moe_down_kernel(
    act_ptr,
    w2_ptr,
    ids_ptr,
    topk_w_ptr,
    partial_ptr,
    expert_offset,
    E_LOCAL: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    I_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """partial[slot, h] = bf16(router_w[slot] * w2[e_slot, h, :] . act[slot]) for local slots.

    Under PDL this launches while ``_moe_gate_up_situ_kernel`` (which triggers
    after its own wait) is running, so ``ids`` / ``topk_w`` are already final
    and the expert rows are fetched before waiting for ``act``.
    """
    slot = tl.program_id(1)
    local = tl.load(ids_ptr + slot) - expert_offset
    if (local < 0) | (local >= E_LOCAL):
        if PDL:
            # Never complete ahead of the producer: later kernels rely on
            # completion being transitive.
            tl.extra.cuda.gdc_wait()
        return
    h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_i = tl.arange(0, I_PAD)
    mask_i = offs_i < I
    w = tl.load(
        w2_ptr + local.to(tl.int64) * (H * I) + h[:, None] * I + offs_i[None, :],
        mask=mask_i[None, :],
        other=0.0,
    ).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    a = tl.load(act_ptr + slot * I + offs_i, mask=mask_i, other=0.0).to(tl.float32)
    rw = tl.load(topk_w_ptr + slot)
    y = tl.sum(w * a[None, :], axis=1) * rw
    tl.store(partial_ptr + slot * H + h, y.to(partial_ptr.dtype.element_ty))


@triton.jit
def _moe_combine_kernel(
    partial_ptr,
    ids_ptr,
    shared_ptr,
    out_ptr,
    expert_offset,
    out_scale,
    E_LOCAL: tl.constexpr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """out = bf16(bf16(scale * sum_{local k} partial[k]) + shared)."""
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(1)
    h = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dtype = out_ptr.dtype.element_ty
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        slot = t * TOPK + k
        local = tl.load(ids_ptr + slot) - expert_offset
        is_local = (local >= 0) & (local < E_LOCAL)
        total += tl.load(partial_ptr + slot * H + h, mask=is_local, other=0.0).to(tl.float32)
    routed = (total * out_scale).to(dtype)
    if HAS_SHARED:
        routed = (routed.to(tl.float32) + tl.load(shared_ptr + t * H + h).to(tl.float32)).to(dtype)
    tl.store(out_ptr + t * H + h, routed)


_act_buffers = {}


def supported(hidden_states: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> bool:
    if not (hidden_states.is_cuda and hidden_states.dim() == 2):
        return False
    t, h = hidden_states.shape
    e, two_i, h13 = w13.shape
    i = two_i // 2
    return (
        0 < t <= MAX_ROWS
        and hidden_states.dtype == torch.bfloat16
        and w13.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and w13.is_contiguous()
        and w2.is_contiguous()
        and h13 == h
        and tuple(w2.shape) == (e, h, i)
        and triton.next_power_of_2(h) == h
        and i % 4 == 0
    )


class RoutedPartial:
    """Per-slot routed-expert outputs; ``combine`` sums them (optionally + shared)."""

    __slots__ = ("partial", "ids", "expert_offset", "e_local", "out_scale", "rows", "topk", "hidden")

    def __init__(self, partial, ids, expert_offset, e_local, out_scale, rows, topk, hidden):
        self.partial = partial
        self.ids = ids
        self.expert_offset = expert_offset
        self.e_local = e_local
        self.out_scale = out_scale
        self.rows = rows
        self.topk = topk
        self.hidden = hidden

    def combine(self, shared: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = torch.empty((self.rows, self.hidden), dtype=self.partial.dtype, device=self.partial.device)
        block = 1024
        _moe_combine_kernel[(self.hidden // block, self.rows)](
            self.partial,
            self.ids,
            shared if shared is not None else out,
            out,
            self.expert_offset,
            float(self.out_scale),
            E_LOCAL=self.e_local,
            H=self.hidden,
            TOPK=self.topk,
            HAS_SHARED=shared is not None,
            BLOCK=block,
            PDL=PDL,
            num_warps=4,
            launch_pdl=PDL,
        )
        return out


def decode_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    expert_offset: int,
    beta: float,
    linear_beta,
    out_scale: float,
    block_i: int = 2,
    warps_a: Optional[int] = None,
    block_h: Optional[int] = None,
    warps_b: Optional[int] = None,
) -> RoutedPartial:
    t, h = hidden_states.shape
    e_local, two_i, _ = w13.shape
    i = two_i // 2
    topk = topk_ids.shape[1]
    device = hidden_states.device
    key = (device, topk * MAX_ROWS, i, h)
    bufs = _act_buffers.get(key)
    if bufs is None:
        bufs = (
            torch.empty((topk * MAX_ROWS, i), dtype=hidden_states.dtype, device=device),
            torch.empty((topk * MAX_ROWS, h), dtype=hidden_states.dtype, device=device),
        )
        _act_buffers[key] = bufs
    act, partial = bufs
    ids = topk_ids.reshape(-1)
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    rw = topk_weights.reshape(-1)
    if rw.dtype != torch.float32:
        rw = rw.float()
    # Defaults from tools/prof_moe.py on H200: EP8 (I=768) and TP-MoE (I=96).
    wide = i >= 256
    if warps_a is None:
        warps_a = 4 if wide else 8
    if block_h is None:
        block_h = 4 if wide else 32
    if warps_b is None:
        warps_b = 2 if wide else 8
    _moe_gate_up_situ_kernel[(t * topk, i // block_i)](
        hidden_states,
        w13,
        ids,
        act,
        expert_offset,
        float(beta),
        float(linear_beta) if linear_beta is not None else 1.0,
        E_LOCAL=e_local,
        H=h,
        I=i,
        TOPK=topk,
        BLOCK_I=block_i,
        HAS_LINEAR_BETA=linear_beta is not None,
        PDL=PDL,
        num_warps=warps_a,
        launch_pdl=PDL,
    )
    _moe_down_kernel[(h // block_h, t * topk)](
        act,
        w2,
        ids,
        rw,
        partial,
        expert_offset,
        E_LOCAL=e_local,
        H=h,
        I=i,
        I_PAD=triton.next_power_of_2(i),
        BLOCK_H=block_h,
        PDL=PDL,
        num_warps=warps_b,
        launch_pdl=PDL,
    )
    return RoutedPartial(partial, ids, expert_offset, e_local, out_scale, t, topk, h)


@triton.jit
def _local_ids_kernel(ids_ptr, out_ptr, n, expert_offset, E_LOCAL: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    local = tl.load(ids_ptr + offs, mask=mask, other=0) - expert_offset
    local = tl.where((local >= 0) & (local < E_LOCAL), local, -1)
    tl.store(out_ptr + offs, local.to(tl.int32), mask=mask)


@triton.jit
def _situ_sorted_kernel(
    gate_up_ptr,
    act_ptr,
    sorted_ids_ptr,
    num_post_pad_ptr,
    num_valid,
    beta,
    linear_beta,
    I: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_I: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
    OUT_SORTED: tl.constexpr = False,
    LOOP_I: tl.constexpr = False,
):
    """act[pair] = bf16(situ(gate) * linear_situ(up)) for the sorted local pairs only.
    OUT_SORTED: act row = sorted position instead of pair id (pad rows left unwritten).
    LOOP_I: one program per BLOCK_R rows walks all of I (grid dim 1 = 1)."""
    start = tl.program_id(0) * BLOCK_R
    if start >= tl.load(num_post_pad_ptr):
        return
    pos = start + tl.arange(0, BLOCK_R)
    pair = tl.load(sorted_ids_ptr + pos).to(tl.int64)
    valid = pair < num_valid
    out_row = pos.to(tl.int64) if OUT_SORTED else pair
    for i0 in tl.static_range(0, I if LOOP_I else 1, BLOCK_I):
        i = (i0 if LOOP_I else tl.program_id(1) * BLOCK_I) + tl.arange(0, BLOCK_I)
        mask = valid[:, None] & (i[None, :] < I)
        row = gate_up_ptr + pair[:, None] * (2 * I) + i[None, :]
        gate = tl.load(row, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(row + I, mask=mask, other=0.0).to(tl.float32)
        gate = beta * libdevice.tanh(gate / beta) * tl.sigmoid(gate)
        if HAS_LINEAR_BETA:
            up = linear_beta * libdevice.tanh(up / linear_beta)
        tl.store(act_ptr + out_row[:, None] * I + i[None, :], (gate * up).to(act_ptr.dtype.element_ty), mask=mask)


# tools/bench_moe_prefill.py --sweep on H200, EP8 (16 local experts, I=768, H=2048):
# (min_tokens, up, down); both GEMMs share the align's BLOCK_SIZE_M.
PREFILL_CONFIGS = (
    (
        2048,
        dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64, GROUP_SIZE_M=16, num_warps=8, num_stages=4),
        dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=1, num_warps=8, num_stages=3),
    ),
    (
        0,
        dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=1, num_warps=4, num_stages=4),
        dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=1, num_warps=4, num_stages=4),
    ),
)
PREFILL_SITU_BLOCK_R = 16


def prefill_supported(hidden_states: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> bool:
    if not (hidden_states.is_cuda and hidden_states.dim() == 2):
        return False
    e, two_i, h13 = w13.shape
    return (
        hidden_states.shape[0] > MAX_ROWS
        and hidden_states.dtype == torch.bfloat16
        and w13.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and w13.is_contiguous()
        and w2.is_contiguous()
        and h13 == hidden_states.shape[1]
        and tuple(w2.shape) == (e, h13, two_i // 2)
        and triton.next_power_of_2(h13) == h13
    )


def prefill_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    expert_offset: int,
    beta: float,
    linear_beta,
    out_scale: float,
    up_config: Optional[dict] = None,
    down_config: Optional[dict] = None,
    activation_fn=None,
) -> RoutedPartial:
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

    t, h = hidden_states.shape
    if up_config is None or down_config is None:
        _, up_default, down_default = next(c for c in PREFILL_CONFIGS if t >= c[0])
        up_config = up_config or up_default
        down_config = down_config or down_default
    down_config = dict(down_config, BLOCK_SIZE_M=up_config["BLOCK_SIZE_M"])
    e_local, two_i, _ = w13.shape
    i = two_i // 2
    topk = topk_ids.shape[1]
    n = t * topk
    device = hidden_states.device
    ids = torch.empty((t, topk), dtype=torch.int32, device=device)
    _local_ids_kernel[(triton.cdiv(n, 1024),)](topk_ids, ids, n, expert_offset, E_LOCAL=e_local, BLOCK=1024)
    sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
        ids, up_config["BLOCK_SIZE_M"], e_local, ignore_invalid_expert=True
    )
    rw = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    gemm_kwargs = dict(
        compute_type=tl.bfloat16,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
    )
    gate_up = torch.empty((n, two_i), dtype=hidden_states.dtype, device=device)
    invoke_fused_moe_kernel(
        hidden_states, w13, None, gate_up, None, None, None, rw, ids, sorted_ids, expert_ids,
        num_post_pad, False, topk, up_config, **gemm_kwargs,
    )
    if activation_fn is not None:
        # Shared experts can retain their original CUDA activation instead of
        # changing activation approximations along with grouped GEMM.
        act = activation_fn(gate_up)
    else:
        act = torch.empty((n, i), dtype=hidden_states.dtype, device=device)
        block_i = 256
        _situ_sorted_kernel[(triton.cdiv(sorted_ids.shape[0], PREFILL_SITU_BLOCK_R), triton.cdiv(i, block_i))](
            gate_up,
            act,
            sorted_ids,
            num_post_pad,
            n,
            float(beta),
            float(linear_beta) if linear_beta is not None else 1.0,
            I=i,
            BLOCK_R=PREFILL_SITU_BLOCK_R,
            BLOCK_I=block_i,
            HAS_LINEAR_BETA=linear_beta is not None,
            num_warps=4,
        )
    del gate_up
    partial = torch.empty((n, h), dtype=hidden_states.dtype, device=device)
    invoke_fused_moe_kernel(
        act, w2, None, partial, None, None, None, rw, ids, sorted_ids, expert_ids,
        num_post_pad, True, 1, down_config, **gemm_kwargs,
    )
    return RoutedPartial(partial, ids.view(-1), 0, e_local, out_scale, t, topk, h)
