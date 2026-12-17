# SPDX-License-Identifier: Apache-2.0
"""Decode-size GatedResidual (hyper-connection) kernels for sm_90.

SGLang's sm_90 GR decode path is a persistent Triton mix kernel (zero pass +
two grid barriers + split-K atomics, second phase on 64 CTAs) followed by a
separate ``hc_combine`` kernel that re-reads the normed residual to compute
four injection logits.  Here:

* ``gr_mix`` is one persistent kernel with a single grid barrier.  Phase 1
  gives every CTA whole rows of ``[w_down; w_inject]`` (no atomics, no zero
  pass), so it also produces the combine's injection logits.  Phase 2 spreads
  the up-projection over 128 CTAs.
* ``gr_combine`` is then a pure elementwise kernel.
* ``gr_norm_mix_tiled`` (prefill) replaces SGLang's six-kernel path (combine,
  grouped RMSNorm, two GEMMs, two Inductor kernels) with three: combine + norm
  + inject logits, the down GEMM (cuBLAS), and the up GEMM fused with the
  sigmoid gate and the mean over streams (no [T, hc*hs] up-projection output).

Numerics follow ``fused_hc_mix`` / ``hc_combine``: bf16 operands, fp32
accumulation, the SiLU activation rounded to bf16 before the up-projection.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.layers.hyperconnection import GatedResidual

from .utu_opt import PDL

MAX_ROWS = 16
# gr_mix loops over rows inside each CTA; past two rows SGLang's tensor-core
# kernel is faster.
FAST_ROWS = 2


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _gr_mix_kernel(
    x_ptr,
    w_di_ptr,
    w_up_ptr,
    t_ptr,
    inj_ptr,
    out_ptr,
    counters_ptr,
    num_rows,
    num_ctas,
    inv_hc,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    N_INJ: tl.constexpr,
    HC: tl.constexpr,
    HS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid = tl.program_id(0)

    # Phase 1: t[r, o] = x[r] . w_down[o]; inj[r, c] = x[r] . w_inject[c].
    n_out = LOWRANK + N_INJ
    offs_o = tl.arange(0, BLOCK_O)
    offs_k = tl.arange(0, K)
    for ob in range(pid, tl.cdiv(n_out, BLOCK_O), num_ctas):
        o = ob * BLOCK_O + offs_o
        mo = o < n_out
        w = tl.load(w_di_ptr + o[:, None] * K + offs_k[None, :], mask=mo[:, None], other=0.0).to(tl.float32)
        for r in tl.static_range(ROWS):
            if r < num_rows:
                x = tl.load(x_ptr + r * K + offs_k).to(tl.float32)
                acc = tl.sum(w * x[None, :], axis=1)
                tl.store(t_ptr + r * LOWRANK + o, acc, mask=o < LOWRANK)
                tl.store(inj_ptr + r * N_INJ + (o - LOWRANK), acc, mask=mo & (o >= LOWRANK))
    _grid_barrier(counters_ptr, num_ctas)

    # Phase 2: out[r, j] = mean_g sigmoid(silu(t[r] / hc) . w_up[g*HS + j]) * x[r, g*HS + j]
    offs_r = tl.arange(0, LOWRANK)
    offs_g = tl.arange(0, HC)
    offs_j = tl.arange(0, BLOCK_J)
    for jb in range(pid, HS // BLOCK_J, num_ctas):
        j = jb * BLOCK_J + offs_j
        rows_gj = tl.reshape(offs_g[:, None] * HS + j[None, :], (HC * BLOCK_J,))
        w = tl.load(w_up_ptr + rows_gj[:, None] * LOWRANK + offs_r[None, :]).to(tl.float32)
        for r in tl.static_range(ROWS):
            if r < num_rows:
                a = tl.load(t_ptr + r * LOWRANK + offs_r) * inv_hc
                s = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty).to(tl.float32)
                gate = tl.sigmoid(tl.sum(w * s[None, :], axis=1))
                xg = tl.load(x_ptr + r * K + rows_gj).to(tl.float32)
                out = tl.sum(tl.reshape(gate * xg, (HC, BLOCK_J)), axis=0) * inv_hc
                tl.store(out_ptr + r * HS + j, out.to(out_ptr.dtype.element_ty))

    ticket = tl.atomic_add(counters_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr, 0)
        tl.store(counters_ptr + 1, 0)


@triton.jit
def _gr_norm_mix_kernel(
    r_ptr,
    y_ptr,
    inj_prev_ptr,
    norm_w_ptr,
    w_di_ptr,
    w_up_ptr,
    h_ptr,
    xn_ptr,
    t_ptr,
    inj_ptr,
    out_ptr,
    counters_ptr,
    num_rows,
    num_ctas,
    inv_hc,
    eps,
    HAS_COMBINE: tl.constexpr,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    N_INJ: tl.constexpr,
    HC: tl.constexpr,
    HS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_J: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """[combine] -> grouped Gemma RMSNorm -> low-rank mix, one launch.

    With HAS_COMBINE the stream state is ``h = R + 2*sigmoid(inj_prev/hc) * y``
    (the previous block's deferred combine), written to ``h_ptr``; otherwise
    ``h = R``.  Every CTA normalizes the whole row itself (it needs it for its
    down-projection rows) and stores its own slice of ``h`` / ``xn``; phase 2
    reads ``xn`` back after the grid barrier.  (Rebuilding phase 2's ``xn``
    columns locally instead was tried: +35 registers, slower.)
    """
    pid = tl.program_id(0)
    dtype = out_ptr.dtype.element_ty

    n_out = LOWRANK + N_INJ
    offs_o = pid * BLOCK_O + tl.arange(0, BLOCK_O)
    mo = offs_o < n_out
    offs_g = tl.arange(0, HC)
    offs_h = tl.arange(0, HS)
    offs_2d = offs_g[:, None] * HS + offs_h[None, :]
    offs_k = tl.arange(0, K)
    w = tl.load(w_di_ptr + offs_o[:, None] * K + offs_k[None, :], mask=mo[:, None], other=0.0)
    # Phase 2 owns column block ``pid`` (the launcher guarantees one block per
    # CTA); its up-projection rows do not depend on phase 1, so fetch them now.
    offs_r = tl.arange(0, LOWRANK)
    j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    has_j = pid < HS // BLOCK_J
    rows_gj = tl.reshape(offs_g[:, None] * HS + j[None, :], (HC * BLOCK_J,))
    wu = tl.load(
        w_up_ptr + rows_gj[:, None] * LOWRANK + offs_r[None, :],
        mask=has_j & (rows_gj[:, None] < K),
        other=0.0,
    )
    nw = tl.load(norm_w_ptr + offs_2d).to(tl.float32)
    chunk = tl.cdiv(K, num_ctas)
    own = (offs_2d >= pid * chunk) & (offs_2d < (pid + 1) * chunk)
    if PDL:
        # Everything above is weights; activations, the shared counters and
        # the t / xn scratch are only touched after the producer completes.
        tl.extra.cuda.gdc_wait()

    for r in tl.static_range(ROWS):
        if r < num_rows:
            h = tl.load(r_ptr + r * K + offs_2d)
            if HAS_COMBINE:
                gain = 2.0 * tl.sigmoid(tl.load(inj_prev_ptr + r * HC + offs_g) * inv_hc)
                y = tl.load(y_ptr + r * HS + offs_h).to(tl.float32)
                h = (h.to(tl.float32) + gain[:, None] * y[None, :]).to(dtype)
                tl.store(h_ptr + r * K + offs_2d, h, mask=own)
            hf = h.to(tl.float32)
            rs = tl.math.rsqrt(tl.sum(hf * hf, axis=1) / HS + eps)
            xn = (hf * rs[:, None] * (1.0 + nw)).to(dtype)
            tl.store(xn_ptr + r * K + offs_2d, xn, mask=own)
            acc = tl.sum(w.to(tl.float32) * tl.reshape(xn, (K,)).to(tl.float32)[None, :], axis=1)
            tl.store(t_ptr + r * LOWRANK + offs_o, acc, mask=offs_o < LOWRANK)
            tl.store(inj_ptr + r * N_INJ + (offs_o - LOWRANK), acc, mask=mo & (offs_o >= LOWRANK))
    _grid_barrier(counters_ptr, num_ctas)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()

    if has_j:
        wuf = wu.to(tl.float32)
        for r in tl.static_range(ROWS):
            if r < num_rows:
                tr = tl.load(t_ptr + r * LOWRANK + offs_r) * inv_hc
                s = (tr * tl.sigmoid(tr)).to(dtype).to(tl.float32)
                gate = tl.sigmoid(tl.sum(wuf * s[None, :], axis=1))
                xg = tl.load(xn_ptr + r * K + rows_gj).to(tl.float32)
                out = tl.sum(tl.reshape(gate * xg, (HC, BLOCK_J)), axis=0) * inv_hc
                tl.store(out_ptr + r * HS + j, out.to(dtype))

    ticket = tl.atomic_add(counters_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr, 0)
        tl.store(counters_ptr + 1, 0)


@triton.jit
def _gr_combine_norm_kernel(
    r_ptr,
    y_ptr,
    inj_prev_ptr,
    norm_w_ptr,
    w_inj_ptr,
    h_ptr,
    xn_ptr,
    inj_ptr,
    inv_hc,
    eps,
    HAS_COMBINE: tl.constexpr,
    N_INJ: tl.constexpr,
    HC: tl.constexpr,
    HS: tl.constexpr,
):
    """One row: [h = R + 2*sigmoid(inj_prev/hc) * y] -> xn = grouped RMSNorm(h) -> inj = w_inject . xn."""
    K: tl.constexpr = HC * HS
    dtype = xn_ptr.dtype.element_ty
    row = tl.program_id(0).to(tl.int64)
    offs_g = tl.arange(0, HC)
    offs_h = tl.arange(0, HS)
    offs_2d = offs_g[:, None] * HS + offs_h[None, :]
    h = tl.load(r_ptr + row * K + offs_2d)
    if HAS_COMBINE:
        gain = 2.0 * tl.sigmoid(tl.load(inj_prev_ptr + row * HC + offs_g) * inv_hc)
        y = tl.load(y_ptr + row * HS + offs_h).to(tl.float32)
        h = (h.to(tl.float32) + gain[:, None] * y[None, :]).to(dtype)
        tl.store(h_ptr + row * K + offs_2d, h)
    hf = h.to(tl.float32)
    rs = tl.math.rsqrt(tl.sum(hf * hf, axis=1) / HS + eps)
    xn = (hf * rs[:, None] * (1.0 + tl.load(norm_w_ptr + offs_2d).to(tl.float32))).to(dtype)
    tl.store(xn_ptr + row * K + offs_2d, xn)
    xf = xn.to(tl.float32)
    for c in tl.static_range(N_INJ):
        wi = tl.load(w_inj_ptr + c * K + offs_2d).to(tl.float32)
        tl.store(inj_ptr + row * N_INJ + c, tl.sum(tl.sum(wi * xf, axis=1), axis=0))


@triton.jit
def _sigmoid_tanh(x):
    """sigmoid via one MUFU op (tanh.approx, rel. err ~2^-11) instead of ex2 + rcp."""
    t = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x * 0.5], dtype=tl.float32, is_pure=True, pack=1)
    return 0.5 + 0.5 * t


@triton.jit
def _gr_silu_kernel(t_ptr, s_ptr, n, inv_hc, BLOCK: tl.constexpr):
    """s = bf16(silu(t_down / hc)), the up-projection input."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = tl.load(t_ptr + offs, mask=m, other=0.0).to(tl.float32) * inv_hc
    tl.store(s_ptr + offs, (a * tl.sigmoid(a)).to(s_ptr.dtype.element_ty), mask=m)


@triton.jit
def _gr_up_mix_kernel(
    s_ptr,
    xn_ptr,
    w_up_ptr,
    out_ptr,
    num_rows,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """out[t, j] = mean_g sigmoid(s[t] . w_up[g*HS + j]) * xn[t, g*HS + j].

    One flattened (stream, k-chunk) loop so Triton pipelines the operand
    loads across stream boundaries; each stream's gate is applied when its
    last k-chunk is done, and the next stream's xn tile is loaded right
    after, a whole stream of MMAs ahead of its use.
    """
    K: tl.constexpr = HC * HS
    NR: tl.constexpr = LOWRANK // BLOCK_R
    dtype = out_ptr.dtype.element_ty
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mr = rows < num_rows
    rows64 = rows.to(tl.int64)
    offs_r = tl.arange(0, BLOCK_R)
    j = tl.program_id(1) * BLOCK_J + tl.arange(0, BLOCK_J)
    xn_rows = xn_ptr + rows64[:, None] * K + j[None, :]
    out = tl.zeros([BLOCK_T, BLOCK_J], tl.float32)
    acc = tl.zeros([BLOCK_T, BLOCK_J], tl.float32)
    xn = tl.load(xn_rows, mask=mr[:, None], other=0.0)
    for it in range(HC * NR):
        g = it // NR
        r0 = (it % NR) * BLOCK_R
        sa = tl.load(s_ptr + rows64[:, None] * LOWRANK + (r0 + offs_r)[None, :], mask=mr[:, None], other=0.0)
        wb = tl.load(w_up_ptr + (g * HS + j)[:, None] * LOWRANK + (r0 + offs_r)[None, :])
        acc = tl.dot(sa, tl.trans(wb), acc)
        if it % NR == NR - 1:
            out += _sigmoid_tanh(acc) * xn.to(tl.float32)
            acc = tl.zeros([BLOCK_T, BLOCK_J], tl.float32)
            xn = tl.load(xn_rows + (g + 1) * HS, mask=mr[:, None] & (g + 1 < HC), other=0.0)
    tl.store(out_ptr + rows64[:, None] * HS + j[None, :], (out * inv_hc).to(dtype), mask=mr[:, None])


@triton.jit
def _gr_combine_kernel(
    y_ptr,
    r_ptr,
    inj_ptr,
    out_ptr,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    g = offs // HS
    j = offs - g * HS
    logit = tl.load(inj_ptr + row * HC + g)
    a = 2.0 * tl.sigmoid(logit * inv_hc)
    y = tl.load(y_ptr + row * HS + j).to(tl.float32)
    res = tl.load(r_ptr + row * HC * HS + offs).to(tl.float32)
    tl.store(out_ptr + row * HC * HS + offs, (res + a * y).to(out_ptr.dtype.element_ty))


_state = {}


def _buffers(device: torch.device, lowrank: int, n_inj: int):
    key = (device, lowrank, n_inj)
    buf = _state.get(key)
    if buf is None:
        buf = (
            torch.zeros(2, dtype=torch.int32, device=device),
            torch.empty((MAX_ROWS, lowrank), dtype=torch.float32, device=device),
        )
        _state[key] = buf
    return buf


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def supported(x_normed: torch.Tensor, hc: int, hs: int, lowrank: int) -> bool:
    return (
        x_normed.is_cuda
        and max(hs // 16, triton.cdiv(lowrank + hc, 2)) <= _sm_count(x_normed.device.index) - 2
        and x_normed.dim() == 2
        and 0 < x_normed.shape[0] <= MAX_ROWS
        and x_normed.dtype in (torch.bfloat16, torch.float16)
        and x_normed.is_contiguous()
        and x_normed.shape[1] == hc * hs
        and hs % 16 == 0
        and triton.next_power_of_2(lowrank) == lowrank
        and triton.next_power_of_2(hc * hs) == hc * hs
        and triton.next_power_of_2(hc) == hc
    )


def gr_mix(
    x_normed: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    lowrank: int,
    block_o: int = 2,
    block_j: int = 16,
    num_warps: int = 8,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Returns ``(mixed [T, hs], inject_logits [T, n_inj] fp32 or None)``."""
    rows, k = x_normed.shape
    n_inj = w_down_inject.shape[0] - lowrank
    device = x_normed.device
    counters, t_buf = _buffers(device, lowrank, n_inj)
    out = torch.empty((rows, hs), dtype=x_normed.dtype, device=device)
    inj = torch.empty((rows, max(n_inj, 1)), dtype=torch.float32, device=device)
    tiles = max(triton.cdiv(lowrank + n_inj, block_o), hs // block_j)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    num_ctas = min(tiles, sm_count - 2)
    _gr_mix_kernel[(num_ctas,)](
        x_normed,
        w_down_inject,
        w_up,
        t_buf,
        inj,
        out,
        counters,
        rows,
        num_ctas,
        1.0 / hc,
        K=k,
        LOWRANK=lowrank,
        N_INJ=n_inj,
        HC=hc,
        HS=hs,
        ROWS=triton.next_power_of_2(rows),
        BLOCK_O=block_o,
        BLOCK_J=block_j,
        num_warps=num_warps,
    )
    return out, (inj if n_inj > 0 else None)


def gr_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows = residual.shape[0]
    out = torch.empty_like(residual)
    block = 1024
    _gr_combine_kernel[(rows, hc * hs // block)](
        block_output,
        residual,
        inject_logits,
        out,
        1.0 / hc,
        HC=hc,
        HS=hs,
        BLOCK=block,
        num_warps=4,
    )
    return out


def _xn_buffer(device: torch.device, k: int, dtype: torch.dtype) -> torch.Tensor:
    key = ("xn", device, k, dtype)
    buf = _state.get(key)
    if buf is None:
        buf = torch.empty((MAX_ROWS, k), dtype=dtype, device=device)
        _state[key] = buf
    return buf


def gr_norm_mix(
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    lowrank: int,
    block_output: Optional[torch.Tensor] = None,
    inject_prev: Optional[torch.Tensor] = None,
    num_warps: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``[h = combine(block_output, residual, inject_prev)] -> norm -> mix``.

    Returns ``(mixed [T, hs], h [T, hc*hs], inject_logits [T, n_inj] or None)``;
    ``h`` is ``residual`` itself when there is nothing to combine.
    """
    rows, k = residual.shape
    n_inj = w_down_inject.shape[0] - lowrank
    device = residual.device
    counters, t_buf = _buffers(device, lowrank, n_inj)
    xn_buf = _xn_buffer(device, k, residual.dtype)
    has_combine = block_output is not None
    h = torch.empty_like(residual) if has_combine else residual
    out = torch.empty((rows, hs), dtype=residual.dtype, device=device)
    inj = torch.empty((rows, max(n_inj, 1)), dtype=torch.float32, device=device)
    block_j = 16
    block_o = 2
    num_ctas = max(hs // block_j, triton.cdiv(lowrank + n_inj, block_o))
    # Every CTA must be co-resident for the grid barrier (checked by supported()).
    _gr_norm_mix_kernel[(num_ctas,)](
        residual,
        block_output if has_combine else residual,
        inject_prev if has_combine else inj,
        norm_weight,
        w_down_inject,
        w_up,
        h,
        xn_buf,
        t_buf,
        inj,
        out,
        counters,
        rows,
        num_ctas,
        1.0 / hc,
        eps,
        HAS_COMBINE=has_combine,
        K=k,
        LOWRANK=lowrank,
        N_INJ=n_inj,
        HC=hc,
        HS=hs,
        ROWS=triton.next_power_of_2(rows),
        BLOCK_O=block_o,
        BLOCK_J=block_j,
        PDL=PDL,
        num_warps=num_warps,
        launch_pdl=PDL,
    )
    return out, h, (inj if n_inj > 0 else None)


# Prefill GR (rows > FAST_ROWS): combine + norm + inject logits per row, the
# down projection on cuBLAS, then the up projection fused with the gated mean.
TILED_BLOCK_T = 64
TILED_BLOCK_J = 128
TILED_BLOCK_R = 64
TILED_WARPS = 4
TILED_STAGES = 3


def tiled_supported(residual: torch.Tensor, hc: int, hs: int, lowrank: int) -> bool:
    return (
        residual.is_cuda
        and residual.dim() == 2
        and residual.shape[0] > 0
        and residual.dtype in (torch.bfloat16, torch.float16)
        and residual.is_contiguous()
        and residual.shape[1] == hc * hs
        and hs % TILED_BLOCK_J == 0
        and lowrank % TILED_BLOCK_R == 0
        and triton.next_power_of_2(lowrank) == lowrank
        and triton.next_power_of_2(hs) == hs
        and triton.next_power_of_2(hc) == hc
    )


def gr_norm_mix_tiled(
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    lowrank: int,
    block_output: Optional[torch.Tensor] = None,
    inject_prev: Optional[torch.Tensor] = None,
    block_t: int = TILED_BLOCK_T,
    block_j: int = TILED_BLOCK_J,
    block_r: int = TILED_BLOCK_R,
    num_warps: int = TILED_WARPS,
    num_stages: int = TILED_STAGES,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Same contract as ``gr_norm_mix`` for any number of rows."""
    rows, k = residual.shape
    n_inj = w_down_inject.shape[0] - lowrank
    device = residual.device
    has_combine = block_output is not None
    h = torch.empty_like(residual) if has_combine else residual
    xn = torch.empty_like(residual)
    inj = torch.empty((rows, max(n_inj, 1)), dtype=torch.float32, device=device)
    _gr_combine_norm_kernel[(rows,)](
        residual,
        block_output if has_combine else residual,
        inject_prev if has_combine else inj,
        norm_weight,
        w_down_inject[lowrank:] if n_inj > 0 else w_down_inject,
        h,
        xn,
        inj,
        1.0 / hc,
        eps,
        HAS_COMBINE=has_combine,
        N_INJ=n_inj,
        HC=hc,
        HS=hs,
        num_warps=4,
    )
    t_down = torch.nn.functional.linear(xn, w_down_inject[:lowrank])
    s_up = torch.empty_like(t_down)
    _gr_silu_kernel[(triton.cdiv(t_down.numel(), 1024),)](t_down, s_up, t_down.numel(), 1.0 / hc, BLOCK=1024)
    out = torch.empty((rows, hs), dtype=residual.dtype, device=device)
    _gr_up_mix_kernel[(triton.cdiv(rows, block_t), hs // block_j)](
        s_up,
        xn,
        w_up,
        out,
        rows,
        1.0 / hc,
        HC=hc,
        HS=hs,
        LOWRANK=lowrank,
        BLOCK_T=block_t,
        BLOCK_J=block_j,
        BLOCK_R=block_r,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, h, (inj if n_inj > 0 else None)


class PendingGR:
    """A GR combine whose result is produced by the next ``FusedGatedResidual.mix``."""

    __slots__ = ("block_output", "residual", "inject_logits", "hc", "hs")

    def __init__(self, block_output, residual, inject_logits, hc, hs):
        self.block_output = block_output
        self.residual = residual
        self.inject_logits = inject_logits
        self.hc = hc
        self.hs = hs

    @property
    def shape(self):
        return self.residual.shape

    def materialize(self) -> torch.Tensor:
        return gr_combine(self.block_output, self.residual, self.inject_logits, self.hc, self.hs)


def materialize(hidden_states):
    return hidden_states.materialize() if isinstance(hidden_states, PendingGR) else hidden_states


class FusedGatedResidual(GatedResidual):
    """``GatedResidual`` whose mix/combine use the kernels above.

    The fast-path ``mix`` returns a 3-tuple residual ``(hyper_input, normed or
    None, inject_logits)``; ``combine`` accepts both that and the native
    2-tuple.  With ``fuse_norm`` the grouped RMSNorm runs inside the mix kernel
    and ``combine_deferred`` hands the combine to the next ``mix`` as a
    ``PendingGR``.  ``tiled`` routes rows beyond ``FAST_ROWS`` (prefill) to
    ``gr_norm_mix_tiled``.
    """

    _utu_w_di: Optional[torch.Tensor] = None
    fuse_norm: bool = False
    tiled: bool = False

    def prepare_fused(self) -> bool:
        cfg = self.config
        if not cfg.hc_per_branch_norm or not hasattr(self, "input_mix_weight_down"):
            return False
        lowrank = cfg.hc_lowrank
        weights = [self.input_mix_weight_down.weight.data]
        if hasattr(self, "block_inject_weight"):
            weights.append(self.block_inject_weight.weight.data)
        fused = torch.cat(weights, dim=0).contiguous()
        self.input_mix_weight_down.weight.data = fused[:lowrank]
        if hasattr(self, "block_inject_weight"):
            self.block_inject_weight.weight.data = fused[lowrank:]
        self.input_mix_weight_up.weight.data = self.input_mix_weight_up.weight.data.contiguous()
        self._utu_w_di = fused
        return True

    def _fast(self, hyper_input: torch.Tensor) -> bool:
        return (
            self._utu_w_di is not None
            and 0 < hyper_input.shape[0] <= FAST_ROWS
            and hyper_input.is_contiguous()
            and supported(hyper_input, self.hc_count, self.hidden_size, self.config.hc_lowrank)
        )

    def _tiled(self, hyper_input: torch.Tensor) -> bool:
        return (
            self.tiled
            and self._utu_w_di is not None
            and hyper_input.shape[0] > FAST_ROWS
            and tiled_supported(hyper_input, self.hc_count, self.hidden_size, self.config.hc_lowrank)
        )

    def _norm_mix(self, kernel, residual, block_output=None, inject_prev=None):
        mixed, h, inj = kernel(
            residual,
            self.hc_norm.weight,
            self.hc_norm.variance_epsilon,
            self._utu_w_di,
            self.input_mix_weight_up.weight,
            self.hc_count,
            self.hidden_size,
            self.config.hc_lowrank,
            block_output=block_output,
            inject_prev=inject_prev,
        )
        return mixed, (h, None, inj)

    def mix(self, hyper_input):
        if isinstance(hyper_input, PendingGR):
            pending = hyper_input
            if self.fuse_norm and self._fast(pending.residual):
                return self._norm_mix(gr_norm_mix, pending.residual, pending.block_output, pending.inject_logits)
            if self._tiled(pending.residual):
                return self._norm_mix(
                    gr_norm_mix_tiled, pending.residual, pending.block_output, pending.inject_logits
                )
            hyper_input = pending.materialize()
        if self._tiled(hyper_input):
            return self._norm_mix(gr_norm_mix_tiled, hyper_input)
        if not self._fast(hyper_input):
            return super().mix(hyper_input)
        if self.fuse_norm:
            return self._norm_mix(gr_norm_mix, hyper_input)
        normed = self.hc_norm(hyper_input)
        mixed, inj = gr_mix(
            normed,
            self._utu_w_di,
            self.input_mix_weight_up.weight,
            self.hc_count,
            self.hidden_size,
            self.config.hc_lowrank,
        )
        return mixed, (hyper_input, normed, inj)

    def combine(self, block_output: torch.Tensor, residuals) -> torch.Tensor:
        if len(residuals) == 3:
            hyper_input, normed, inj = residuals
            if inj is not None and block_output.dtype == hyper_input.dtype:
                return gr_combine(
                    block_output.contiguous(), hyper_input, inj, self.hc_count, self.hidden_size
                )
            residuals = (hyper_input, normed)
        return super().combine(block_output, residuals)

    def combine_deferred(self, block_output: torch.Tensor, residuals):
        """``combine`` that, on the fused path, leaves the work to the next ``mix``."""
        if (
            self.fuse_norm
            and len(residuals) == 3
            and residuals[2] is not None
            and block_output.dtype == residuals[0].dtype
        ):
            return PendingGR(
                block_output.contiguous(), residuals[0], residuals[2], self.hc_count, self.hidden_size
            )
        return self.combine(block_output, residuals)
