"""Fused KDA prefill input preparation and output (safe gate).

In the serving layout q / k / v are column views of the packed conv output, so
SGLang's chunk_kda first runs three strided ``.contiguous()`` copies, two
l2norm kernels, (for a raw beta) a beta cast + sigmoid, and the gate activation
+ chunk cumsum before the intra-chunk kernels.  One token-parallel kernel per (64-token chunk,
head) reads the raw views once and writes everything FLA's intra-chunk solve
consumes (normalized q / k, contiguous v, the fp32 log2 gate cumsum, sigmoid
of a raw beta) plus qg = bf16(bf16(q * scale) * exp2(g)), so the output kernel reads one
bf16 operand instead of q and the fp32 g.  The intra-chunk solve and the state
recurrence are FLA's (or utu_kda_scan's, whichever
kda.chunk_gated_delta_rule_fwd_h dispatches), with the same arguments
chunk_kda_fwd passes.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.kernels.ops.attention.fla.op import exp2

BT = 64
RCP_LN2 = tl.constexpr(1.4426950408889634)
L2NORM_EPS = 1e-6
# (num_warps, num_stages) of the prep kernel; (BK, BV, num_warps, num_stages) of the output kernel.
PREP_CFG = (8, 1)
# (GROUPS, num_warps, num_stages, maxnreg) of the conv + prep kernel.
CONV_PREP_CFG = (3, 16, 1, 64)
# (BT, BN, num_warps, num_stages) of the tiled causal conv.
CONV_CFG = (64, 128, 4, 1)
OUT_CFG = (64, 64, 4, 2)


@triton.jit(do_not_specialize=["T"])
def _kda_prep_kernel(
    q, k, v, g, beta, A_log, dt_bias,
    qn, kn, vc, qg, gk, bf,
    cu_seqlens, chunk_indices, T, valid_rows,
    s_q, s_k, s_v, s_g, s_b,
    scale, lower_bound, eps,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BETA_RAW: tl.constexpr,
    VALID: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos

    rows = (bos + i_t * BT + tl.arange(0, BT)).to(tl.int64)
    m = (i_t * BT + tl.arange(0, BT)) < T
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    out_k = (rows[:, None] * H + i_h) * K + o_k[None, :]
    mk = m[:, None]

    x = tl.load(q + rows[:, None] * s_q + i_h * K + o_k[None, :], mask=mk, other=0.0).to(tl.float32)
    x = (x / tl.sqrt(tl.sum(x * x, 1) + eps)[:, None]).to(tl.bfloat16)
    tl.store(qn + out_k, x, mask=mk)
    b_q = (x * scale).to(tl.bfloat16)

    x = tl.load(k + rows[:, None] * s_k + i_h * K + o_k[None, :], mask=mk, other=0.0).to(tl.float32)
    tl.store(kn + out_k, (x / tl.sqrt(tl.sum(x * x, 1) + eps)[:, None]).to(tl.bfloat16), mask=mk)

    x = tl.load(v + rows[:, None] * s_v + i_h * V + o_v[None, :], mask=mk, other=0.0)
    tl.store(vc + (rows[:, None] * H + i_h) * V + o_v[None, :], x, mask=mk)

    x = tl.load(g + rows[:, None] * s_g + i_h * K + o_k[None, :], mask=mk, other=0.0).to(tl.float32)
    x = x + tl.load(dt_bias + i_h * K + o_k).to(tl.float32)[None, :]
    a = lower_bound * tl.sigmoid(tl.exp(tl.load(A_log + i_h).to(tl.float32)) * x)
    if VALID:
        # Rows from valid_rows on (pad): no decay and beta = 0, so the recurrence skips them.
        live = rows < tl.load(valid_rows)
        a = tl.where(live[:, None], a, 0.0)
    gc = tl.cumsum(tl.where(mk, a, 0.0), 0) * RCP_LN2
    tl.store(gk + out_k, gc, mask=mk)
    tl.store(qg + out_k, (b_q * exp2(gc)).to(tl.bfloat16), mask=mk)

    if BETA_RAW:
        b = tl.load(beta + rows * s_b + i_h, mask=m, other=0.0).to(tl.float32)
        b = tl.sigmoid(b)
        if VALID:
            b = tl.where(live, b, 0.0)
        tl.store(bf + rows * H + i_h, b, mask=m)
    elif VALID:
        b = tl.load(beta + rows * s_b + i_h, mask=m, other=0.0).to(tl.float32)
        tl.store(bf + rows * H + i_h, tl.where(live, b, 0.0), mask=m)


@triton.jit
def _conv_silu(x, s_x, T, prev, init, w, b, s_wd, s_ww, t0, col, D: tl.constexpr, K: tl.constexpr,
               W1: tl.constexpr, HAS_BIAS: tl.constexpr, BT: tl.constexpr, FIRST: tl.constexpr):
    """Rows t0 ... t0 + BT - 1, columns col ... col + K - 1 of SGLang's causal_conv1d_fn (silu)
    output, bitwise: same fp32 accumulation order over the taps of x's dtype.  FIRST: rows
    before 0 come from the conv state prev [1, W1, D] (zeros unless init)."""
    cols = col + tl.arange(0, K)
    # Per-column operands are loaded as [BT, K] broadcasts: a [K] load would be converted to the
    # tile layout through shared memory (two barriers per tap).
    bcast = cols[None, :] + tl.zeros([BT, 1], dtype=tl.int32)
    if HAS_BIAS:
        acc = tl.load(b + bcast).to(tl.float32)
    else:
        acc = tl.zeros([BT, K], dtype=tl.float32)
    for j in tl.static_range(W1 + 1):
        p = tl.make_block_ptr(x, (T, D), (s_x, 1), (t0 - W1 + j, col), (BT, K), (1, 0))
        xv = tl.load(p, boundary_check=(0,), padding_option="zero")
        if FIRST:
            r = tl.arange(0, BT) - W1 + j
            hv = tl.load(prev + (W1 + r)[:, None] * D + cols[None, :], mask=(r < 0)[:, None] & init, other=0.0)
            xv = tl.where((r >= 0)[:, None], xv, hv.to(xv.dtype))
        acc += xv * tl.load(w + bcast * s_wd + j * s_ww)
    acc = acc / (1 + tl.exp(-acc))
    return acc.to(x.dtype.element_ty)


@triton.jit(do_not_specialize=["T"])
def _conv_silu_kernel(x, prev, has_init, conv_w, conv_b, out, T, s_x, s_wd, s_ww, D: tl.constexpr,
                      W1: tl.constexpr, HAS_BIAS: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
    i_t, i_d = tl.program_id(0), tl.program_id(1)
    init = tl.load(has_init).to(tl.int1)
    if i_t == 0:
        y = _conv_silu(x, s_x, T, prev, init, conv_w, conv_b, s_wd, s_ww, 0, i_d * BN, D, BN, W1, HAS_BIAS, BT, True)
    else:
        y = _conv_silu(x, s_x, T, prev, init, conv_w, conv_b, s_wd, s_ww, i_t * BT, i_d * BN, D, BN, W1, HAS_BIAS,
                       BT, False)
    p = tl.make_block_ptr(out, (T, D), (D, 1), (i_t * BT, i_d * BN), (BT, BN), (1, 0))
    tl.store(p, y, boundary_check=(0,))


@triton.jit
def _conv_prep_body(
    x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf,
    T, valid_rows, s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h,
    H: tl.constexpr, K: tl.constexpr, W1: tl.constexpr, HAS_BIAS: tl.constexpr, BT: tl.constexpr,
    VALID: tl.constexpr, FIRST: tl.constexpr, DO_Q: tl.constexpr, DO_K: tl.constexpr, DO_V: tl.constexpr,
):
    t0 = i_t * BT
    o_t = t0 + tl.arange(0, BT)
    m = o_t < T
    rows = o_t.to(tl.int64)
    o_k = tl.arange(0, K)
    out_k = (rows[:, None] * H + i_h) * K + o_k[None, :]
    mk = m[:, None]
    D: tl.constexpr = 3 * H * K

    if DO_Q:
        x_q = _conv_silu(x, s_x, T, prev, init, conv_w, conv_b, s_wd, s_ww, t0, i_h * K, D, K, W1, HAS_BIAS, BT,
                         FIRST)
        xf = x_q.to(tl.float32)
        xf = (xf / tl.sqrt(tl.sum(xf * xf, 1) + eps)[:, None]).to(tl.bfloat16)
        tl.store(qn + out_k, xf, mask=mk)
        b_q = (xf * scale).to(tl.bfloat16)

        xf = tl.load(g + rows[:, None] * s_g + i_h * K + o_k[None, :], mask=mk, other=0.0).to(tl.float32)
        xf = xf + tl.load(dt_bias + i_h * K + o_k).to(tl.float32)[None, :]
        a = lower_bound * tl.sigmoid(tl.exp(tl.load(A_log + i_h).to(tl.float32)) * xf)
        if VALID:
            live = rows < tl.load(valid_rows)
            a = tl.where(live[:, None], a, 0.0)
        gc = tl.cumsum(tl.where(mk, a, 0.0), 0) * RCP_LN2
        tl.store(gk + out_k, gc, mask=mk)
        tl.store(qg + out_k, (b_q * exp2(gc)).to(tl.bfloat16), mask=mk)

        if VALID:
            b = tl.load(beta + rows * s_b + i_h, mask=m, other=0.0).to(tl.float32)
            tl.store(bf + rows * H + i_h, tl.where(live, b, 0.0), mask=m)

    if DO_K:
        x_k = _conv_silu(x, s_x, T, prev, init, conv_w, conv_b, s_wd, s_ww, t0, H * K + i_h * K, D, K, W1, HAS_BIAS,
                         BT, FIRST)
        xf = x_k.to(tl.float32)
        tl.store(kn + out_k, (xf / tl.sqrt(tl.sum(xf * xf, 1) + eps)[:, None]).to(tl.bfloat16), mask=mk)

    if DO_V:
        x_v = _conv_silu(x, s_x, T, prev, init, conv_w, conv_b, s_wd, s_ww, t0, 2 * H * K + i_h * K, D, K, W1,
                         HAS_BIAS, BT, FIRST)
        tl.store(vc + out_k, x_v, mask=mk)


@triton.jit
def _conv_prep_part(
    x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf,
    T, valid_rows, s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h,
    H: tl.constexpr, K: tl.constexpr, W1: tl.constexpr, HAS_BIAS: tl.constexpr, BT: tl.constexpr,
    VALID: tl.constexpr, DO_Q: tl.constexpr, DO_K: tl.constexpr, DO_V: tl.constexpr,
):
    if i_t == 0:
        _conv_prep_body(x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, T, valid_rows,
                        s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h, H, K, W1, HAS_BIAS, BT, VALID,
                        True, DO_Q, DO_K, DO_V)
    else:
        _conv_prep_body(x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, T, valid_rows,
                        s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h, H, K, W1, HAS_BIAS, BT, VALID,
                        False, DO_Q, DO_K, DO_V)


@triton.jit(do_not_specialize=["T"])
def _kda_conv_prep_kernel(
    x, prev, has_init, conv_w, conv_b, g, beta, A_log, dt_bias,
    qn, kn, vc, qg, gk, bf,
    T, valid_rows, s_x, s_g, s_b, s_wd, s_ww,
    scale, lower_bound, eps,
    H: tl.constexpr, K: tl.constexpr, W1: tl.constexpr, HAS_BIAS: tl.constexpr, BT: tl.constexpr,
    VALID: tl.constexpr, GROUPS: tl.constexpr,
):
    """_kda_prep_kernel for one sequence of T rows, reading q / k / v as the causal conv (+ silu)
    of the packed pre-conv x [T, 3 * H * K] instead of the conv output; beta is the activated
    fp32 beta (BETA_RAW=False).  Axis 2 splits the work in GROUPS programs: q | k | v (1),
    q | k + v (2) or q, k, v (3); q carries the gate and beta."""
    i_t, i_h, i_s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    init = tl.load(has_init).to(tl.int1)
    if GROUPS == 1:
        _conv_prep_part(x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, T, valid_rows,
                        s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h, H, K, W1, HAS_BIAS, BT, VALID,
                        True, True, True)
    elif GROUPS == 2:
        if i_s == 0:
            _conv_prep_part(x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, T,
                            valid_rows, s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h, H, K, W1,
                            HAS_BIAS, BT, VALID, True, False, False)
        else:
            _conv_prep_part(x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, T,
                            valid_rows, s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h, H, K, W1,
                            HAS_BIAS, BT, VALID, False, True, True)
    else:
        if i_s == 0:
            _conv_prep_part(x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, T,
                            valid_rows, s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h, H, K, W1,
                            HAS_BIAS, BT, VALID, True, False, False)
        elif i_s == 1:
            _conv_prep_part(x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, T,
                            valid_rows, s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h, H, K, W1,
                            HAS_BIAS, BT, VALID, False, True, False)
        else:
            _conv_prep_part(x, prev, init, conv_w, conv_b, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, T,
                            valid_rows, s_x, s_g, s_b, s_wd, s_ww, scale, lower_bound, eps, i_t, i_h, H, K, W1,
                            HAS_BIAS, BT, VALID, False, False, True)


@triton.jit(do_not_specialize=["T"])
def _kda_out_kernel(
    qg, v_new, h, aqk, o, cu_seqlens, chunk_indices, T, valid_rows,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, VALID: tl.constexpr,
):
    i_v, i_tg, i_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n = tl.load(chunk_indices + i_tg * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + i_tg * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    for i_k in tl.static_range(K // BK):
        p_q = tl.make_block_ptr(qg + (bos * H + i_h).to(tl.int64) * K, (T, K), (H * K, 1),
                                (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_h = tl.make_block_ptr(h + (i_tg * H + i_h).to(tl.int64) * V * K, (V, K), (K, 1),
                                (i_v * BV, i_k * BK), (BV, BK), (1, 0))
        b_o += tl.dot(tl.load(p_q, boundary_check=(0, 1)), tl.trans(tl.load(p_h, boundary_check=(0, 1))))
    o_i = tl.arange(0, BT)
    p_A = tl.make_block_ptr(aqk + (bos * H + i_h).to(tl.int64) * BT, (T, BT), (H * BT, 1),
                            (i_t * BT, 0), (BT, BT), (1, 0))
    # The intra kernels leave the blocks above the diagonal unwritten.
    b_A = tl.where(o_i[:, None] >= o_i[None, :], tl.load(p_A, boundary_check=(0, 1)), 0.0)
    p_v = tl.make_block_ptr(v_new + (bos * H + i_h).to(tl.int64) * V, (T, V), (H * V, 1),
                            (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    b_v = tl.load(p_v, boundary_check=(0, 1))
    b_o += tl.dot(b_A.to(b_v.dtype), b_v)
    if VALID:
        b_o = tl.where((bos + i_t * BT + o_i < tl.load(valid_rows))[:, None], b_o, 0.0)
    p_o = tl.make_block_ptr(o + (bos * H + i_h).to(tl.int64) * V, (T, V), (H * V, 1),
                            (i_t * BT, i_v * BV), (BT, BV), (1, 0))
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _gated_rmsnorm_kernel(x, g, y, w, eps, T, s_g, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    # FLA layer_norm_gated_fwd_kernel (RMS, weight, sigmoid gate) with the gate read in place
    # from its [tokens, H * D] column slice (row stride s_g) instead of a contiguous copy.
    i_t = tl.program_id(0)
    o_d = tl.arange(0, D)
    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, D), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)
    b_y = b_x * b_rstd[:, None] * tl.load(w + o_d).to(tl.float32)[None, :]
    rows = i_t * BT + tl.arange(0, BT)
    p_g = g + (rows // H).to(tl.int64)[:, None] * s_g + (rows % H)[:, None] * D + o_d[None, :]
    b_g = tl.load(p_g, mask=(rows < T)[:, None], other=0.0).to(tl.float32)
    b_y = b_y * tl.sigmoid(b_g)
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, D), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


def gated_rmsnorm(x, g, weight, eps):
    """RMSNorm(x) * weight * sigmoid(g) per head, in place like FusedRMSNormGated: x [..., H, D]
    contiguous, g [tokens, H * D] with unit column stride (any row stride)."""
    H, D = x.shape[-2], x.shape[-1]
    assert x.is_contiguous() and g.stride(-1) == 1 and g.shape[-1] == H * D
    T = x.numel() // D
    _gated_rmsnorm_kernel[(triton.cdiv(T, 32),)](x, g, x, weight, eps, T, g.stride(0), H=H, D=D, BT=32, num_warps=4)
    return x


def _rows_ok(x, D):
    return x.dim() == 4 and x.shape[0] == 1 and x.shape[-1] == D and x.stride(-1) == 1 and x.stride(-2) == D


def supported(q, k, v, g, beta, A_log, dt_bias, lower_bound, use_qk_l2norm_in_kernel, beta_is_raw, cu_seqlens,
              initial_state, initial_state_indices) -> bool:
    if not use_qk_l2norm_in_kernel or A_log is None or dt_bias is None or lower_bound is None:
        return False
    if cu_seqlens is None or initial_state is None or initial_state_indices is None:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    H, K, V = q.shape[-2], q.shape[-1], v.shape[-1]
    if K != 128 or V != 128 or k.shape[-2] != H or v.shape[-2] != H or tuple(g.shape) != tuple(q.shape):
        return False
    if not all(_rows_ok(x, d) for x, d in ((q, K), (k, K), (v, V), (g, K))):
        return False
    if beta.dim() != 3 or beta.shape[-1] != H or beta.stride(-1) != 1:
        return False
    if not beta_is_raw and (beta.dtype != torch.float32 or not beta.is_contiguous()):
        return False
    return A_log.numel() == H and dt_bias.numel() == H * K and dt_bias.is_contiguous()


def prep(q, k, v, g, beta, scale, cu_seqlens, chunk_indices, A_log, dt_bias, lower_bound, beta_is_raw=True,
         valid_rows=None):
    """``valid_rows`` (device int64 [1], one sequence): rows from it on are pad, with no decay
    and beta = 0."""
    _, T, H, K = q.shape
    V = v.shape[-1]
    qn = q.new_empty(1, T, H, K)
    kn = torch.empty_like(qn)
    qg = torch.empty_like(qn)
    vc = v.new_empty(1, T, H, V)
    gk = torch.empty(1, T, H, K, device=q.device, dtype=torch.float32)
    fresh = beta_is_raw or valid_rows is not None
    bf = torch.empty(1, T, H, device=q.device, dtype=torch.float32) if fresh else beta
    nw, ns = PREP_CFG
    _kda_prep_kernel[(chunk_indices.shape[0], H)](
        q, k, v, g, beta, A_log, dt_bias, qn, kn, vc, qg, gk, bf, cu_seqlens, chunk_indices, T, valid_rows,
        q.stride(1), k.stride(1), v.stride(1), g.stride(1), beta.stride(1),
        float(scale), float(lower_bound), L2NORM_EPS,
        H=H, K=K, V=V, BT=BT, BETA_RAW=beta_is_raw, VALID=valid_rows is not None, num_warps=nw, num_stages=ns,
    )
    return qn, kn, vc, qg, gk, bf


def conv_silu(x, prev, has_init, conv_w, conv_b, T):
    """``causal_conv1d_fn`` (silu, one sequence of the first T rows of x [>= T, D], conv state
    prev [1, W1, D] used when has_init, left unchanged) as a contiguous [T, D], bitwise equal."""
    D = x.shape[1]
    W1 = prev.shape[-2]
    assert x.stride(1) == 1 and prev.is_contiguous() and prev.shape[-1] == D and conv_w.shape == (D, W1 + 1)
    out = x.new_empty(T, D)
    bt, bn, nw, ns = CONV_CFG
    assert D % bn == 0
    _conv_silu_kernel[(triton.cdiv(T, bt), D // bn)](
        x, prev, has_init, conv_w, conv_w if conv_b is None else conv_b, out, T, x.stride(0), conv_w.stride(0),
        conv_w.stride(1), D=D, W1=W1, HAS_BIAS=conv_b is not None, BT=bt, BN=bn, num_warps=nw, num_stages=ns,
    )
    return out


def conv_prep(x, prev, has_init, conv_w, conv_b, g, beta, scale, T, H, K, A_log, dt_bias, lower_bound,
              valid_rows=None):
    """``causal_conv1d_fn`` (silu, one sequence of T rows, conv state prev [1, W1, D] used when
    has_init) + ``prep`` with an activated fp32 beta, in one kernel and bitwise equal.
    x [>= T, D = 3 * H * K] pre-conv q | k | v (unit column stride), conv_w [D, W1 + 1]."""
    D = x.shape[1]
    assert D == 3 * H * K and x.stride(1) == 1 and prev.is_contiguous() and prev.shape[-1] == D
    assert beta.dtype == torch.float32 and beta.stride(-1) == 1
    W1 = prev.shape[-2]
    assert conv_w.shape == (D, W1 + 1)
    qn = x.new_empty(1, T, H, K)
    kn = torch.empty_like(qn)
    qg = torch.empty_like(qn)
    vc = torch.empty_like(qn)
    gk = torch.empty(1, T, H, K, device=x.device, dtype=torch.float32)
    bf = beta if valid_rows is None else torch.empty(1, T, H, device=x.device, dtype=torch.float32)
    groups, nw, ns, maxnreg = CONV_PREP_CFG
    _kda_conv_prep_kernel[(triton.cdiv(T, BT), H, groups)](
        x, prev, has_init, conv_w, conv_w if conv_b is None else conv_b, g, beta, A_log, dt_bias,
        qn, kn, vc, qg, gk, bf, T, valid_rows, x.stride(0), g.stride(1), beta.stride(1), conv_w.stride(0),
        conv_w.stride(1), float(scale), float(lower_bound), L2NORM_EPS,
        H=H, K=K, W1=W1, HAS_BIAS=conv_b is not None, BT=BT, VALID=valid_rows is not None, GROUPS=groups,
        num_warps=nw, num_stages=ns, maxnreg=maxnreg,
    )
    return qn, kn, vc, qg, gk, bf


def output(qg, v_new, h, aqk, cu_seqlens, chunk_indices, valid_rows=None):
    """``valid_rows`` as in ``prep``: the pad rows of the output are zero."""
    _, T, H, K = qg.shape
    V = v_new.shape[-1]
    o = torch.empty_like(v_new)
    bk, bv, nw, ns = OUT_CFG
    _kda_out_kernel[(triton.cdiv(V, bv), chunk_indices.shape[0], H)](
        qg, v_new, h, aqk, o, cu_seqlens, chunk_indices, T, valid_rows,
        H=H, K=K, V=V, BT=BT, BK=bk, BV=bv, VALID=valid_rows is not None, num_warps=nw, num_stages=ns,
    )
    return o


def chunk_kda(q, k, v, g, beta, scale, initial_state, initial_state_indices, cu_seqlens, A_log, dt_bias,
              lower_bound, beta_is_raw=True, output_intermediate_states=False, track_state=None,
              track_chunk_idx=None):
    from sglang.kernels.ops.attention.fla import kda as kda_mod
    from sglang.kernels.ops.attention.fla.chunk_intra import chunk_kda_fwd_intra

    H, K = q.shape[-2], q.shape[-1]
    if scale is None:
        scale = K ** -0.5
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    qn, kn, vc, qg, gk, bf = prep(q, k, v, g, beta, scale, cu_seqlens, chunk_indices, A_log, dt_bias, lower_bound,
                                  beta_is_raw)
    small_grid = chunk_indices.shape[0] * H <= 256
    w, u, _, kg, aqk, _ = chunk_kda_fwd_intra(
        q=qn, k=kn, v=vc, gk=gk, beta=bf, scale=scale, cu_seqlens=cu_seqlens, chunk_size=BT,
        chunk_indices=chunk_indices, safe_gate=True, fuse_diagonal=small_grid, fuse_recompute=small_grid,
    )
    del qn, kn, vc, bf
    h, v_new = kda_mod.chunk_gated_delta_rule_fwd_h(
        k=kg, w=w, u=u, gk=gk, initial_state=initial_state, initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, use_exp2=True, track_state=track_state,
        track_chunk_idx=track_chunk_idx,
    )
    del w, u, kg, gk
    o = output(qg, v_new, h, aqk, cu_seqlens, chunk_indices)
    if output_intermediate_states:
        return o, h
    return o


_patched = False


def patch() -> bool:
    """Route eligible chunk_kda calls (kda module and the Triton KDA backend) here."""
    global _patched
    if _patched:
        return True
    from sglang.kernels.ops.attention.fla import kda as kda_mod

    orig = kda_mod.chunk_kda

    def chunk_kda_entry(q, k, v, g, beta, scale=None, initial_state=None, initial_state_indices=None,
                        use_qk_l2norm_in_kernel=False, cu_seqlens=None, A_log=None, dt_bias=None, lower_bound=None,
                        output_intermediate_states=False, track_state=None, track_chunk_idx=None, beta_is_raw=False,
                        **kwargs):
        if supported(q, k, v, g, beta, A_log, dt_bias, lower_bound, use_qk_l2norm_in_kernel, beta_is_raw,
                     cu_seqlens, initial_state, initial_state_indices):
            return chunk_kda(q, k, v, g, beta, scale, initial_state, initial_state_indices, cu_seqlens, A_log,
                             dt_bias, lower_bound, beta_is_raw, output_intermediate_states, track_state,
                             track_chunk_idx)
        return orig(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=initial_state,
                    initial_state_indices=initial_state_indices, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    cu_seqlens=cu_seqlens, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound,
                    output_intermediate_states=output_intermediate_states, track_state=track_state,
                    track_chunk_idx=track_chunk_idx, beta_is_raw=beta_is_raw, **kwargs)

    chunk_kda_entry.__wrapped_reference__ = orig
    kda_mod.chunk_kda = chunk_kda_entry
    try:
        from sglang.srt.layers.attention.linear.kernels import kda_triton

        if getattr(kda_triton, "chunk_kda", None) is orig:
            kda_triton.chunk_kda = chunk_kda_entry
    except ImportError:
        pass
    _patched = True
    return True
