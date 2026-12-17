"""Segment-parallel KDA chunk-state recurrence for long single-sequence prefill.

The FLA h kernel (chunk_gated_delta_rule_fwd_h) walks all NT chunks of a
sequence serially per (head, V-block): a 16K prefill is 32 CTAs stepping
through 256 dependent chunks.  The per-chunk update

    S <- S * diag(exp2(gk_last)) - bf16(S) w^T kg + bf16(u - w S^T)^T kg

is affine in S and every row of S evolves independently under the same
transition, so a segment's map S_end = S_start P + E is obtained by running the
same recurrence on the stacked rows [S; P] from S = 0, P = I with u_P = 0:

  pass 1  all segments in parallel: affine maps (E, P) per segment and head
  pass 2  short serial combine S_{j+1} = S_j P_j + E_j in fp32 (also the final
          state written back to the pool)
  pass 3  all segments in parallel: h / v_new recomputed from each segment's
          true start state with the stock per-chunk math.

Only the single-sequence extend without track snapshots takes this path; every
other call goes to the stock kernel.
"""

import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.op import exp2

SEG_T = int(os.environ.get("UTU_OPT_KDA_SCAN_SEG", "1024"))
MIN_T = int(os.environ.get("UTU_OPT_KDA_SCAN_MIN", "8192"))
BT = 64
# (BV, num_warps, num_stages) for the affine pass, the apply pass and the combine.
AFFINE_CFG = (64, 4, 2)
APPLY_CFG = (64, 4, 3)
COMBINE_CFG = (16, 8, 2)
COMBINE_PREC = "tf32x3"


@triton.jit(do_not_specialize=["T", "rank"])
def _seg_h_kernel(
    k,
    u,
    w,
    gk,
    h,
    v_new,
    seg_init,
    aff,
    T,
    SEG: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    AFFINE: tl.constexpr,
    aff_delta=None,
    rank=0,
    H_OWN: tl.constexpr = 0,
    NSEG: tl.constexpr = 0,
):
    """H_OWN > 0 (KDA CP): the affine map of (segment s, head i_h) is stored on the rank
    owning that head, at ``aff[(rank * NSEG + s) * H_OWN + i_h % H_OWN]`` plus the
    owner's element offset ``aff_delta[i_h // H_OWN]`` (symmetric memory)."""
    i_v, i_sh = tl.program_id(0), tl.program_id(1)
    i_s, i_h = i_sh // H, i_sh % H
    bos = i_s * SEG
    T_seg = tl.minimum(SEG, T - bos)
    NT = tl.cdiv(T_seg, BT)
    rows = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, 64)

    if AFFINE:
        b_h1 = tl.where((rows - V)[:, None] == o_k[None, :], 1.0, 0.0).to(tl.float32)
        b_h2 = tl.where((rows - V)[:, None] == (o_k + 64)[None, :], 1.0, 0.0).to(tl.float32)
    else:
        p0 = seg_init + ((i_s * H + i_h) * V * K).to(tl.int64) + rows[:, None] * K + o_k[None, :]
        b_h1 = tl.load(p0)
        b_h2 = tl.load(p0 + 64)

    stride_k = H * K
    stride_v = H * V
    k += ((bos * H + i_h) * K).to(tl.int64)
    w += ((bos * H + i_h) * K).to(tl.int64)
    gk += ((bos * H + i_h) * K).to(tl.int64)
    u += ((bos * H + i_h) * V).to(tl.int64)
    if not AFFINE:
        h += (((i_s * (SEG // BT)) * H + i_h) * V * K).to(tl.int64)
        v_new += ((bos * H + i_h) * V).to(tl.int64)

    for i_t in range(NT):
        if not AFFINE:
            p_h1 = tl.make_block_ptr(h + i_t * H * V * K, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
            tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
            p_h2 = tl.make_block_ptr(h + i_t * H * V * K, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0))
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w, (T_seg, K), (stride_k, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        p_w = tl.make_block_ptr(w, (T_seg, K), (stride_k, 1), (i_t * BT, 64), (BT, 64), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        # Rows past V (the P block) read u out of bounds, i.e. u_P = 0.
        p_u = tl.make_block_ptr(u, (T_seg, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_u, boundary_check=(0, 1)) - b_v

        if not AFFINE:
            p_vn = tl.make_block_ptr(v_new, (T_seg, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_vn, b_v.to(p_vn.dtype.element_ty), boundary_check=(0, 1))

        last_idx = tl.minimum((i_t + 1) * BT, T_seg) - 1
        b_g1 = tl.load(gk + last_idx * stride_k + o_k)
        b_g2 = tl.load(gk + last_idx * stride_k + 64 + o_k)
        b_h1 *= exp2(b_g1)[None, :]
        b_h2 *= exp2(b_g2)[None, :]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = tl.make_block_ptr(k, (K, T_seg), (1, stride_k), (0, i_t * BT), (64, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        p_k = tl.make_block_ptr(k, (K, T_seg), (1, stride_k), (64, i_t * BT), (64, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h2 += tl.trans(tl.dot(b_k, b_v))

    if AFFINE:
        if H_OWN > 0:
            d = tl.multiple_of(tl.load(aff_delta + i_h // H_OWN), 16)
            slot = (rank * NSEG + i_s) * H_OWN + i_h % H_OWN
            pa = aff + d + (slot * (V + K) * K).to(tl.int64) + rows[:, None] * K + o_k[None, :]
        else:
            pa = aff + ((i_s * H + i_h) * (V + K) * K).to(tl.int64) + rows[:, None] * K + o_k[None, :]
        tl.store(pa, b_h1)
        tl.store(pa + 64, b_h2)


@triton.jit
def _seg_combine_kernel(
    aff,
    seg_init,
    state,
    state_idx,
    stride_state,
    NSEG,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    PREC: tl.constexpr,
):
    # S is kept as two [BV, 64] column halves and P_j as four 64x64 tiles so
    # the fp32 operands stay in registers.
    i_v, i_h = tl.program_id(0), tl.program_id(1)
    rows = i_v * BV + tl.arange(0, BV)
    c = tl.arange(0, 64)
    idx = tl.load(state_idx).to(tl.int64)
    m = (rows[:, None] < V) & (idx >= 0)
    p_s = state + tl.maximum(idx, 0) * stride_state + i_h * V * K + rows[:, None] * K + c[None, :]
    s1 = tl.load(p_s, mask=m, other=0.0).to(tl.float32)
    s2 = tl.load(p_s + 64, mask=m, other=0.0).to(tl.float32)
    o_s = rows[:, None] * K + c[None, :]
    o_p = (V + c)[:, None] * K + c[None, :]
    for j in range(NSEG):
        base = (j * H + i_h).to(tl.int64)
        p_i = seg_init + base * V * K + o_s
        tl.store(p_i, s1)
        tl.store(p_i + 64, s2)
        pa = aff + base * (V + K) * K
        p11 = tl.load(pa + o_p)
        p12 = tl.load(pa + o_p + 64)
        p21 = tl.load(pa + o_p + 64 * K)
        p22 = tl.load(pa + o_p + 64 * K + 64)
        n1 = tl.load(pa + o_s) + tl.dot(s1, p11, input_precision=PREC) + tl.dot(s2, p21, input_precision=PREC)
        n2 = tl.load(pa + o_s + 64) + tl.dot(s1, p12, input_precision=PREC) + tl.dot(s2, p22, input_precision=PREC)
        s1 = n1
        s2 = n2
    tl.store(p_s, s1.to(state.dtype.element_ty), mask=m)
    tl.store(p_s + 64, s2.to(state.dtype.element_ty), mask=m)


def supported(k, w, u, g, gk, initial_state, initial_state_indices, save_new_value, cu_seqlens, use_exp2, inplace_update,
              track_state) -> bool:
    if g is not None or gk is None or not use_exp2 or not save_new_value or not inplace_update:
        return False
    if track_state is not None or initial_state is None or initial_state_indices is None:
        return False
    if cu_seqlens is None or cu_seqlens.shape[0] != 2 or k.shape[0] != 1:
        return False
    _, T, H, K = k.shape
    if K != 128 or u.shape[-1] != 128 or u.shape[-2] != H or T < MIN_T or T <= SEG_T:
        return False
    if not (k.is_contiguous() and w.is_contiguous() and u.is_contiguous() and gk.is_contiguous()):
        return False
    if initial_state.dtype != torch.float32 and initial_state.dtype != torch.bfloat16:
        return False
    return not torch.cuda.is_current_stream_capturing()


def seg_fwd_h(k, w, u, gk, initial_state, initial_state_indices):
    _, T, H, K = k.shape
    V = u.shape[-1]
    nseg = triton.cdiv(T, SEG_T)
    h = k.new_empty(1, triton.cdiv(T, BT), H, V, K)
    v_new = torch.empty_like(u)
    aff = torch.empty(nseg, H, V + K, K, device=k.device, dtype=torch.float32)
    seg_init = torch.empty(nseg, H, V, K, device=k.device, dtype=torch.float32)

    bv, nw, ns = AFFINE_CFG
    _seg_h_kernel[(triton.cdiv(V + K, bv), nseg * H)](
        k, u, w, gk, h, v_new, seg_init, aff, T,
        SEG=SEG_T, H=H, K=K, V=V, BT=BT, BV=bv, AFFINE=True, num_warps=nw, num_stages=ns,
    )
    bv, nw, ns = COMBINE_CFG
    _seg_combine_kernel[(triton.cdiv(V, bv), H)](
        aff, seg_init, initial_state, initial_state_indices, initial_state.stride(0), nseg,
        H=H, K=K, V=V, BV=bv, PREC=COMBINE_PREC, num_warps=nw, num_stages=ns,
    )
    bv, nw, ns = APPLY_CFG
    _seg_h_kernel[(triton.cdiv(V, bv), nseg * H)](
        k, u, w, gk, h, v_new, seg_init, aff, T,
        SEG=SEG_T, H=H, K=K, V=V, BT=BT, BV=bv, AFFINE=False, num_warps=nw, num_stages=ns,
    )
    return h, v_new


_patched = False


def patch() -> bool:
    """Route chunk_kda's state recurrence through the segment scan when eligible."""
    global _patched
    if _patched:
        return True
    from sglang.kernels.ops.attention.fla import kda as kda_mod

    orig = kda_mod.chunk_gated_delta_rule_fwd_h

    def fwd_h(k, w, u, g=None, gk=None, initial_state=None, initial_state_indices=None, save_new_value=True,
              cu_seqlens=None, chunk_indices=None, use_exp2=False, inplace_update=True, track_state=None,
              track_chunk_idx=None):
        if supported(k, w, u, g, gk, initial_state, initial_state_indices, save_new_value, cu_seqlens, use_exp2,
                     inplace_update, track_state):
            return seg_fwd_h(k, w, u, gk, initial_state, initial_state_indices)
        return orig(k=k, w=w, u=u, g=g, gk=gk, initial_state=initial_state,
                    initial_state_indices=initial_state_indices, save_new_value=save_new_value,
                    cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, use_exp2=use_exp2,
                    inplace_update=inplace_update, track_state=track_state, track_chunk_idx=track_chunk_idx)

    fwd_h.__wrapped_reference__ = orig
    kda_mod.chunk_gated_delta_rule_fwd_h = fwd_h
    _patched = True
    return True
