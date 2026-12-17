"""Split-V KDA decode step (drop-in for SGLang's ``kda_fused_decode``).

SGLang's fused kernel runs one CTA per (token, head): at H=4 local heads that
is 4 CTAs streaming a 64 KB fp32 recurrent state each.  The delta-rule update
is independent per value row, so here every head is split over ``NUM_SPLITS``
CTAs of ``128 / NUM_SPLITS`` value rows.  Each CTA recomputes the (cheap)
per-head q/k conv + L2 norm and decay.  The gated output RMSNorm needs all 128
value rows: CTAs write raw rows to a scratch buffer and the last CTA of each
head (atomic ticket) normalizes them, in a fixed order.  The same CTA writes
the q/k conv-state shift, after every CTA of the head has read the old state.

The recurrent / conv state, slot index and static weights do not depend on
the producer kernel, so under PDL they are loaded before griddepcontrol.wait.
Math mirrors the CUDA kernel (``__expf``-style sigmoid / SiLU / softplus,
same accumulation order in the conv).
"""

import torch
import triton
import triton.language as tl

from .utu_opt import PDL

DK = 128
DV = 128
NUM_SPLITS = 8
MAX_ROWS = 64


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _kda_decode_kernel(
    x_ptr,
    a_ptr,
    b_ptr,
    cs_ptr,
    wq_ptr,
    wk_ptr,
    wv_ptr,
    bias_ptr,
    alog_ptr,
    dt_ptr,
    og_ptr,
    ow_ptr,
    state_ptr,
    idx_ptr,
    out_ptr,
    scratch_ptr,
    counter_ptr,
    stride_x,
    stride_a,
    stride_b,
    stride_cs_slot,
    stride_cs_w,
    stride_og,
    stride_state,
    scale,
    eps,
    lower_bound,
    H: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    USE_LB: tl.constexpr,
    PDL: tl.constexpr = False,
):
    h = tl.program_id(0)
    sp = tl.program_id(1)
    n = tl.program_id(2)
    seg = H * 128
    k = tl.arange(0, 128)
    vl = sp * BLOCK_V + tl.arange(0, BLOCK_V)
    hk = h * 128 + k
    hv = h * 128 + vl

    slot = tl.load(idx_ptr + n).to(tl.int64)
    valid = slot >= 0
    slot_c = tl.maximum(slot, 0)
    # Producer-independent: state, conv history and static weights.
    s_rows = state_ptr + slot_c * stride_state + (h * 128 + vl[:, None]) * 128 + k[None, :]
    S = tl.load(s_rows, mask=valid, other=0.0)
    cs = cs_ptr + slot_c * stride_cs_slot
    cq0 = tl.load(cs + hk).to(tl.float32)
    cq1 = tl.load(cs + stride_cs_w + hk).to(tl.float32)
    cq2 = tl.load(cs + 2 * stride_cs_w + hk).to(tl.float32)
    ck0 = tl.load(cs + seg + hk).to(tl.float32)
    ck1 = tl.load(cs + stride_cs_w + seg + hk).to(tl.float32)
    ck2 = tl.load(cs + 2 * stride_cs_w + seg + hk).to(tl.float32)
    cv0 = tl.load(cs + 2 * seg + hv)
    cv1 = tl.load(cs + stride_cs_w + 2 * seg + hv)
    cv2 = tl.load(cs + 2 * stride_cs_w + 2 * seg + hv)
    q_acc = tl.load(bias_ptr + hk)
    k_acc = tl.load(bias_ptr + seg + hk)
    v_acc = tl.load(bias_ptr + 2 * seg + hv)
    q_acc += cq0 * tl.load(wq_ptr + hk)
    q_acc += cq1 * tl.load(wq_ptr + seg + hk)
    q_acc += cq2 * tl.load(wq_ptr + 2 * seg + hk)
    k_acc += ck0 * tl.load(wk_ptr + hk)
    k_acc += ck1 * tl.load(wk_ptr + seg + hk)
    k_acc += ck2 * tl.load(wk_ptr + 2 * seg + hk)
    v_acc += cv0.to(tl.float32) * tl.load(wv_ptr + hv)
    v_acc += cv1.to(tl.float32) * tl.load(wv_ptr + seg + hv)
    v_acc += cv2.to(tl.float32) * tl.load(wv_ptr + 2 * seg + hv)
    wq3 = tl.load(wq_ptr + 3 * seg + hk)
    wk3 = tl.load(wk_ptr + 3 * seg + hk)
    wv3 = tl.load(wv_ptr + 3 * seg + hv)
    exp_a = tl.exp(tl.load(alog_ptr + h))
    dt = tl.load(dt_ptr + hk)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    if not valid:
        if sp == 0:
            tl.store(out_ptr + n * seg + h * 128 + k, tl.zeros([128], dtype=out_ptr.dtype.element_ty))
        return

    xrow = x_ptr + n * stride_x
    xq = tl.load(xrow + hk)
    xk = tl.load(xrow + seg + hk)
    xv = tl.load(xrow + 2 * seg + hv)
    q_acc += xq.to(tl.float32) * wq3
    k_acc += xk.to(tl.float32) * wk3
    v_acc += xv.to(tl.float32) * wv3
    q = q_acc * _sigmoid(q_acc)
    kk = k_acc * _sigmoid(k_acc)
    v = v_acc * _sigmoid(v_acc)
    q = q * (tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6) * scale)
    kk = kk * tl.rsqrt(tl.sum(kk * kk, 0) + 1.0e-6)
    g_raw = tl.load(a_ptr + n * stride_a + hk).to(tl.float32) + dt
    if USE_LB:
        decay = tl.exp(lower_bound * _sigmoid(exp_a * g_raw))
    else:
        sp_g = tl.where(g_raw > 20.0, g_raw, tl.extra.cuda.libdevice.log1p(tl.exp(g_raw)))
        decay = tl.exp(-exp_a * sp_g)
    beta = _sigmoid(tl.load(b_ptr + n * stride_b + h).to(tl.float32))

    hS = S * decay[None, :]
    dot_hk = tl.sum(hS * kk[None, :], 1)
    v_new = (v - dot_hk) * beta
    hS = hS + kk[None, :] * v_new[:, None]
    tl.store(s_rows, hS)
    o = tl.sum(hS * q[None, :], 1)

    tl.store(cs + hv + 2 * seg, cv1)
    tl.store(cs + stride_cs_w + 2 * seg + hv, cv2)
    tl.store(cs + 2 * stride_cs_w + 2 * seg + hv, xv)

    row = n * H + h
    tl.store(scratch_ptr + row * 128 + vl, o)
    # The ticket is a single-thread atomic: order every thread's scratch store
    # before its release, and the last CTA's loads after its acquire.
    tl.debug_barrier()
    ticket = tl.atomic_add(counter_ptr + row, 1, sem="acq_rel", scope="gpu")
    tl.debug_barrier()
    if ticket == NUM_SPLITS - 1:
        # Every CTA of this head has read the old q/k conv history by now.
        tl.store(cs + hk, cq1.to(xq.dtype))
        tl.store(cs + stride_cs_w + hk, cq2.to(xq.dtype))
        tl.store(cs + 2 * stride_cs_w + hk, xq)
        tl.store(cs + seg + hk, ck1.to(xk.dtype))
        tl.store(cs + stride_cs_w + seg + hk, ck2.to(xk.dtype))
        tl.store(cs + 2 * stride_cs_w + seg + hk, xk)
        raw = tl.load(scratch_ptr + row * 128 + k)
        rstd = tl.rsqrt(tl.sum(raw * raw, 0) / 128.0 + eps)
        gate = _sigmoid(tl.load(og_ptr + n * stride_og + hk).to(tl.float32))
        y = raw * rstd * tl.load(ow_ptr + k) * gate
        tl.store(out_ptr + n * seg + hk, y.to(out_ptr.dtype.element_ty))
        tl.store(counter_ptr + row, 0)


_buffers = {}


def _scratch(device, rows):
    buf = _buffers.get(device)
    if buf is None or buf[0].shape[0] < rows:
        cap = max(rows, MAX_ROWS)
        buf = (
            torch.empty((cap, 128), dtype=torch.float32, device=device),
            torch.zeros(cap, dtype=torch.int32, device=device),
        )
        _buffers[device] = buf
    return buf


def kda_fused_decode(
    mixed_qkv,
    a,
    b,
    conv_states,
    w_q_t,
    w_k_t,
    w_v_t,
    conv_bias,
    A_log,
    dt_bias,
    onorm_g,
    onorm_weight,
    ssm_states,
    cache_indices,
    scale,
    onorm_eps,
    lower_bound=None,
):
    """Same contract as ``sglang...kda_fused_decode.kda_fused_decode``."""
    B = mixed_qkv.shape[0]
    H = ssm_states.shape[-3]
    seg = H * 128
    out = torch.empty((B, seg), dtype=torch.bfloat16, device=mixed_qkv.device)
    if B == 0:
        return out.view(1, B, H, 128)
    scratch, counters = _scratch(mixed_qkv.device, B * H)
    _kda_decode_kernel[(H, NUM_SPLITS, B)](
        mixed_qkv,
        a,
        b,
        conv_states,
        w_q_t,
        w_k_t,
        w_v_t,
        conv_bias,
        A_log,
        dt_bias,
        onorm_g,
        onorm_weight,
        ssm_states,
        cache_indices,
        out,
        scratch,
        counters,
        mixed_qkv.stride(0),
        a.stride(0),
        b.stride(0),
        conv_states.stride(0),
        conv_states.stride(1),
        onorm_g.stride(0),
        ssm_states.stride(0),
        float(scale),
        float(onorm_eps),
        float(lower_bound) if lower_bound is not None else 0.0,
        H=H,
        BLOCK_V=128 // NUM_SPLITS,
        NUM_SPLITS=NUM_SPLITS,
        USE_LB=lower_bound is not None,
        PDL=PDL,
        num_warps=4,
        launch_pdl=PDL,
    )
    return out.view(1, B, H, 128)


def install() -> None:
    """Route SGLang's KDA backend (module-attribute call) to this kernel."""
    import sglang.kernels.ops.attention.kda_fused_decode as kda

    kda.kda_fused_decode = kda_fused_decode
