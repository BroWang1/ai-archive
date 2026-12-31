"""Fused causal BiKDA scan with a clean prefix and selectable output states."""

import torch
import triton
import triton.language as tl

FAST_VERIFY_WIDTHS = (1, 8, 12, 16, 32)


@triton.jit(do_not_specialize=["T"])
def _bikda_causal_scan(
    x,  # [seq_len, dim] packed qkv, pre-conv
    w,  # [dim, W] conv weights
    conv_bias,  # [dim] or dummy
    conv_state,  # [lines, dim, state_len], dim contiguous
    conv_state_indices,  # [B]
    inter_conv_window,  # [lines, steps, dim, W-1] (as strides)
    inter_state_indices,  # [B]
    a,  # [seq_len, HV*K] gate input
    b_gate,  # [seq_len, HV] beta input
    A_log,  # [HV]
    dt_bias,  # [HV*K]
    lower_bound,
    softplus_beta,
    softplus_threshold,
    h0_source,  # [slots, HV, V, K] fp32 ssm states
    h0_indices,  # [B]
    inter_states,  # [lines, cache_steps, HV, V, K] fp32
    o,  # [seq_len, HV, V]
    scale,
    cache_steps,  # allocated step-dim of inter_states
    stride_x_tok,
    stride_w_dim,
    stride_cs_line,
    stride_cs_tok,
    stride_iw_line,
    stride_iw_step,
    stride_iw_dim,
    stride_iw_win,
    stride_a_tok,
    stride_b_tok,
    T,
    W: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    SAVE_INTERMEDIATE_WINDOW: tl.constexpr,
    CACHE_INTERMEDIATE_STATES: tl.constexpr,
    SAVE_ALL: tl.constexpr,
    COMMIT_FINAL_STATE: tl.constexpr,
    TIME_UNROLL: tl.constexpr = None,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = i_n * T
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # Packed channel offsets inside x / conv_state / weights.
    q_ch = i_h * K + o_k
    k_ch = H * K + i_h * K + o_k
    v_ch = 2 * H * K + i_hv * V + o_v

    # The q/k channels of head i_h are shared by every (v-tile, hv) program
    # mapping to it; exactly one of them owns the state/window writes so the
    # shared channels are written once (values are identical either way).
    is_qk_owner = (i_v == 0) & (i_hv % (HV // H) == 0)

    cs_idx = tl.load(conv_state_indices + i_n).to(tl.int64)
    # Padded rows carry -1 slots; the reference conv kernel early-returns on
    # them (their outputs are never consumed), so skip the whole program.
    if cs_idx < 0:
        for t in range(T):
            tl.store(o + ((bos + t) * HV + i_hv) * V + o_v, 0.0, mask=mask_v)
        return
    cs_base = conv_state + cs_idx * stride_cs_line

    # Conv history (state_len = W-1 columns, oldest -> newest). Matches the
    # reference kernel's col0..col2 preload (KERNEL_WIDTH == 4).
    tl.static_assert(W == 4, "fused KDA verify kernel supports kernel width 4")
    q_c0 = tl.load(cs_base + q_ch + 0 * stride_cs_tok, mask=mask_k, other=0.0)
    q_c1 = tl.load(cs_base + q_ch + 1 * stride_cs_tok, mask=mask_k, other=0.0)
    q_c2 = tl.load(cs_base + q_ch + 2 * stride_cs_tok, mask=mask_k, other=0.0)
    k_c0 = tl.load(cs_base + k_ch + 0 * stride_cs_tok, mask=mask_k, other=0.0)
    k_c1 = tl.load(cs_base + k_ch + 1 * stride_cs_tok, mask=mask_k, other=0.0)
    k_c2 = tl.load(cs_base + k_ch + 2 * stride_cs_tok, mask=mask_k, other=0.0)
    v_c0 = tl.load(cs_base + v_ch + 0 * stride_cs_tok, mask=mask_v, other=0.0)
    v_c1 = tl.load(cs_base + v_ch + 1 * stride_cs_tok, mask=mask_v, other=0.0)
    v_c2 = tl.load(cs_base + v_ch + 2 * stride_cs_tok, mask=mask_v, other=0.0)

    # Conv weights per channel group (column-major over width).
    wq0 = tl.load(w + q_ch * stride_w_dim + 0, mask=mask_k, other=0.0)
    wq1 = tl.load(w + q_ch * stride_w_dim + 1, mask=mask_k, other=0.0)
    wq2 = tl.load(w + q_ch * stride_w_dim + 2, mask=mask_k, other=0.0)
    wq3 = tl.load(w + q_ch * stride_w_dim + 3, mask=mask_k, other=0.0)
    wk0 = tl.load(w + k_ch * stride_w_dim + 0, mask=mask_k, other=0.0)
    wk1 = tl.load(w + k_ch * stride_w_dim + 1, mask=mask_k, other=0.0)
    wk2 = tl.load(w + k_ch * stride_w_dim + 2, mask=mask_k, other=0.0)
    wk3 = tl.load(w + k_ch * stride_w_dim + 3, mask=mask_k, other=0.0)
    wv0 = tl.load(w + v_ch * stride_w_dim + 0, mask=mask_v, other=0.0)
    wv1 = tl.load(w + v_ch * stride_w_dim + 1, mask=mask_v, other=0.0)
    wv2 = tl.load(w + v_ch * stride_w_dim + 2, mask=mask_v, other=0.0)
    wv3 = tl.load(w + v_ch * stride_w_dim + 3, mask=mask_v, other=0.0)

    if HAS_BIAS:
        bias_q = tl.load(conv_bias + q_ch, mask=mask_k, other=0.0).to(tl.float32)
        bias_k = tl.load(conv_bias + k_ch, mask=mask_k, other=0.0).to(tl.float32)
        bias_v = tl.load(conv_bias + v_ch, mask=mask_v, other=0.0).to(tl.float32)

    # Recurrent state tile [BK, BV] over the [V, K]-major state layout.
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    h0_idx = tl.load(h0_indices + i_n)
    if h0_idx >= 0:
        p_h0 = (
            h0_source
            + h0_idx.to(tl.int64) * HV * K * V
            + i_hv * K * V
            + o_v[None, :] * K
            + o_k[:, None]
        )
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    cache_idx = -1
    if CACHE_INTERMEDIATE_STATES:
        cache_idx = h0_idx if COMMIT_FINAL_STATE else tl.load(inter_state_indices + i_n)
    iw_idx = tl.zeros([], dtype=tl.int64)
    if SAVE_INTERMEDIATE_WINDOW:
        iw_idx = tl.load(inter_state_indices + i_n).to(tl.int64)

    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv * K + o_k, mask=mask_k, other=0.0).to(tl.float32)

    for t in tl.range(T, loop_unroll_factor=TIME_UNROLL):
        # ---- inline causal conv (reference: bias + c0*w0 + c1*w1 + c2*w2 + x*w3,
        # then silu; accumulation order and dtypes mirror the unfused kernel) ----
        x_q = tl.load(x + (bos + t) * stride_x_tok + q_ch, mask=mask_k, other=0.0)
        x_k = tl.load(x + (bos + t) * stride_x_tok + k_ch, mask=mask_k, other=0.0)
        x_v = tl.load(x + (bos + t) * stride_x_tok + v_ch, mask=mask_v, other=0.0)

        if HAS_BIAS:
            acc_q = bias_q
            acc_k = bias_k
            acc_v = bias_v
        else:
            acc_q = tl.zeros([BK], dtype=tl.float32)
            acc_k = tl.zeros([BK], dtype=tl.float32)
            acc_v = tl.zeros([BV], dtype=tl.float32)
        acc_q += q_c0 * wq0
        acc_q += q_c1 * wq1
        acc_q += q_c2 * wq2
        acc_q += x_q * wq3
        acc_k += k_c0 * wk0
        acc_k += k_c1 * wk1
        acc_k += k_c2 * wk2
        acc_k += x_k * wk3
        acc_v += v_c0 * wv0
        acc_v += v_c1 * wv1
        acc_v += v_c2 * wv2
        acc_v += x_v * wv3

        # Slide the window (reference: col0=col1; col1=col2; col2=x).
        q_c0 = q_c1
        q_c1 = q_c2
        q_c2 = x_q
        k_c0 = k_c1
        k_c1 = k_c2
        k_c2 = x_k
        v_c0 = v_c1
        v_c1 = v_c2
        v_c2 = x_v

        step = t if SAVE_ALL else 0
        if SAVE_INTERMEDIATE_WINDOW and (SAVE_ALL or t == T - 1):
            iw_base = (
                inter_conv_window + iw_idx * stride_iw_line + step * stride_iw_step
            )
            if is_qk_owner:
                tl.store(
                    iw_base + q_ch * stride_iw_dim + 0 * stride_iw_win,
                    q_c0,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + q_ch * stride_iw_dim + 1 * stride_iw_win,
                    q_c1,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + q_ch * stride_iw_dim + 2 * stride_iw_win,
                    q_c2,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + k_ch * stride_iw_dim + 0 * stride_iw_win,
                    k_c0,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + k_ch * stride_iw_dim + 1 * stride_iw_win,
                    k_c1,
                    mask=mask_k,
                )
                tl.store(
                    iw_base + k_ch * stride_iw_dim + 2 * stride_iw_win,
                    k_c2,
                    mask=mask_k,
                )
            tl.store(
                iw_base + v_ch * stride_iw_dim + 0 * stride_iw_win, v_c0, mask=mask_v
            )
            tl.store(
                iw_base + v_ch * stride_iw_dim + 1 * stride_iw_win, v_c1, mask=mask_v
            )
            tl.store(
                iw_base + v_ch * stride_iw_dim + 2 * stride_iw_win, v_c2, mask=mask_v
            )

        # SiLU, then round to the activation dtype: the unfused path stores the
        # conv output to a bf16 tensor and reloads it for the recurrence; the
        # explicit round-trip keeps the fused kernel bit-identical.
        acc_q = acc_q / (1 + tl.exp(-acc_q))
        acc_k = acc_k / (1 + tl.exp(-acc_k))
        acc_v = acc_v / (1 + tl.exp(-acc_v))
        b_q = acc_q.to(o.dtype.element_ty).to(tl.float32)
        b_k = acc_k.to(o.dtype.element_ty).to(tl.float32)
        b_v = acc_v.to(o.dtype.element_ty).to(tl.float32)

        # ---- sigmoid-gating delta rule step (mirrors the reference kernel) ----
        b_b = tl.load(b_gate + (bos + t) * stride_b_tok + i_hv).to(tl.float32)
        b_a = tl.load(
            a + (bos + t) * stride_a_tok + i_hv * K + o_k, mask=mask_k, other=0.0
        ).to(tl.float32)

        gx = b_a + b_dt_bias
        if USE_LOWER_BOUND:
            b_g = lower_bound * tl.sigmoid(tl.exp(b_A_log) * gx)
        else:
            beta_x = softplus_beta * gx
            softplus_x = tl.where(
                beta_x <= softplus_threshold,
                (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
                gx,
            )
            b_g = -tl.exp(b_A_log) * softplus_x

        b_beta = 1.0 / (1.0 + tl.exp(-b_b))

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / (tl.sqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))

        b_q = b_q * scale

        b_h *= tl.exp(b_g[:, None])
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(
            o + ((bos + t) * HV + i_hv) * V + o_v,
            b_o.to(o.dtype.element_ty),
            mask=mask_v,
        )

        if CACHE_INTERMEDIATE_STATES and (SAVE_ALL or t == T - 1):
            if cache_idx >= 0:
                cache_ptr = (
                    inter_states
                    + cache_idx.to(tl.int64) * cache_steps * HV * K * V
                    + step * HV * K * V
                    + i_hv * K * V
                    + o_v[None, :] * K
                    + o_k[:, None]
                )
                tl.store(cache_ptr, b_h.to(cache_ptr.dtype.element_ty), mask=mask_h)


@triton.jit
def _publish_window(
    windows, history, slots, row_size: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    if slot >= 0:
        col = tl.program_id(1) * TILE + tl.arange(0, TILE)
        value = tl.load(windows + row * row_size + col, mask=col < row_size, other=0)
        tl.store(history + slot * row_size + col, value, mask=col < row_size)


def causal_block(
    mixed,
    forget,
    beta,
    weight,
    history,
    state,
    slots,
    A_log,
    dt_bias,
    lower_bound,
    save_all,
    *,
    commit=False,
    compact=False,
):
    if commit and save_all:
        raise ValueError("A speculative block must preserve the committed state")
    batch = slots.numel()
    width = mixed.size(0) // batch
    _, heads, value_dim, dim = state.shape
    channels = heads * dim
    # For full prefill tiles compute the convolution, decays and normalization
    # once per token/head in parallel. Commit only the last state and window.
    prefill = commit and batch == 1 and width in (128, 256) and state.shape[0] == 1
    if (
        ((compact and save_all and width in FAST_VERIFY_WIDTHS) or prefill)
        and dim == value_dim == 128
        and heads in (2, 4, 8, 16, 32)
        and 1 <= batch <= 8
        and mixed.shape == (batch * width, 3 * channels)
        and forget.shape == (batch * width, channels)
        and beta.shape == (batch * width, heads)
        and history.shape[1:] == (3, 3 * channels)
        and history.is_contiguous()
        and weight.shape == (3 * channels, 4)
        and weight.dtype == torch.float32
        and forget.dtype == beta.dtype == torch.bfloat16
        and A_log.dtype == dt_bias.dtype == torch.float32
        and A_log.numel() == heads
        and dt_bias.numel() == channels
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and slots.is_contiguous()
        and mixed.is_cuda
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(mixed.device) == (9, 0)
        and state.dtype == torch.float32
        and lower_bound is not None
        and mixed.dtype == history.dtype == torch.bfloat16
        and history.stride(1) == 3 * channels
        and history.stride(2) == 1
        and state.is_contiguous()
        and weight.stride(1) == 1
        and mixed.stride(1) == forget.stride(1) == beta.stride(1) == 1
    ):
        return _verify_compact(
            mixed,
            forget,
            beta,
            weight,
            history,
            state,
            slots,
            A_log,
            dt_bias,
            lower_bound,
            prefill=prefill,
        )
    steps = width if save_all else 1
    rows = torch.arange(batch, device=slots.device, dtype=slots.dtype)
    windows = history.new_empty((batch, steps, *history.shape[1:]))
    # A [head, V-tile] program owns its recurrent slice. Convolution history
    # is read by multiple programs, so publish its window after the scan.
    states = state if commit else state.new_empty((batch, steps, heads, value_dim, dim))
    output = mixed.new_empty((mixed.size(0), heads, value_dim))
    # The same key-axis reduction must be used for a committed AR token
    # and every intermediate state offered for acceptance by the verifier.
    tile = min(triton.next_power_of_2(value_dim), 32)
    time_unroll = None
    if (
        ((save_all and width == 32) or (commit and width >= 8))
        and dim == value_dim == 128
        and batch * heads <= 64
        and mixed.dtype == torch.bfloat16
        and state.dtype == torch.float32
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(mixed.device) == (9, 0)
    ):
        # Split independent value columns among more programs at low occupancy.
        # Keep one warp and the same full-key reduction in each program.
        if batch * heads <= 32:
            tile, time_unroll = 4, 2
        else:
            tile = 8
    _bikda_causal_scan[(triton.cdiv(value_dim, tile), batch * heads)](
        mixed,
        weight,
        weight,
        history,
        slots,
        windows,
        rows,
        forget,
        beta,
        A_log,
        dt_bias,
        lower_bound or 0.0,
        1.0,
        20.0,
        state,
        slots,
        states,
        output,
        dim**-0.5,
        steps,
        mixed.stride(0),
        weight.stride(0),
        history.stride(0),
        history.stride(1),
        windows.stride(0),
        windows.stride(1),
        windows.stride(3),
        windows.stride(2),
        forget.stride(0),
        beta.stride(0),
        T=width,
        W=4,
        H=heads,
        HV=heads,
        K=dim,
        V=value_dim,
        BK=triton.next_power_of_2(dim),
        BV=tile,
        HAS_BIAS=False,
        USE_QK_L2NORM_IN_KERNEL=True,
        USE_LOWER_BOUND=lower_bound is not None,
        SAVE_INTERMEDIATE_WINDOW=True,
        CACHE_INTERMEDIATE_STATES=True,
        SAVE_ALL=save_all,
        COMMIT_FINAL_STATE=commit,
        TIME_UNROLL=time_unroll,
        num_warps=1,
    )
    if commit:
        row_size = history.shape[1] * history.shape[2]
        _publish_window[(batch, triton.cdiv(row_size, 256))](
            windows, history, slots, row_size, TILE=256
        )
    return output, windows, None if commit else states


@triton.jit
def _publish_verified(
    hist,
    windows,
    state,
    states,
    slots,
    steps,
    HIST: tl.constexpr,
    STATE: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    step = tl.load(steps + row)
    if step >= 0 and slot >= 0:
        idx = tl.program_id(1) * TILE + tl.arange(0, TILE)
        from_row = row.to(tl.int64) * WIDTH + step
        # State and history have different dtypes and layout sizes. No scratch
        # gather is required to publish the selected position of either tensor.
        h = tl.load(windows + from_row * HIST + idx, idx < HIST, other=0)
        tl.store(hist + slot * HIST + idx, h, idx < HIST)
        v = tl.load(states + from_row * STATE + idx, idx < STATE, other=0)
        tl.store(state + slot * STATE + idx, v, idx < STATE)


def publish_verified(history, windows, state, states, slots, steps):
    """Commit each verified row at the selected position, leaving invalid rows untouched."""
    hist, size = history.stride(0), state.stride(0)
    if states.ndim == 4:
        # Compact verifier records contain decay, key, residual, query and beta.
        # Rebuild only the accepted prefix, leaving the persistent state untouched
        # until the exact greedy match lengths have been computed.
        _apply_updates[(slots.numel() * states.shape[2], 16)](
            history,
            windows,
            state,
            states,
            slots,
            steps,
            hist,
            size,
            states.shape[1],
            states.shape[2],
            8,
            num_warps=2,
            num_stages=2,
        )
        return
    _publish_verified[(slots.numel(), triton.cdiv(max(hist, size), 256))](
        history,
        windows,
        state,
        states,
        slots,
        steps,
        HIST=hist,
        STATE=size,
        WIDTH=states.shape[1],
        TILE=256,
    )


@triton.jit
def _prefetch_conv(
    inp,
    wt,
    history,
    win,
    seq,
    t,
    slot,
    c,
    XS: tl.constexpr,
    HS: tl.constexpr,
    WS: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
):
    acc = tl.full((128,), 0.0, tl.float32)
    for j in tl.static_range(4):
        p = t + j - 3
        if p < 0:
            val = tl.load(history + slot * HS + (p + 3) * (3 * H * 128) + c)
            if (t == 0) & (p >= -2):
                tl.store(win + (seq * (T + 2) + p + 2) * (3 * H * 128) + c, val)
        else:
            val = tl.load(inp + (seq * T + p) * XS + c)
            if j == 3:
                tl.store(win + (seq * (T + 2) + t + 2) * (3 * H * 128) + c, val)
        w = tl.load(wt + c * WS + j).to(tl.float32)
        acc = tl.fma(val.to(tl.float32), w, acc)
    return (acc / (1 + tl.exp(-acc))).to(inp.dtype.element_ty).to(tl.float32)


@triton.jit
def _verify_inputs(
    inp,
    wt,
    hist,
    forget,
    beta,
    alog,
    dt,
    slots,
    win,
    packed,
    XS: tl.constexpr,
    HS: tl.constexpr,
    WS: tl.constexpr,
    FS: tl.constexpr,
    BS: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    lower,
):
    gid = tl.program_id(0)
    h, row = gid % H, gid // H
    seq, t = row // T, row % T
    slot = tl.load(slots + seq).to(tl.int64)
    if slot < 0:
        return
    ix = tl.arange(0, 128)
    c = h * 128 + ix
    q = _prefetch_conv(inp, wt, hist, win, seq, t, slot, c, XS, HS, WS, T, H)
    k = _prefetch_conv(inp, wt, hist, win, seq, t, slot, c + H * 128, XS, HS, WS, T, H)
    v = _prefetch_conv(
        inp, wt, hist, win, seq, t, slot, c + 2 * H * 128, XS, HS, WS, T, H
    )
    a = tl.load(forget + row * FS + c).to(tl.float32)
    d = tl.load(dt + c).to(tl.float32)
    decay = tl.exp(
        lower * tl.sigmoid(tl.exp(tl.load(alog + h).to(tl.float32)) * (a + d))
    )
    b = 1.0 / (1.0 + tl.exp(-tl.load(beta + row * BS + h).to(tl.float32)))
    q = (q / tl.sqrt(tl.sum(q * q) + 1e-6)) * 0.08838834764831845
    k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
    # Five 128-wide rows store decay, key, value, scaled query, then scalar beta.
    o = packed + gid * 640
    tl.store(o + ix, decay)
    tl.store(o + 128 + ix, k)
    tl.store(o + 256 + ix, v)
    tl.store(o + 384 + ix, q)
    tl.store(o + 512, b)


@triton.jit
def _materialize_lane(x):
    return tl.inline_asm_elementwise(
        "mov.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _verify_steps(
    packed,
    state,
    slots,
    out,
    T: tl.constexpr,
    H: tl.constexpr,
    BV: tl.constexpr,
    U: tl.constexpr,
    COMMIT: tl.constexpr,
):
    bh = tl.program_id(1)
    seq, head = bh // H, bh % H
    slot = tl.load(slots + seq).to(tl.int64)
    k = tl.arange(0, 128)
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    if slot < 0:
        for t in range(T):
            tl.store(out + ((seq * T + t) * H + head) * 128 + v, 0.0)
        return
    st = tl.load(
        state
        + slot * (H * 128 * 128)
        + head * 128 * 128
        + k[:, None]
        + v[None, :] * 128
    )
    for t in tl.range(T, loop_unroll_factor=U):
        row = (seq * T + t) * H + head
        p = packed + row * 640
        d = tl.load(p + k)
        # Keep all four FP32 lanes separate so LLVM contracts the same terms
        # as the reference convolution kernel during the key-axis reduction.
        key = _materialize_lane(tl.load(p + 128 + k))
        val = tl.load(p + 256 + v)
        query = _materialize_lane(tl.load(p + 384 + k))
        beta = tl.load(p + 512)
        st = st * d[:, None]
        resid = (val - tl.sum(st * key[:, None], 0)) * beta
        st = tl.fma(key[:, None], resid[None, :], st)
        result = tl.sum(st * query[:, None], 0)
        tl.store(out + row * 128 + v, result)
        if not COMMIT:
            tl.store(p + 256 + v, resid)
    if COMMIT:
        # Each program owns a disjoint [value, key] tile of the live state.
        tl.store(
            state + (slot * H + head) * 128 * 128 + k[:, None] + v[None, :] * 128, st
        )


def _verify_compact(
    mixed,
    forget,
    beta,
    weight,
    history,
    state,
    slots,
    A_log,
    dt_bias,
    lower_bound,
    *,
    prefill=False,
):
    batch = slots.numel()
    width = mixed.shape[0] // batch
    heads = state.shape[1]
    # Columns [t:t+3] are the complete convolution history after step t.
    # The scan replaces the value field with the post-gate residual in place.
    win = history.new_empty((batch, width + 2, 3 * heads * 128))
    packed = state.new_empty((batch, width, heads, 640))
    output = mixed.new_empty((mixed.shape[0], heads, 128))
    _verify_inputs[(batch * width * heads,)](
        mixed,
        weight,
        history,
        forget,
        beta,
        A_log,
        dt_bias,
        slots,
        win,
        packed,
        mixed.stride(0),
        history.stride(0),
        weight.stride(0),
        forget.stride(0),
        beta.stride(0),
        width,
        heads,
        lower_bound,
        num_warps=1,
    )
    # One warp owns four value columns. This exposes more independent
    # programs while leaving each 128-key FP32 reduction in a single warp.
    bv = 4
    _verify_steps[(128 // bv, batch * heads)](
        packed, state, slots, output, width, heads, bv, 4, prefill, num_warps=1
    )
    if prefill:
        _publish_window[(1, triton.cdiv(history.stride(0), 256))](
            win[:, -3:], history, slots, history.stride(0), TILE=256
        )
        return output, None, None
    return output, win, packed


@triton.jit
def _apply_updates(
    hist,
    windows,
    state,
    deltas,
    slots,
    steps,
    HIST: tl.constexpr,
    STATE: tl.constexpr,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    BV: tl.constexpr,
    layer_ptrs=None,
):
    # BS1 maps the extra grid dimension to independent KDA layers. Keep
    # the recurrence and the selected convolution window identical.
    if layer_ptrs is not None:
        pt = layer_ptrs + tl.program_id(2) * 4
        hist = tl.multiple_of(tl.load(pt).to(hist.dtype), 8)
        windows = tl.multiple_of(tl.load(pt + 1).to(hist.dtype), 8)
        state = tl.multiple_of(tl.load(pt + 2).to(tl.pointer_type(tl.float32)), 4)
        deltas = tl.multiple_of(tl.load(pt + 3).to(tl.pointer_type(tl.float32)), 4)
        rowhead = tl.program_id(1)
        tile = tl.program_id(0)
    else:
        rowhead = tl.program_id(0)
        tile = tl.program_id(1)
    row, head = rowhead // H, rowhead % H
    slot = tl.load(slots + row).to(tl.int64)
    step = tl.load(steps + row)
    if (slot < 0) | (step < 0) | (step >= WIDTH):
        return
    k = tl.arange(0, 128)
    v = tile * BV + tl.arange(0, BV)
    base = state + slot * STATE + head * 128 * 128 + v[:, None] * 128 + k[None, :]
    h = tl.load(base)
    delta = deltas + (row * WIDTH * H + head) * 640
    for t in range(step + 1):
        a = tl.load(delta + t * H * 640 + k)
        b = tl.load(delta + t * H * 640 + 128 + k)
        c = tl.load(delta + t * H * 640 + 256 + v)
        h = h * a[None, :]
        h = tl.fma(c[:, None], b[None, :], h)
    tl.store(base, h)
    i = (head * (128 // BV) + tile) * 128 + k
    w = tl.load(windows + (row * (WIDTH + 2) + step) * (3 * H * 128) + i, i < HIST, 0.0)
    tl.store(hist + slot * HIST + i, w, i < HIST)
