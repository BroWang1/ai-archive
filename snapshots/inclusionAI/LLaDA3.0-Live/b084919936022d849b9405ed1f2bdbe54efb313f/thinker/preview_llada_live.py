"""Read-only bidirectional KDA for the llada-hybrid noisy block.

Each program owns a direction and a tile of value channels. The clean prefix
initializes the forward lane only. The reverse lane reads strictly later slots.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _torch_sigmoid(x):
    # Match the FP32 exp and round-to-nearest division in the eager CUDA path.
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _pack_bidir_inputs(
    Q,
    K,
    V,
    A,
    BETA,
    A_LOG,
    DT,
    CQ,
    CK,
    CV,
    G,
    WRITE,
    T: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    DS: tl.constexpr,
    LS: tl.constexpr,
    RAW_BETA: tl.constexpr,
    LOWER: tl.constexpr,
    PREPARE_SCAN: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    batch, pos, head = row // (T * H), row // H % T, row % H
    key = tl.arange(0, BK)
    val = tl.arange(0, BV)
    q = tl.load(
        Q + batch * QS[0] + pos * QS[1] + head * QS[2] + key * QS[3], key < DK, other=0
    )
    k = tl.load(
        K + batch * KS[0] + pos * KS[1] + head * KS[2] + key * KS[3], key < DK, other=0
    )
    v = tl.load(
        V + batch * VS[0] + pos * VS[1] + head * VS[2] + val * VS[3], val < DV, other=0
    )
    if PREPARE_SCAN:
        # The two scan directions and all value tiles share this row.
        q = q.to(tl.float32)
        k = k.to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * SCALE
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    tl.store(CQ + row * DK + key, q, key < DK)
    tl.store(CK + row * DK + key, k, key < DK)
    tl.store(CV + row * DV + val, v, val < DV)
    raw = tl.load(
        A + batch * AS[0] + pos * AS[1] + head * AS[2] + key * AS[3], key < DK, other=0
    ).to(tl.float32)
    bias = tl.load(DT + head * DS[0] + key * DS[1], key < DK, other=0).to(tl.float32)
    rate = libdevice.exp(tl.load(A_LOG + head * LS).to(tl.float32))
    x = raw + bias
    if LOWER is None:
        g = -rate * tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    else:
        g = LOWER * _torch_sigmoid(rate * x)
    beta = tl.load(BETA + batch * BS[0] + pos * BS[1] + head * BS[2]).to(tl.float32)
    if RAW_BETA:
        beta = _torch_sigmoid(beta)
    if PREPARE_SCAN:
        g = tl.exp(g)
    tl.store(G + row * DK + key, g, key < DK)
    tl.store(WRITE + row, beta)


# Preserve the reference four-warp reduction groups in the one-warp scan.
# A normal tl.sum with this value tile would change the proposal order.
@triton.jit
def _bidir_readout(x, BV: tl.constexpr, ORDERED: tl.constexpr):
    if not ORDERED:
        return tl.sum(x, axis=0)
    parts = tl.sum(tl.reshape(x, (4, 4, 8, BV)), axis=0)
    lanes = tl.sum(parts, axis=1)
    evens, odds = tl.split(tl.permute(tl.reshape(lanes, (2, 2, BV)), (0, 2, 1)))
    return tl.sum(evens, axis=0) + tl.sum(odds, axis=0)


@triton.jit
def _bidir_scan(
    Q,
    K,
    V,
    G,
    BETA,
    STATE,
    OUT,
    B: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    PREPARED: tl.constexpr,
    ORDERED: tl.constexpr = False,
):
    value_col = tl.program_id(0) * BV + tl.arange(0, BV)
    bh = tl.program_id(1)
    reverse = tl.program_id(2)
    key_col = tl.arange(0, BK)
    if reverse == 0:
        state = tl.load(
            STATE + (bh * DK + key_col[:, None]) * DV + value_col[None, :],
            (key_col[:, None] < DK) & (value_col[None, :] < DV),
            other=0,
        ).to(tl.float32)
    else:
        state = tl.full((BK, BV), 0, tl.float32)
    for step in range(T):
        pos = tl.where(reverse == 0, step, T - 1 - step)
        row = ((bh // H) * T + pos) * H + bh % H
        q = tl.load(Q + row * DK + key_col, key_col < DK, other=0).to(tl.float32)
        k = tl.load(K + row * DK + key_col, key_col < DK, other=0).to(tl.float32)
        if not PREPARED:
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * SCALE
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        read = tl.full((BV,), 0, tl.float32)
        if reverse != 0:
            read = _bidir_readout(q[:, None] * state, BV, ORDERED)
        gate = tl.load(G + row * DK + key_col, key_col < DK, other=0).to(tl.float32)
        if not PREPARED:
            gate = tl.exp(gate)
        state = state * gate[:, None]
        beta = tl.load(BETA + row).to(tl.float32)
        value = tl.load(V + row * DV + value_col, value_col < DV, other=0).to(
            tl.float32
        )
        residual = value - _bidir_readout(k[:, None] * state, BV, ORDERED)
        state = state + (beta * k)[:, None] * residual[None, :]
        if reverse == 0:
            read = _bidir_readout(q[:, None] * state, BV, ORDERED)
        tl.store(
            OUT + (reverse * B * T * H + row) * DV + value_col, read, value_col < DV
        )


def _prepare_inputs(q, k, v, a, b, A_log, dt_bias, lower_bound, prepare_scan=False):
    batch, width, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    raw_beta = a.ndim == 3
    a = a.reshape_as(q)
    b = b.reshape(batch, width, heads)
    dt_bias = dt_bias.reshape(heads, key_dim)
    A_log = A_log.reshape(heads)
    cq, ck = (
        torch.empty_like(
            t,
            dtype=torch.float32 if prepare_scan else t.dtype,
            memory_format=torch.contiguous_format,
        )
        for t in (q, k)
    )
    cv = torch.empty_like(v, memory_format=torch.contiguous_format)
    g = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    write = torch.empty(b.shape, dtype=torch.float32, device=q.device)
    _pack_bidir_inputs[(batch * width * heads,)](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        cq,
        ck,
        cv,
        g,
        write,
        width,
        heads,
        key_dim,
        value_dim,
        triton.next_power_of_2(key_dim),
        triton.next_power_of_2(value_dim),
        q.stride(),
        k.stride(),
        v.stride(),
        a.stride(),
        b.stride(),
        dt_bias.stride(),
        A_log.stride(0),
        raw_beta,
        lower_bound,
        prepare_scan,
        key_dim**-0.5,
        enable_fp_fusion=False,
    )
    return cq, ck, cv, g, write


@triton.jit
def _transpose_b32_state_slots(
    STATE,
    SLOTS,
    INITIAL,
    STRIDES: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    # Gather [slot, head, value, key] as contiguous [batch, head, key, value]
    # without changing the scan's reduction order.
    bh = tl.program_id(2)
    h = bh % HEADS
    slot = tl.load(SLOTS + bh // HEADS).to(tl.int64)
    k = tl.program_id(1) * TILE + tl.arange(0, TILE)
    v = tl.program_id(0) * TILE + tl.arange(0, TILE)
    base = STATE + slot * STRIDES[0] + h * STRIDES[1]
    tile = tl.load(base + v[:, None] * STRIDES[2] + k[None, :] * STRIDES[3])
    tl.store(INITIAL + (bh * DIM + k[:, None]) * DIM + v[None, :], tl.trans(tile))


@triton.jit
def _bidir_dot_128(x, state):
    # Values 32 keys apart share a lane. The first product must be rounded
    # before contracting the other three, as in the ordered B32 scan.
    p = x[1][:, None] * state[1]
    p = tl.fma(x[0][:, None], state[0], p)
    p = tl.fma(x[2][:, None], state[2], p)
    p = tl.fma(x[3][:, None], state[3], p)
    return tl.sum(p, axis=0)


@triton.jit
def _bidir_scan_vk(
    Q,
    K,
    V,
    G,
    BETA,
    STATE,
    SLOTS,
    OUT,
    B: tl.constexpr,
    BV: tl.constexpr,
    LENGTH: tl.constexpr,
    HEADS: tl.constexpr,
):
    """Read the live [slot, head, value, key] state without staging a transpose."""
    bh = tl.program_id(1)
    reverse = tl.program_id(2)
    seq, head = bh // HEADS, bh % HEADS
    slot = tl.load(SLOTS + seq).to(tl.int64)
    lane = tl.arange(0, 32)
    # Rotate the key index so a warp's 16, 8, 4, 2, 1 butterfly adds keys
    # at distances 4, 2, 1, 16, 8, matching _bidir_readout's reduction.
    key = (lane >> 2) | ((lane & 3) << 3)
    value = tl.program_id(0) * BV + tl.arange(0, BV)
    base = (
        STATE + (slot * HEADS + head) * 128 * 128 + value[None, :] * 128 + key[:, None]
    )
    state = ()
    for i in tl.static_range(4):
        if reverse == 0:
            tile = tl.load(base + i * 32)
        else:
            tile = tl.full((32, BV), 0, tl.float32)
        state += (tile,)
    for t in tl.range(LENGTH, loop_unroll_factor=2):
        pos = tl.where(reverse == 0, t, LENGTH - 1 - t)
        row = (seq * LENGTH + pos) * HEADS + head
        beta = tl.load(BETA + row)
        v = tl.load(V + row * 128 + value).to(tl.float32)
        q, k, g = (), (), ()
        for i in tl.static_range(4):
            offset = row * 128 + i * 32 + key
            q += (tl.load(Q + offset),)
            k += (tl.load(K + offset),)
            g += (tl.load(G + offset),)
        # The reverse lane reads strictly later tokens. The forward lane
        # includes this token, so its readout follows the update.
        result = tl.full((BV,), 0, tl.float32)
        if reverse != 0:
            result = _bidir_dot_128(q, state)
        decayed = ()
        for i in tl.static_range(4):
            decayed += (state[i] * g[i][:, None],)
        residual = v - _bidir_dot_128(k, decayed)
        state = ()
        for i in tl.static_range(4):
            state += (tl.fma((beta * k[i])[:, None], residual[None, :], decayed[i]),)
        if reverse == 0:
            result = _bidir_dot_128(q, state)
        tl.store(OUT + (reverse * B * LENGTH * HEADS + row) * 128 + value, result)


def llada_hybrid_bidir_kda_preview(
    q,
    k,
    v,
    a,
    b,
    state_vk,
    slots,
    A_log,
    dt_bias,
    lower_bound,
    *,
    fast_scan=False,
    return_parts=False,
):
    """Q/K/V [B,T,H,D]. SGLang stores persistent state as [slot,H,V,K].

    A flat gate projection carries raw beta logits. The unfused projection
    passes a four-dimensional gate and already activated beta.
    """
    batch, width, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    prepare_scan = (
        (
            (
                heads in (2, 4, 8, 16)
                and (batch == 1 or (heads == 8 and 2 <= batch <= 8))
            )
            or (fast_scan and heads in (2, 4, 8, 16, 32) and 1 <= batch <= 8)
        )
        and q.shape == k.shape == v.shape == (batch, width, heads, 128)
        and (width == 32 or (fast_scan and width in (8, 16)))
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    )
    cq, ck, cv, g, write = _prepare_inputs(
        q, k, v, a, b, A_log, dt_bias, lower_bound, prepare_scan
    )
    can_gather = (
        prepare_scan
        and (fast_scan or heads in (8, 16))
        and slots.shape == (batch,)
        and slots.is_contiguous()
        and slots.device == state_vk.device == q.device
        and state_vk.shape[1:] == (heads, value_dim, key_dim)
    )
    output = torch.empty(
        (2, batch, width, heads, value_dim), dtype=torch.float32, device=v.device
    )
    use_ordered = (
        fast_scan
        and prepare_scan
        and (fast_scan or heads == 8)
        and 6 <= batch <= 8
        and state_vk.dtype == torch.float32
    )
    # At batch 1 with small blocks keep enough programs in flight by assigning four value
    # columns to each warp. The VK scan reads the slot in place, preserving
    # the four-warp reference reduction without a separate gather/transpose.
    single = (
        batch == 1
        and width in (8, 16)
        and fast_scan
        and state_vk.dtype == torch.float32
    )
    if (
        (use_ordered or single)
        and can_gather
        and state_vk.is_contiguous()
        and slots.dtype in (torch.int32, torch.int64)
        and triton.__version__ == "3.5.1"
    ):
        # This layout depends on the one-warp FP32 reduction above. Other
        # compiler versions use the established transposed-state path.
        # Keep the same one-warp key reduction. At full B16 occupancy
        # each program can update twice as many independent value columns.
        bv = 4 if single else (16 if batch == 8 and width == 16 and fast_scan else 8)
        _bidir_scan_vk[(128 // bv, batch * heads, 2)](
            cq,
            ck,
            cv,
            g,
            write,
            state_vk,
            slots,
            output,
            batch,
            bv,
            width,
            heads,
            num_warps=1,
        )
        if return_parts:
            return output
        return torch.add(output[0], output[1], out=torch.empty_like(cv))
    if can_gather:
        initial = state_vk.new_empty((batch, heads, key_dim, value_dim))
        tile = 32 if heads == 8 else 16
        _transpose_b32_state_slots[(value_dim // tile, key_dim // tile, batch * heads)](
            state_vk,
            slots,
            initial,
            state_vk.stride(),
            heads,
            key_dim,
            tile,
            num_warps=4,
        )
    else:
        initial = state_vk.transpose(-1, -2).index_select(0, slots)
    bv = 32 if use_ordered else 16
    _bidir_scan[(triton.cdiv(value_dim, bv), batch * heads, 2)](
        cq,
        ck,
        cv,
        g,
        write,
        initial,
        output,
        batch,
        width,
        heads,
        key_dim,
        value_dim,
        triton.next_power_of_2(key_dim),
        bv,
        key_dim**-0.5,
        prepare_scan,
        ORDERED=use_ordered,
        num_warps=1 if use_ordered else 4,
    )
    if return_parts:
        return output
    out = torch.empty_like(cv)
    return torch.add(output[0], output[1], out=out)


@triton.jit
def _bidir_conv4_kernel(
    X,
    HISTORY,
    SLOTS,
    LEFT,
    RIGHT,
    OUT,
    WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    XS: tl.constexpr,
    HS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    LS: tl.constexpr,
    RS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(1)
    batch, pos = row // WIDTH, row % WIDTH
    channels = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = channels < CHANNELS
    slot = tl.load(SLOTS + batch * SLOT_STRIDE).to(tl.int64)
    left = tl.full((BLOCK_C,), 0, tl.float32)
    right = tl.full((BLOCK_C,), 0, tl.float32)

    # Read the three left boundary taps from the request's persistent state.
    for tap in tl.static_range(4):
        src = pos + tap - 3
        if src < 0:
            x = tl.load(
                HISTORY + slot * HS[0] + (src + 3) * HS[1] + channels * HS[2],
                mask,
                other=0,
            ).to(tl.float32)
        else:
            x = tl.load(
                X + batch * XS[0] + src * XS[1] + channels * XS[2], mask, other=0
            ).to(tl.float32)
        weight = tl.load(LEFT + channels * LS[0] + tap * LS[1], mask, other=0)
        left = tl.fma(x, weight.to(tl.float32), left)

    for tap in tl.static_range(3):
        src = pos + tap + 1
        x = tl.load(
            X + batch * XS[0] + src * XS[1] + channels * XS[2],
            (src < WIDTH) & mask,
            other=0,
        )
        weight = tl.load(RIGHT + channels * RS[0] + tap * RS[1], mask, other=0)
        right = tl.fma(x.to(tl.float32), weight.to(tl.float32), right)

    x = left + right
    out = tl.div_rn(x, 1.0 + libdevice.exp(-x))
    tl.store(OUT + row * CHANNELS + channels, out, mask)


def bidir_conv4(x, history, slots, left_weight, right_weight):
    """Read-only 4-tap left and 3-tap right depthwise convolutions with SiLU."""
    batch, width, channels = x.shape
    out = torch.empty((batch, width, channels), dtype=x.dtype, device=x.device)
    block_channels = 128
    _bidir_conv4_kernel[(triton.cdiv(channels, block_channels), batch * width)](
        x,
        history,
        slots,
        left_weight,
        right_weight,
        out,
        width,
        channels,
        x.stride(),
        history.stride(),
        slots.stride(0),
        left_weight.stride(),
        right_weight.stride(),
        block_channels,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
