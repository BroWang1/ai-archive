"""TP1, BF16 routed FFN. No materialization of selected expert weights."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from triton.language.extra import libdevice


@triton.jit
def _tile_schedule(COUNTS, TILES, MAX_PER_EXPERT: tl.constexpr):
    # Each expert writes only its nonempty 16-row tiles. A token can select
    # an expert at most once, so ceil(tokens/16) lanes suffice per expert.
    expert = tl.program_id(0)
    index = tl.arange(0, 128)
    sizes = (tl.load(COUNTS + index) + 15) // 16
    start = tl.sum(tl.where(index < expert, sizes, 0), 0)
    count = (tl.load(COUNTS + expert) + 15) // 16
    j = tl.arange(0, MAX_PER_EXPERT)
    tl.store(TILES + 1 + start + j, expert + 128 * j, j < count)
    if expert == 127:
        tl.store(TILES, start + count)


@triton.jit(do_not_specialize=["TOKENS"])
def _expert_gemm(
    X,
    W,
    Y,
    ORDER,
    OFF,
    MIX,
    TILES,
    N: tl.constexpr,
    K: tl.constexpr,
    TOKENS,
    DIRECT: tl.constexpr,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # One tile owns one expert. ORDER maps its rows back to (token, route).
    row = tl.program_id(1)
    m = tl.program_id(2) * BM
    if DIRECT:
        expert = tl.load(ORDER + row)
        length = 1
        base = row
    else:
        if TILES is not None:
            if row >= tl.load(TILES):
                return
            tile = tl.load(TILES + 1 + row)
            expert, m = tile % 128, (tile // 128) * BM
        else:
            expert = row
        length = tl.load(OFF + expert)
        base = expert * TOKENS
    if m >= length:
        return
    i = m + tl.arange(0, BM)
    j = tl.program_id(0) * BN + tl.arange(0, BN)
    if DIRECT:
        pos = base + i
    else:
        pos = tl.load(ORDER + base + i, i < length, other=0)
    token = pos // 8 if FIRST else pos
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k in range(K // BK):
        ix = k * BK + tl.arange(0, BK)
        x = tl.load(X + token[:, None] * K + ix[None, :], i[:, None] < length, other=0.0)
        w = tl.load(W + (expert * N + j[:, None]) * K + ix[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    if MIX is not None:
        prob = tl.load(MIX + pos, i < length, other=0.0)
        acc = acc * prob[:, None]
    tl.store(Y + pos[:, None] * N + j[None, :], acc, i[:, None] < length)


def project(x, bank, order, offsets, tokens, first, mix=None, tiles=None):
    n, k = bank.shape[1:]
    out = x.new_empty((tokens * 8, n))
    bn = 64 if tokens > 1 else 32
    grid = (n // bn, 8 if tokens == 1 else 128, triton.cdiv(tokens, 16))
    if tiles is not None:
        grid = (n // bn, tiles.numel() - 1, 1)
    _expert_gemm[grid](
        x,
        bank,
        out,
        order,
        offsets,
        mix,
        tiles,
        n,
        k,
        tokens,
        tokens == 1,
        first,
        16,
        bn,
        64,
        num_warps=2,
        num_stages=3,
    )
    return out


@triton.jit
def _silu_mul(X, Y, N: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    gate = tl.load(X + row * 2 * N + i).to(tl.float32)
    up = tl.load(X + row * 2 * N + N + i).to(tl.float32)
    tl.store(Y + row * N + i, tl.div_rn(gate, 1.0 + libdevice.exp(-gate)) * up)


def swiglu(x):
    n = x.size(1) // 2
    out = x.new_empty((x.size(0), n))
    _silu_mul[(x.size(0), n // 128)](x, out, n, 128, num_warps=1)
    return out


@torch.no_grad()
def pack_rows(parameters):
    """Concatenate matrices once and let the original parameters own disjoint slices.

    Each slice is contiguous, still has its checkpoint shape and can be saved
    independently. Packing one bank at a time bounds temporary GPU storage.
    """
    parameters = tuple(parameters)
    packed = torch.cat(parameters, dim=0)
    start = 0
    for weight in parameters:
        weight.set_(packed.narrow(0, start, weight.size(0)))
        start += weight.size(0)
    return packed


class Dense:
    def __init__(self, mlp):
        self.gate_up = pack_rows((mlp.gate_proj.weight, mlp.up_proj.weight))
        self.down_proj = mlp.down_proj

    def __call__(self, x):
        return self.down_proj(swiglu(F.linear(x, self.gate_up)))


# Route in the same FP32 order for one-token and multi-token calls.
# cuBLAS GEMV and GEMM use different reduction orders for 1 and W rows.
@triton.jit
def _router(X, W, OUT):
    token = tl.program_id(0)
    expert = tl.program_id(1) * 4 + tl.arange(0, 4)
    k = tl.arange(0, 2048)
    w = tl.load(W + expert[:, None] * 1536 + k[None, :], k[None, :] < 1536, other=0.0)
    x = tl.load(X + token * 1536 + k, k < 1536, other=0.0).to(tl.float32)
    tl.store(OUT + token * 128 + expert, tl.sum(w * x[None, :], 1))


@triton.jit
def _group_topk(LOGITS, BIAS, IDS, MIX):
    row = tl.program_id(0)
    columns = tl.arange(0, 128)
    raw = tl.load(LOGITS + row * 128 + columns)
    biased = tl.sigmoid(raw) + tl.load(BIAS + columns)
    # Four of eight groups. Resolve exact ties by lowest group/expert ID.
    matrix = tl.reshape(biased, (8, 16))
    scores = tl.sum(tl.topk(matrix, 2), 1)
    threshold = tl.min(tl.topk(scores, 4), 0)
    above, tied = scores > threshold, scores == threshold
    remain = 4 - tl.sum(above.to(tl.int32), 0)
    live = above | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= remain))
    values = tl.reshape(tl.where(live[:, None], matrix, -float("inf")), (128,))
    cutoff = tl.min(tl.topk(values, 8), 0)
    order = tl.where(values > cutoff, 256 - columns, tl.where(values == cutoff, 128 - columns, 0))
    ids = (-tl.topk(order, 8)) & 127
    weights = tl.sigmoid(tl.load(LOGITS + row * 128 + ids))
    dest = row * 8 + tl.arange(0, 8)
    tl.store(IDS + dest, ids)
    tl.store(MIX + dest, weights / tl.sum(weights, 0))


@triton.jit(do_not_specialize=["T"])
def _assign(IDS, ORDER, COUNTS, T, WIDTH: tl.constexpr):
    e = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    match = tl.load(IDS + cols, cols < T * 8, other=-1) == e
    place = tl.cumsum(match.to(tl.int32), 0) - 1
    tl.store(ORDER + e * T + place, cols, match)
    tl.store(COUNTS + e, tl.sum(match.to(tl.int32), 0))


def route(logits, bias):
    t = logits.size(0)
    mix = logits.new_empty((t, 8))
    ids = logits.new_empty((t * 8,), dtype=torch.int32)
    _group_topk[(t,)](logits, bias, ids, mix, num_warps=1)
    if t == 1:
        return ids, ids, mix
    order = ids.new_empty((128, t))
    counts = ids.new_empty(128)
    _assign[(128,)](ids, order, counts, t, triton.next_power_of_2(t * 8), num_warps=2)
    return order, counts, mix


@triton.jit
def _reduce(Y, SHARED, OUT, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    r = tl.arange(0, 8)
    c = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    out = row * 1536 + c
    y = tl.load(Y + (row * 8 + r[:, None]) * 1536 + c[None, :]).to(tl.float32)
    total = tl.sum(y, 0)
    routed = (2.5 * total).to(tl.bfloat16)
    tl.store(OUT + out, routed + tl.load(SHARED + out))


class Experts:
    def __init__(self, mlp):
        self.router_weight = mlp.gate.weight.float()
        self.expert_bias = mlp.gate.expert_bias.float()
        self.shared_experts = Dense(mlp.shared_experts)
        # Keep gate and up adjacent *within* each expert.
        self.w13 = pack_rows(
            proj.weight for expert in mlp.experts for proj in (expert.gate_proj, expert.up_proj)
        ).view(128, 1024, 1536)
        self.w2 = pack_rows(expert.down_proj.weight for expert in mlp.experts).view(128, 1536, 512)

    def __call__(self, x):
        logits = x.new_empty((x.size(0), 128), dtype=torch.float32)
        _router[(x.size(0), 32)](x, self.router_weight, logits, num_warps=8)
        order, offsets, mix = route(logits, self.expert_bias)
        t = x.size(0)
        tiles = None
        if t >= 256:
            # At most 127 extra tiles from rounding 128 counts up separately.
            tiles = offsets.new_empty(1 + triton.cdiv(8 * t, 16) + 127)
            _tile_schedule[(128,)](offsets, tiles, triton.next_power_of_2(triton.cdiv(t, 16)), num_warps=1)
        h = swiglu(project(x, self.w13, order, offsets, t, True, tiles=tiles))
        routed = project(h, self.w2, order, offsets, t, False, mix, tiles)
        out = torch.empty_like(x)
        _reduce[(t, 12)](routed, self.shared_experts(x), out, 128, num_warps=4)
        return out
