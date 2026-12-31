"""Tiled top-k and first-rejection correction for self-speculative sampling."""

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_topk(
    X,
    Out,
    Weights,
    Ids,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    FIRST: tl.constexpr,
    LAST: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < WIDTH
    x = tl.load(X + row * WIDTH + offsets, valid, other=0)
    if FIRST:
        # Nonnegative FP32 probabilities sort by bits. Invert the token ID
        # so ties prefer the smaller ID and -1 sorts below every real key.
        bits = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        x = (bits.to(tl.int64) << 32) | (0xFFFFFFFF - offsets.to(tl.int64))
    keys = tl.topk(tl.where(valid, x, -1), 32)
    j = tl.arange(0, 32)
    if LAST:
        tl.store(Ids + row * 32 + j, (~keys).to(tl.int32))
        tl.store(
            Weights + row * 32 + j,
            (keys >> 32).to(tl.int32).to(tl.float32, bitcast=True),
        )
    else:
        tl.store(Out + (row * tl.cdiv(WIDTH, BLOCK) + tile) * 32 + j, keys)


def can_select_top32(x, k):
    return (
        torch.version.cuda is not None
        and x.is_cuda
        and x.dtype == torch.float32
        and x.is_contiguous()
        and 0 < k <= 32 <= x.shape[-1]
        and 0 < x.numel() < 2**31
        and x.numel() // x.shape[-1] <= 65535
        and hasattr(tl, "topk")
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    )


def top32(x):
    """Merge disjoint tiles in decreasing (probability, -token_id) order.

    A token outside the best 32 of one tile cannot enter the global top
    32. Only the tile winners (including their original IDs) need storage.
    """
    block = 512
    warps = 1
    width = x.shape[-1]
    shape = (*x.shape[:-1], 32)
    weights = x.new_empty(shape)
    ids = x.new_empty(shape, dtype=torch.long)
    rows = x.numel() // width
    first = True
    while True:
        tiles = triton.cdiv(width, block)
        last = tiles == 1
        output = None if last else x.new_empty((rows, tiles, 32), dtype=torch.int64)
        _reduce_topk[(tiles, rows)](
            x, output, weights, ids, width, block, first, last, num_warps=warps
        )
        if last:
            return weights, ids
        x, width, first = output, tiles * 32, False


@triton.jit
def _accept_and_correct(
    P,
    P_ID,
    Q,
    Q_ID,
    X,
    U,
    Count,
    Residual,
    Ids,
    x_stride,
    u_stride,
    W: tl.constexpr,
    T: tl.constexpr,
):
    # Each row has W-1 proposals and one additional target for the bonus.
    b = tl.program_id(0)
    t = tl.arange(0, T)
    k = tl.arange(0, 32)
    live = t < W - 1
    pi = (b * W + t[:, None]) * 32 + k[None, :]
    qi = (b * (W - 1) + t[:, None]) * 32 + k[None, :]
    p = tl.load(P + pi, t[:, None] < W, other=0.0)
    q = tl.load(Q + qi, live[:, None], other=0.0)
    px_id = tl.load(P_ID + pi, live[:, None], other=-1)
    qx_id = tl.load(Q_ID + qi, live[:, None], other=-1)
    word = tl.load(X + b * x_stride + t, live, other=-1)
    coin = tl.load(U + b * u_stride + t, live, other=0.0)
    # Unique token IDs imply at most one nonzero summand in each row.
    px = tl.sum(tl.where(px_id == word[:, None], p, 0.0), 1)
    qx = tl.sum(tl.where(qx_id == word[:, None], q, 0.0), 1)
    first = tl.min(tl.where(live & (coin * qx >= px), t, W - 1), 0)
    valid = (tl.abs(p) < float("inf")) & (tl.abs(q) < float("inf"))
    ok = tl.min(valid.to(tl.int32)) == 1
    tl.store(Count + b, tl.where(ok, first, -1))

    # Align the supports only at the first rejection, in target order.
    ip = (b * W + first) * 32 + k
    iq = (b * (W - 1) + tl.minimum(first, W - 2)) * 32 + k
    pid = tl.load(P_ID + ip)
    qid = tl.load(Q_ID + iq)
    pw = tl.load(P + ip)
    qw = tl.load(Q + iq)
    aligned = tl.sum(tl.where(pid[:, None] == qid[None, :], qw[None, :], 0.0), 1)
    residual = tl.maximum(pw - aligned, 0.0)
    rejected = (first < W - 1) & (tl.max(residual, 0) > 0.0)
    tl.store(Residual + b * 32 + k, tl.where(rejected, residual, pw))
    tl.store(Ids + b * 32 + k, pid)


def accept_and_correct(target, proposal, candidates, coins):
    """Bounded graph supports, keeping the original inverse-CDF draw outside."""
    p = target.weights
    bs, width, _ = p.shape
    counts = candidates.new_empty(bs, dtype=torch.long)
    weights = p.new_empty((bs, 32))
    ids = target.ids.new_empty((bs, 32))
    _accept_and_correct[(bs,)](
        p,
        target.ids,
        proposal.weights,
        proposal.ids,
        candidates,
        coins,
        counts,
        weights,
        ids,
        candidates.stride(0),
        coins.stride(0),
        width,
        triton.next_power_of_2(width),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return counts, weights, ids
