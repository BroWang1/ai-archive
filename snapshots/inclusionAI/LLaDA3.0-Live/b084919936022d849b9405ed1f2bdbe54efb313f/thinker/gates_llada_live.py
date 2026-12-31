"""SM90 BF16 KDA and MLA gates tiled by local heads."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit(do_not_specialize=["N"])
def _gated_rows(
    X,
    G,
    W,
    OUT,
    stride_g,
    eps,
    N,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    PAIR: tl.constexpr,
):
    # Keep the head reduction and the BF16 rounding point of the two scans.
    token = tl.program_id(0)
    offsets = tl.program_id(1) * H * 128 + tl.arange(0, H * 128)
    addr = token * WIDTH + offsets
    gate = tl.load(G + token * stride_g + offsets).to(tl.float32)
    x = tl.load(X + addr)
    if PAIR:
        right = tl.load(X + N * WIDTH + addr)
        x = (x + right).to(tl.bfloat16)
    rows = tl.reshape(x, (H, 128)).to(tl.float32)
    var = tl.sum(rows * rows, 1) / 128
    inv = 1 / tl.sqrt(var + eps)
    w = tl.load(W + tl.arange(0, 128)).to(tl.float32)
    result = (rows * inv[:, None]) * w[None, :]
    y = tl.reshape(result, (H * 128,)) * tl.sigmoid(gate)
    tl.store(OUT + addr, y)


def gated_rows(x, gate, weight, eps, *, pair):
    """Fuse the optional two-direction sum, strided gate load and RMSNorm."""
    n, width = gate.shape
    tile = min(width // 128, 8)
    assert weight.shape == (128,) and weight.is_contiguous()
    assert width in (256, 512, 1024, 2048, 4096) and gate.stride(1) == 1
    assert x.numel() == (2 if pair else 1) * n * width and x.is_contiguous()
    out = gate.new_empty((n, width))
    _gated_rows[(n, width // (128 * tile))](
        x, gate, weight, out, gate.stride(0), eps, n, width, tile, pair, num_warps=1
    )
    return out


@triton.jit
def _mla_gate(VALUE, GATE, OUT, HEADS: tl.constexpr, H: tl.constexpr):
    row = tl.program_id(0)
    heads = tl.program_id(1) * H + tl.arange(0, H)
    cols = tl.arange(0, 128)
    off = row * HEADS * 128 + heads[:, None] * 128 + cols[None, :]
    g = tl.load(GATE + row * HEADS + heads).to(tl.float32)
    # Preserve the eager BF16 conversion before the value multiplication.
    # tl.div_rn can emit div.rn.ftz.f32, which zeroes BF16 subnormals
    # that the torch FP32 sigmoid would keep.
    denominator = 1.0 + libdevice.exp(-g)
    scale = tl.inline_asm_elementwise(
        "div.rn.f32 $0, 0f3f800000, $1;",
        constraints="=f,f",
        args=[denominator],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    ).to(tl.bfloat16)
    v = tl.load(VALUE + off)
    tl.store(OUT + off, v * scale[:, None])


def mla_gate(value, gate):
    """Apply the per-head MLA gate, keeping the eager path's rounding."""
    n, heads = gate.shape
    tile = min(heads, 8)
    assert value.shape == (n, heads, 128) and heads in (2, 4, 8, 16, 32)
    assert value.is_contiguous() and gate.is_contiguous()
    out = torch.empty_like(value)
    _mla_gate[(n, heads // tile)](value, gate, out, heads, tile, num_warps=2)
    return out


@triton.jit
def _residual_norm(X, R, W, Y, SCALE: tl.constexpr, FIRST: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    pos = row * 1536 + col
    x = tl.load(X + pos, col < 1536, 0.0).to(tl.float32)
    if not FIRST:
        x += tl.load(R + pos, col < 1536, 0.0).to(tl.float32)
        tl.store(R + pos, x, col < 1536)
    w = tl.load(W + col, col < 1536, 0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 1536 + SCALE)
    tl.store(Y + pos, x * inv * w, col < 1536)


def residual_norm(x, residual, weight):
    # Normalize the FP32 sum before casting the stored residual to BF16.
    output = torch.empty_like(x)
    if residual is None:
        residual = x.clone()
        first = True
    else:
        first = False
    _residual_norm[(x.size(0),)](x, residual, weight, output, 1e-6, first, num_warps=4)
    return output, residual
