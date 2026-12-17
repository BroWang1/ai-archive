"""Split-KV absorbed-MLA decode attention for UTU's TP-sharded MLA layers.

Each rank holds ``H`` (4 under TP8) query heads against one shared latent KV
row per token: ``[c_kv (512) | k_pe (64)]`` bf16, page size 1, addressed through
``req_to_token``.  The latent row is both K (all 576 dims) and V (first 512),
so one load serves the score and the PV products.

The split count is a compile-time constant (CUDA-graph safe); every split
derives its token range from the device ``seq_lens``.  Splits shorter than
``MIN_SPLIT_TOKENS`` are merged, so short contexts use few splits and the
combine only reads the active partials.
"""

from pathlib import Path

import torch
import triton
import triton.language as tl

from .utu_opt import MLA_CUDA, PDL

LOG2E = 1.4426950408889634
_CSRC = Path(__file__).resolve().parent / "csrc"

# CUDA split kernel (csrc/utu_mla_decode.cuh): 32-token stages in a 3-stage
# ring (~113 KB smem), two CTAs per SM, so 264 splits are one wave.  One CTA
# per SM with 6 stages is ~2% faster in isolation, but its single consumer warp
# per SM sub-partition sits close to the critical path and loses to Triton once
# the server's SM clock drops; two CTAs hide each other's consumer latency.
# Four producer warps per CTA keep enough cp.async in flight.
CUDA_NUM_SPLITS = 264
CUDA_BLOCK_N = 32
CUDA_STAGES = 3
CUDA_PRODUCERS = 4

# Two split CTAs fit per H200 SM (~190 regs, ~95 KB smem), so 264 split CTAs
# (per batch, divided among its sequences) are exactly one wave on 132 SMs.
NUM_SPLITS = 264
MIN_SPLIT_TOKENS = 64
BLOCK_N = 64
NUM_WARPS = 4
NUM_STAGES = 3
SPLIT_ALIGN = 16
COMBINE_BLOCK_D = 16
COMBINE_WARPS = 4
WORKSPACE_ROWS = 1024


@triton.jit
def _split_len(seq, NUM_SPLITS: tl.constexpr, MIN_SPLIT: tl.constexpr, ALIGN: tl.constexpr):
    split = tl.maximum(tl.cdiv(seq, NUM_SPLITS), MIN_SPLIT)
    return tl.cdiv(split, ALIGN) * ALIGN


@triton.jit
def _mla_decode_split_kernel(
    qn_ptr,
    qp_ptr,
    kv_ptr,
    r2t_ptr,
    req_ptr,
    seq_ptr,
    o_ptr,
    lse_ptr,
    stride_qn_t,
    stride_qn_h,
    stride_qp_t,
    stride_qp_h,
    stride_kv,
    stride_r2t,
    scale_log2,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D: tl.constexpr,
    DR: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    MIN_SPLIT: tl.constexpr,
    ALIGN: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    sid = tl.program_id(0)
    b = tl.program_id(1)
    seq = tl.load(seq_ptr + b).to(tl.int32)
    req = tl.load(req_ptr + b).to(tl.int64)
    split = _split_len(seq, NUM_SPLITS, MIN_SPLIT, ALIGN)
    start = sid * split
    end = tl.minimum(start + split, seq)
    if start >= seq:
        return

    offs_h = tl.arange(0, BLOCK_H)
    hmask = offs_h < H
    offs_d = tl.arange(0, D)
    offs_r = tl.arange(0, DR)
    qn = tl.load(
        qn_ptr + b * stride_qn_t + offs_h[:, None] * stride_qn_h + offs_d[None, :],
        mask=hmask[:, None],
        other=0.0,
    )
    qp = tl.load(
        qp_ptr + b * stride_qp_t + offs_h[:, None] * stride_qp_h + offs_r[None, :],
        mask=hmask[:, None],
        other=0.0,
    )

    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, D], dtype=tl.float32)
    r2t = r2t_ptr + req * stride_r2t
    for n0 in range(start, end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        nmask = offs_n < end
        loc = tl.load(r2t + offs_n, mask=nmask, other=0).to(tl.int64)
        row = kv_ptr + loc[:, None] * stride_kv
        kn = tl.load(row + offs_d[None, :], mask=nmask[:, None], other=0.0)
        kp = tl.load(row + D + offs_r[None, :], mask=nmask[:, None], other=0.0)
        s = tl.dot(qn, tl.trans(kn))
        s = tl.dot(qp, tl.trans(kp), s)
        s = tl.where(nmask[None, :], s * scale_log2, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kn.dtype), kn, acc)
        m_i = m_new

    base = (b * NUM_SPLITS + sid) * H
    tl.store(
        o_ptr + (base + offs_h[:, None]) * D + offs_d[None, :],
        acc / l_i[:, None],
        mask=hmask[:, None],
    )
    tl.store(lse_ptr + base + offs_h, m_i + tl.log2(l_i), mask=hmask)


@triton.jit
def _mla_decode_combine_kernel(
    o_part_ptr,
    lse_ptr,
    seq_ptr,
    out_ptr,
    stride_out_t,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    MIN_SPLIT: tl.constexpr,
    ALIGN: tl.constexpr,
    BLOCK_S: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    dblk = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    seq = tl.load(seq_ptr + b).to(tl.int32)
    split = _split_len(seq, NUM_SPLITS, MIN_SPLIT, ALIGN)
    active = tl.cdiv(seq, split)

    offs_s = tl.arange(0, BLOCK_S)
    smask = offs_s < active
    lse = tl.load(lse_ptr + (b * NUM_SPLITS + offs_s) * H + h, mask=smask, other=float("-inf"))
    m = tl.max(lse, 0)
    w = tl.exp2(lse - m)
    w = w / tl.sum(w, 0)

    offs_d = dblk * BLOCK_D + tl.arange(0, BLOCK_D)
    o = tl.load(
        o_part_ptr + ((b * NUM_SPLITS + offs_s[:, None]) * H + h) * D + offs_d[None, :],
        mask=smask[:, None],
        other=0.0,
    )
    out = tl.sum(o * w[:, None], 0)
    tl.store(out_ptr + b * stride_out_t + h * D + offs_d, out.to(out_ptr.dtype.element_ty))


_WORKSPACE = {}


def _workspace(rows: int, h: int, d: int, device):
    """Shared fp32 partials, allocated once (before graph capture) and reused."""

    key = (device, h, d)
    ws = _WORKSPACE.get(key)
    if ws is None or ws[0].shape[0] < rows:
        cap = max(rows, WORKSPACE_ROWS)
        ws = (
            torch.empty((cap, h, d), dtype=torch.float32, device=device),
            torch.empty((cap, h), dtype=torch.float32, device=device),
        )
        _WORKSPACE[key] = ws
    return ws


_CUDA_MODULES = {}


def _cuda_module(block_n: int, stages: int, producers: int, req_dtype, seq_dtype):
    key = (block_n, stages, producers, req_dtype, seq_dtype)
    mod = _CUDA_MODULES.get(key)
    if mod is None:
        from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

        args = make_cpp_args(block_n, stages, producers, req_dtype, seq_dtype, PDL and is_arch_support_pdl())
        mod = load_jit(
            "utu_mla_decode_split",
            *args,
            cuda_files=[str(_CSRC / "utu_mla_decode.cuh")],
            cuda_wrappers=[("split", f"utu_mla::MlaDecodeSplit<{args}>::run")],
        )
        _CUDA_MODULES[key] = mod
    return mod


def supported(q_nope: torch.Tensor, q_pe: torch.Tensor, kv: torch.Tensor) -> bool:
    return (
        q_nope.dim() == 3
        and q_nope.shape[1] <= 16
        and q_nope.shape[2] == 512
        and q_pe.shape[2] == 64
        and q_nope.stride(2) == 1
        and q_pe.stride(2) == 1
        and q_nope.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and kv.shape[-1] == 576
    )


def decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    out: torch.Tensor = None,
    config: dict = None,
) -> torch.Tensor:
    """q_nope ``[T, H, 512]``, q_pe ``[T, H, 64]``, kv ``[N, 1, 576]`` -> ``[T, H*512]``."""

    cfg = dict(
        num_splits=NUM_SPLITS,
        min_split=MIN_SPLIT_TOKENS,
        block_n=BLOCK_N,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
        align=SPLIT_ALIGN,
        combine_block_d=COMBINE_BLOCK_D,
        combine_warps=COMBINE_WARPS,
    )
    t, h, d = q_nope.shape
    use_cuda = (config or {}).get("impl", "cuda" if MLA_CUDA else "triton") == "cuda"
    use_cuda = use_cuda and h == 4 and req_to_token.dtype == torch.int32
    if use_cuda:
        cfg.update(
            num_splits=CUDA_NUM_SPLITS,
            block_n=CUDA_BLOCK_N,
            num_stages=CUDA_STAGES,
            num_producers=CUDA_PRODUCERS,
        )
    if config:
        cfg.update(config)
    splits = max(1, cfg["num_splits"] // t)
    kv2 = kv.view(kv.shape[0], -1)
    o_part, lse_part = _workspace(t * splits, h, d, q_nope.device)
    if out is None:
        out = torch.empty((t, h * d), dtype=q_nope.dtype, device=q_nope.device)
    if use_cuda:
        _cuda_module(
            cfg["block_n"], cfg["num_stages"], cfg["num_producers"], req_pool_indices.dtype, seq_lens.dtype
        ).split(
            q_nope,
            q_pe,
            kv2,
            req_to_token,
            req_pool_indices,
            seq_lens,
            o_part,
            lse_part,
            q_nope.stride(0),
            q_nope.stride(1),
            q_pe.stride(0),
            q_pe.stride(1),
            kv2.stride(0),
            req_to_token.stride(0),
            sm_scale * LOG2E,
            t,
            splits,
            cfg["min_split"],
            cfg["align"],
        )
    else:
        _launch_triton_split(q_nope, q_pe, kv2, req_to_token, req_pool_indices, seq_lens, o_part, lse_part,
                             sm_scale, cfg, splits)
    if cfg.get("skip_combine"):
        return out
    _mla_decode_combine_kernel[(d // cfg["combine_block_d"], h, t)](
        o_part,
        lse_part,
        seq_lens,
        out,
        out.stride(0),
        H=h,
        D=d,
        BLOCK_D=cfg["combine_block_d"],
        NUM_SPLITS=splits,
        MIN_SPLIT=cfg["min_split"],
        ALIGN=cfg["align"],
        BLOCK_S=triton.next_power_of_2(splits),
        PDL=PDL,
        num_warps=cfg["combine_warps"],
        launch_pdl=PDL,
    )
    return out


def _launch_triton_split(q_nope, q_pe, kv2, req_to_token, req_pool_indices, seq_lens, o_part, lse_part, sm_scale,
                         cfg, splits):
    t, h, d = q_nope.shape
    dr = q_pe.shape[2]
    _mla_decode_split_kernel[(splits, t)](
        q_nope,
        q_pe,
        kv2,
        req_to_token,
        req_pool_indices,
        seq_lens,
        o_part,
        lse_part,
        q_nope.stride(0),
        q_nope.stride(1),
        q_pe.stride(0),
        q_pe.stride(1),
        kv2.stride(0),
        req_to_token.stride(0),
        sm_scale * LOG2E,
        H=h,
        BLOCK_H=16,
        D=d,
        DR=dr,
        BLOCK_N=cfg["block_n"],
        NUM_SPLITS=splits,
        MIN_SPLIT=cfg["min_split"],
        ALIGN=cfg["align"],
        PDL=PDL,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
        launch_pdl=PDL,
    )
