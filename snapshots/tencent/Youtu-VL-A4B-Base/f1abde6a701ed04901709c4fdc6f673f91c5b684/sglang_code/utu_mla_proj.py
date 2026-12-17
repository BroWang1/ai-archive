"""Decode-size (T <= 2) projections around UTU's absorbed MLA attention.

SGLang's absorb path runs two flashinfer RMSNorms, ``set_mla_kv_buffer`` and
two cuBLAS bmm (W_kc / W_vc) plus the head gate as ordinary launches between
the PDL GEMVs.  Here they become two PDL kernels:

* ``qb_norm``: q_a RMSNorm folded into the q_b GEMV; extra CTAs RMSNorm c_kv
  and write the ``[c_kv | k_pe]`` row into the KV cache.
* ``head_gemv``: per-head GEMV for W_kc (q_nope -> latent) and W_vc
  (latent -> v, with the sigmoid head gate as epilogue).

Rounding points match the unfused path: bf16 after each RMSNorm, GEMV and the
gate multiply; fp32 accumulation.
"""

import torch
import triton
import triton.language as tl

from .utu_opt import PDL, head_gate_mul

MAX_T = 2


@triton.jit
def _rms_row(x_ptr, w_ptr, K: tl.constexpr, eps):
    k = tl.arange(0, K)
    x = tl.load(x_ptr + k).to(tl.float32)
    w = tl.load(w_ptr + k).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / K + eps)
    return (x * r * w).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _qb_norm_kernel(
    lat_ptr,
    qw_ptr,
    kvw_ptr,
    wb_ptr,
    q_ptr,
    kv_ptr,
    loc_ptr,
    stride_lat,
    stride_kv,
    eps,
    N,
    T: tl.constexpr,
    KQ: tl.constexpr,
    KC: tl.constexpr,
    KR: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """latent row = ``[q_a (KQ) | c_kv (KC) | k_pe (KR) | ...]``."""
    pid = tl.program_id(0)
    nblk = tl.cdiv(N, BLOCK_N)
    if pid < nblk:
        n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = n < N
        k = tl.arange(0, KQ)
        w = tl.load(wb_ptr + n[:, None] * KQ + k[None, :], mask=mask_n[:, None], other=0.0)
        w = w.to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        for t in tl.static_range(T):
            xn = _rms_row(lat_ptr + t * stride_lat, qw_ptr, KQ, eps)
            acc = tl.sum(w * xn[None, :], axis=1)
            tl.store(q_ptr + t * N + n, acc.to(q_ptr.dtype.element_ty), mask=mask_n)
    else:
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        t = pid - nblk
        row = lat_ptr + t * stride_lat
        loc = tl.load(loc_ptr + t).to(tl.int64)
        dst = kv_ptr + loc * stride_kv
        c = _rms_row(row + KQ, kvw_ptr, KC, eps)
        tl.store(dst + tl.arange(0, KC), c.to(kv_ptr.dtype.element_ty))
        r = tl.arange(0, KR)
        tl.store(dst + KC + r, tl.load(row + KQ + KC + r))


@triton.jit
def _head_gemv_kernel(
    x_ptr,
    w_ptr,
    gate_ptr,
    y_ptr,
    stride_x_t,
    stride_x_h,
    stride_gate,
    T: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GATE: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """``y[t, r] = sum_k w[r, k] * x[t, r // R, k]`` (R rows per head),
    optionally times ``bf16(sigmoid(gate[t, r // R]))``."""
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    h = tl.program_id(0) * BLOCK_N // R
    if K <= BLOCK_K:
        k = tl.arange(0, K)
        w = tl.load(w_ptr + n[:, None] * K + k[None, :]).to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        for t in tl.static_range(T):
            x = tl.load(x_ptr + t * stride_x_t + h * stride_x_h + k).to(tl.float32)
            acc = tl.sum(w * x[None, :], axis=1)
            if GATE:
                g = tl.load(gate_ptr + t * stride_gate + h).to(tl.float32)
                g = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
                acc = acc.to(tl.bfloat16).to(tl.float32) * g
            tl.store(y_ptr + t * N + n, acc.to(y_ptr.dtype.element_ty))
    else:
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        for t in tl.static_range(T):
            acc = tl.zeros([BLOCK_N], dtype=tl.float32)
            for k0 in tl.static_range(0, K, BLOCK_K):
                k = k0 + tl.arange(0, BLOCK_K)
                w = tl.load(w_ptr + n[:, None] * K + k[None, :]).to(tl.float32)
                x = tl.load(x_ptr + t * stride_x_t + h * stride_x_h + k).to(tl.float32)
                acc += tl.sum(w * x[None, :], axis=1)
            if GATE:
                g = tl.load(gate_ptr + t * stride_gate + h).to(tl.float32)
                g = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
                acc = acc.to(tl.bfloat16).to(tl.float32) * g
            tl.store(y_ptr + t * N + n, acc.to(y_ptr.dtype.element_ty))


def qb_norm(
    latent: torch.Tensor,
    q_norm_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    eps: float,
    w_qb: torch.Tensor,
    kv: torch.Tensor,
    out_cache_loc: torch.Tensor,
    kv_lora_rank: int,
    rope_dim: int,
    block_n: int = 4,
    num_warps: int = 4,
) -> torch.Tensor:
    """``q_b(rmsnorm(q_a))`` -> ``[T, N]``; writes ``[rmsnorm(c_kv) | k_pe]``
    of every token to ``kv[out_cache_loc]``."""
    t = latent.shape[0]
    n, kq = w_qb.shape
    kv2 = kv.view(kv.shape[0], -1)
    q = torch.empty((t, n), dtype=latent.dtype, device=latent.device)
    _qb_norm_kernel[(triton.cdiv(n, block_n) + t,)](
        latent,
        q_norm_w,
        kv_norm_w,
        w_qb,
        q,
        kv2,
        out_cache_loc,
        latent.stride(0),
        kv2.stride(0),
        eps,
        n,
        T=t,
        KQ=kq,
        KC=kv_lora_rank,
        KR=rope_dim,
        BLOCK_N=block_n,
        PDL=PDL,
        num_warps=num_warps,
        launch_pdl=PDL,
    )
    return q


def head_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    gate: torch.Tensor = None,
    block_n: int = None,
    block_k: int = None,
    num_warps: int = 4,
) -> torch.Tensor:
    """x ``[T, H, >=K]`` (strided), w ``[H*R, K]`` contiguous -> ``[T, H*R]``.
    T > ``MAX_T`` runs cuBLAS bmm (+ ``head_gate_mul``) instead."""
    t, h = x.shape[0], x.shape[1]
    rows, k = w.shape
    r = rows // h
    if t > MAX_T:
        # The kernel unrolls T at compile time and only splits rows across CTAs.
        y = torch.bmm(x[..., :k].transpose(0, 1), w.view(h, r, k).transpose(1, 2))
        y = y.transpose(0, 1).reshape(t, rows)
        return y if gate is None else head_gate_mul(y, gate, h, r)
    if block_k is None:
        block_k = min(k, 512)
    if block_n is None:
        block_n = 16 if k <= 128 else 4
    y = torch.empty((t, rows), dtype=x.dtype, device=x.device)
    _head_gemv_kernel[(rows // block_n,)](
        x,
        w,
        gate if gate is not None else x,
        y,
        x.stride(0),
        x.stride(1),
        gate.stride(0) if gate is not None else 0,
        T=t,
        R=r,
        K=k,
        N=rows,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GATE=gate is not None,
        PDL=PDL,
        num_warps=num_warps,
        launch_pdl=PDL,
    )
    return y
