"""Per-head K / V of cached MLA prefix rows for the chunked-prefix MHA path.

SGLang materializes a prefix piece as: gather the latent rows from the KV pool
(``get_mla_kv_buffer``), ``kv_b_proj`` GEMM, then two strided copies that
assemble ``K = [k_nope | k_pe]``.  Here one kernel reads the gathered latent
rows straight from the pool as the GEMM A operand, writes each head's k_nope
next to the (head-shared) k_pe in K, and writes V, so the gathered latent,
the GEMM output and the copies never touch memory.

Pool row: ``[c_kv (RANK) | k_pe (ROPE)]``; ``kv_b_proj.weight`` rows per head:
``[k_nope (NOPE) | v (DV)]``.
"""

import torch
import triton
import triton.language as tl

BLOCK_M = 128
BLOCK_K = 64
NUM_WARPS = 8
NUM_STAGES = 3


@triton.jit
def _prefix_kv_kernel(
    kv_ptr,
    idx_ptr,
    w_ptr,
    k_ptr,
    v_ptr,
    n,
    KV_STRIDE: tl.constexpr,
    RANK: tl.constexpr,
    ROPE: tl.constexpr,
    NOPE: tl.constexpr,
    DV: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Column tiles of one row block are adjacent in launch order: the gathered
    # latent rows stay in L2 for all 2 * HEADS of them.
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    h = pid_n // 2
    is_v = pid_n % 2
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mr = rows < n
    rows64 = rows.to(tl.int64)
    src = tl.load(idx_ptr + rows, mask=mr, other=0).to(tl.int64)
    offs_n = tl.arange(0, NOPE)
    offs_k = tl.arange(0, BLOCK_K)
    w_rows = h * (NOPE + DV) + is_v * NOPE + offs_n
    acc = tl.zeros([BLOCK_M, NOPE], tl.float32)
    for k0 in range(0, RANK, BLOCK_K):
        a = tl.load(kv_ptr + src[:, None] * KV_STRIDE + (k0 + offs_k)[None, :], mask=mr[:, None], other=0.0)
        b = tl.load(w_ptr + w_rows[:, None] * RANK + (k0 + offs_k)[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    out = acc.to(k_ptr.dtype.element_ty)
    if is_v == 1:
        tl.store(v_ptr + rows64[:, None] * (HEADS * DV) + h * DV + offs_n[None, :], out, mask=mr[:, None])
    else:
        k_row = k_ptr + rows64[:, None] * (HEADS * (NOPE + ROPE)) + h * (NOPE + ROPE)
        tl.store(k_row + offs_n[None, :], out, mask=mr[:, None])
        offs_r = tl.arange(0, ROPE)
        pe = tl.load(kv_ptr + src[:, None] * KV_STRIDE + RANK + offs_r[None, :], mask=mr[:, None], other=0.0)
        tl.store(k_row + NOPE + offs_r[None, :], pe, mask=mr[:, None])


def supported(kv_buffer, weight, heads, rank, rope, nope, dv) -> bool:
    return (
        kv_buffer.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and kv_buffer.shape[-1] == rank + rope
        and kv_buffer.stride(0) == rank + rope
        and weight.is_contiguous()
        and tuple(weight.shape) == (heads * (nope + dv), rank)
        and nope == dv
        and rank % BLOCK_K == 0
        and triton.next_power_of_2(nope) == nope
        and triton.next_power_of_2(rope) == rope
    )


def prefix_kv(kv_buffer, indices, weight, heads, rank, rope, nope, dv):
    """K [n, heads, nope + rope], V [n, heads, dv] of the pool rows ``indices``."""
    n = indices.shape[0]
    k = torch.empty((n, heads, nope + rope), dtype=kv_buffer.dtype, device=kv_buffer.device)
    v = torch.empty((n, heads, dv), dtype=kv_buffer.dtype, device=kv_buffer.device)
    if n == 0:
        return k, v
    _prefix_kv_kernel[(2 * heads, triton.cdiv(n, BLOCK_M))](
        kv_buffer,
        indices,
        weight,
        k,
        v,
        n,
        KV_STRIDE=rank + rope,
        RANK=rank,
        ROPE=rope,
        NOPE=nope,
        DV=dv,
        HEADS=heads,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    return k, v
