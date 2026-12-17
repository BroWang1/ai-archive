"""DSA indexer / sparse-MLA kernels for UTU-VL (Megatron DSA semantics).

Index scores are ``sum_h w[t, h] * relu(q[t, h] . k[s])`` accumulated in fp32.

* ``bf16``: q/k stay bf16, matching training exactly.
* ``fp8``: DeepSeek-V3.2 serving recipe -- Hadamard-rotate q and k (orthogonal,
  score preserving), quantize to e4m3 with one fp32 scale per 128-dim head, and
  fold the q scale into the head weights.  Prefill scores use DeepGEMM.

Decode-side kernels have static shapes so they can be captured in CUDA graphs.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_FAST_TOPK = 2048


@triton.jit
def _decode_logits_kernel(
    q_ptr, w_ptr, k_ptr, k_scale_ptr, req_to_token_ptr, req_idx_ptr, len_ptr, out_ptr,
    stride_qt, stride_qh, stride_wt, stride_r2t, stride_out,
    H: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr, IS_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    n_start = tl.program_id(1) * BLOCK_N
    length = tl.load(len_ptr + row)
    if n_start >= length:
        return
    offs_n = n_start + tl.arange(0, BLOCK_N)
    mask_n = offs_n < length
    req = tl.load(req_idx_ptr + row).to(tl.int64)
    slots = tl.load(req_to_token_ptr + req * stride_r2t + offs_n, mask=mask_n, other=0).to(tl.int64)
    offs_d = tl.arange(0, D)
    offs_h = tl.arange(0, H)
    k = tl.load(k_ptr + slots[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
    q = tl.load(q_ptr + row * stride_qt + offs_h[:, None] * stride_qh + offs_d[None, :])
    s = tl.maximum(tl.dot(q, tl.trans(k)), 0.0)
    w = tl.load(w_ptr + row * stride_wt + offs_h)
    logits = tl.sum(s * w[:, None], axis=0)
    if IS_FP8:
        logits *= tl.load(k_scale_ptr + slots, mask=mask_n, other=0.0)
    tl.store(out_ptr + row * stride_out + offs_n, logits, mask=mask_n)


@triton.jit
def _extend_logits_kernel(
    q_ptr, w_ptr, k_ptr, k_scale_ptr, slot_ptr, out_ptr,
    first_len, row_stride, n_rows, n_keys,
    stride_qt, stride_qh, stride_wt, stride_out,
    H: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    m_start = tl.program_id(0) * BLOCK_M
    n_start = tl.program_id(1) * BLOCK_N
    # Row r may attend keys [0, first_len + r * row_stride).
    if n_start >= first_len + (tl.minimum(m_start + BLOCK_M, n_rows) - 1) * row_stride:
        return
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < n_rows
    mask_n = offs_n < n_keys
    slots = tl.load(slot_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
    k_t = tl.trans(tl.load(k_ptr + slots[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0))
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for h in range(H):
        q = tl.load(
            q_ptr + offs_m[:, None] * stride_qt + h * stride_qh + offs_d[None, :],
            mask=mask_m[:, None], other=0.0,
        )
        w = tl.load(w_ptr + offs_m * stride_wt + h, mask=mask_m, other=0.0)
        acc += tl.maximum(tl.dot(q, k_t), 0.0) * w[:, None]
    if IS_FP8:
        acc *= tl.load(k_scale_ptr + slots, mask=mask_n, other=0.0)[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * stride_out + offs_n[None, :], acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _indexer_rope_kernel(
    q_ptr, q_out_ptr, k_ptr, k_out_ptr, loc_ptr, cos_sin_ptr, pos_ptr,
    stride_qt, stride_qh, stride_kt, stride_pos,
    H: tl.constexpr, D: tl.constexpr, RD: tl.constexpr, SEC_H: tl.constexpr, SEC_W: tl.constexpr,
    HAS_Q: tl.constexpr, HAS_LOC: tl.constexpr,
):
    # Same arithmetic as SGLang's _triton_mrope_forward_fused (interleaved, Neox),
    # applied after Megatron's [d0, d2, ..., d1, d3, ...] reorder of the rope dims.
    t = tl.program_id(0)
    half: tl.constexpr = RD // 2
    offs = tl.arange(0, half)
    offs_p = tl.arange(0, D - RD)
    h_mask = ((offs % 3) == 1) & (offs <= 3 * SEC_H)
    w_mask = ((offs % 3) == 2) & (offs <= 3 * SEC_W)
    t_mask = ~(h_mask | w_mask)
    t_cos = cos_sin_ptr + tl.load(pos_ptr + t) * RD
    h_cos = cos_sin_ptr + tl.load(pos_ptr + stride_pos + t) * RD
    w_cos = cos_sin_ptr + tl.load(pos_ptr + 2 * stride_pos + t) * RD
    cos = (
        tl.load(t_cos + offs, mask=t_mask, other=0)
        + tl.load(h_cos + offs, mask=h_mask, other=0)
        + tl.load(w_cos + offs, mask=w_mask, other=0)
    )
    sin = (
        tl.load(t_cos + half + offs, mask=t_mask, other=0)
        + tl.load(h_cos + half + offs, mask=h_mask, other=0)
        + tl.load(w_cos + half + offs, mask=w_mask, other=0)
    )

    k_row = k_ptr + t * stride_kt
    k1 = tl.load(k_row + 2 * offs).to(sin.dtype)
    k2 = tl.load(k_row + 2 * offs + 1).to(sin.dtype)
    if HAS_LOC:
        k_dst = k_out_ptr + tl.load(loc_ptr + t).to(tl.int64) * D
    else:
        k_dst = k_out_ptr + t.to(tl.int64) * D
    tl.store(k_dst + offs, k1 * cos - k2 * sin)
    tl.store(k_dst + half + offs, k2 * cos + k1 * sin)
    tl.store(k_dst + RD + offs_p, tl.load(k_row + RD + offs_p))

    if HAS_Q:
        offs_h = tl.arange(0, H)[:, None]
        q_row = q_ptr + t * stride_qt + offs_h * stride_qh
        q1 = tl.load(q_row + 2 * offs[None, :]).to(sin.dtype)
        q2 = tl.load(q_row + 2 * offs[None, :] + 1).to(sin.dtype)
        q_dst = q_out_ptr + t.to(tl.int64) * H * D + offs_h * D
        tl.store(q_dst + offs[None, :], q1 * cos[None, :] - q2 * sin[None, :])
        tl.store(q_dst + half + offs[None, :], q2 * cos[None, :] + q1 * sin[None, :])
        tl.store(q_dst + RD + offs_p[None, :], tl.load(q_row + RD + offs_p[None, :]))


def indexer_rope(q, k, positions, rotary, k_out, loc=None):
    """Megatron MLA RoPE on the leading ``rotary.rotary_dim`` dims of the indexer heads.

    ``rotary`` is SGLang's interleaved Neox MRotaryEmbedding and ``positions`` its
    [3, T] MRoPE positions.  Roped k [T, D] is written to ``k_out`` (rows ``loc``
    if given); roped q [T, H, D] is returned as a new tensor (None if q is None).
    """
    rotary._match_cos_sin_cache_dtype(k)
    tokens, dim = k.shape
    q_out = None
    if q is not None:
        heads = q.shape[1]
        q_out = torch.empty((tokens, heads, dim), dtype=q.dtype, device=q.device)
    if tokens == 0:
        return q_out
    _, sec_h, sec_w = rotary.mrope_section
    _indexer_rope_kernel[(tokens,)](
        q if q is not None else k, q_out if q is not None else k, k, k_out,
        loc if loc is not None else positions, rotary.cos_sin_cache, positions,
        q.stride(0) if q is not None else 0, q.stride(1) if q is not None else 0,
        k.stride(0), positions.stride(0),
        H=q.shape[1] if q is not None else 1, D=dim, RD=rotary.rotary_dim, SEC_H=sec_h, SEC_W=sec_w,
        HAS_Q=q is not None, HAS_LOC=loc is not None, num_warps=4,
    )
    return q_out


def decode_logits(q, weights, keys, key_scale, req_to_token, req_idx, lengths, width: int):
    """q [B, H, D], weights fp32 [B, H], keys [N, D] (bf16 or fp8) -> fp32 [B, width].

    Entries at or beyond ``lengths[b]`` are left unwritten.
    """
    batch, heads, dim = q.shape
    out = torch.empty((batch, width), dtype=torch.float32, device=q.device)
    is_fp8 = keys.dtype == torch.float8_e4m3fn
    block_n = 64
    _decode_logits_kernel[(batch, triton.cdiv(width, block_n))](
        q, weights, keys, key_scale if is_fp8 else keys, req_to_token, req_idx, lengths, out,
        q.stride(0), q.stride(1), weights.stride(0), req_to_token.stride(0), out.stride(0),
        H=heads, D=dim, BLOCK_N=block_n, IS_FP8=is_fp8, num_warps=4,
    )
    return out


def extend_logits(q, weights, keys, key_scale, slots, first_len: int, row_stride: int = 1):
    """Causal scores of one request chunk: q [R, H, D] rows at positions
    ``first_len - 1 + r * row_stride``; slots [S] map sequence index -> key row.
    -> fp32 [R, S]; entries past a row's length are left unwritten or arbitrary."""
    rows, heads, dim = q.shape
    n_keys = slots.shape[0]
    out = torch.empty((rows, n_keys), dtype=torch.float32, device=q.device)
    is_fp8 = keys.dtype == torch.float8_e4m3fn
    # Tuned on H200 for H=64, D=128.
    block_m, block_n = 64, 128
    _extend_logits_kernel[(triton.cdiv(rows, block_m), triton.cdiv(n_keys, block_n))](
        q, weights, keys, key_scale if is_fp8 else keys, slots, out,
        first_len, row_stride, rows, n_keys,
        q.stride(0), q.stride(1), weights.stride(0), out.stride(0),
        H=heads, D=dim, BLOCK_M=block_m, BLOCK_N=block_n, IS_FP8=is_fp8,
        num_warps=4, num_stages=2,
    )
    return out


def extend_logits_deepgemm(q_fp8, weights, keys_fp8, key_scale, lengths):
    """DeepGEMM fp8 scores for one request: q_fp8 [R, H, D], keys [S, D] -> fp32 [R, S]."""
    import deep_gemm

    starts = torch.zeros_like(lengths)
    return deep_gemm.fp8_mqa_logits(
        q_fp8, (keys_fp8, key_scale), weights, starts, lengths, clean_logits=False
    )


def quantize_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hadamard rotate + per-128 e4m3 quantization (DeepSeek-V3.2 indexer recipe).

    x [..., 128] bf16 -> (fp8 [..., 128], fp32 scale [...]).
    """
    from sglang.kernels.ops.attention.dsa.triton_kernel import act_quant
    from sglang.srt.layers.attention.dsa.dsa_indexer import rotate_activation

    x_fp8, scale = act_quant(rotate_activation(x.contiguous()).contiguous(), x.shape[-1], None)
    return x_fp8, scale.squeeze(-1)


def topk_indices(logits: torch.Tensor, lengths: torch.Tensor, topk: int) -> torch.Tensor:
    """Top-k over ``logits[b, :lengths[b]]`` -> int32 [B, topk] sequence indices, -1 padded.

    Rows with ``lengths <= topk`` select every key.
    """
    if topk == _FAST_TOPK:
        from sgl_kernel import fast_topk_v2

        return fast_topk_v2(logits, lengths, topk)
    width = logits.shape[1]
    valid = torch.arange(width, device=logits.device)[None, :] < lengths[:, None]
    masked = logits.masked_fill(~valid, float("-inf"))
    k = min(topk, width)
    vals, idx = masked.topk(k, dim=-1, sorted=False)
    idx = torch.where(vals > float("-inf"), idx, -1).to(torch.int32)
    if k < topk:
        idx = torch.nn.functional.pad(idx, (0, topk - k), value=-1)
    return idx


def indices_to_slots(idx: torch.Tensor, table: torch.Tensor, rows: Optional[torch.Tensor] = None):
    """Map sequence indices (-1 = invalid) to KV slots, packing valid slots first."""
    idx, _ = idx.sort(dim=-1, descending=True)
    safe = idx.clamp(min=0).long()
    slots = table[rows[:, None], safe] if rows is not None else table[safe]
    return torch.where(idx >= 0, slots.to(torch.int32), -1)


def sparse_mla(q_absorbed, q_pe, kv_buffer, slots, lengths, topk: int, scale: float, kv_lora_rank: int):
    """Absorbed MLA over the selected latents with FA3.

    q_absorbed [T, H, Dl], q_pe [T, H, Dr], kv_buffer [N, 1, Dl + Dr], slots int32
    [T, topk] (valid first), lengths [T] -> [T, H, Dl].  q only needs a unit last-dim stride.
    """
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

    if q_pe.stride(-1) != 1:
        q_pe = q_pe.contiguous()
    if q_absorbed.stride(-1) != 1:
        q_absorbed = q_absorbed.contiguous()
    tokens = q_absorbed.shape[0]
    cache_seqlens = lengths.clamp(max=topk).to(torch.int32)
    cu_seqlens_q = torch.arange(tokens + 1, dtype=torch.int32, device=q_absorbed.device)
    rope_dim = kv_buffer.shape[-1] - kv_lora_rank
    k_rope = kv_buffer[:, :, kv_lora_rank:].view(-1, 1, 1, rope_dim)
    c_kv = kv_buffer[:, :, :kv_lora_rank].view(-1, 1, 1, kv_lora_rank)
    return flash_attn_with_kvcache(
        q=q_pe,
        k_cache=k_rope,
        v_cache=c_kv,
        qv=q_absorbed,
        page_table=slots,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        softmax_scale=scale,
        causal=True,
        return_softmax_lse=False,
    )
