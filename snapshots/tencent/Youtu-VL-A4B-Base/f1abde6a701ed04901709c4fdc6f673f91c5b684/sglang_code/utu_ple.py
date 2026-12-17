"""Fused PLE extend path for text-only prefill (``UTU_OPT_PLE_FUSED``).

SGLang's ``Qwen4ExpPLELayer.forward`` runs the [T, hc*H] PLE block as about
ten torch passes (two grouped norms, gate, gate*value, a third norm, zero +
index_put + cat into a padded conv input, depthwise ``F.conv1d``, gather, SiLU,
add, where) and the decoder layer adds the result to the residual stream.
Here it is three kernels around the two projections:

  ``_ple_gate_kernel``   per token: grouped Gemma RMSNorm of key and query,
                         per-stream gate, ``norm_conv(gate * value)`` (the conv
                         input) and the fp32 gate
  ``_ple_conv_kernel``   dilated causal conv over each sequence (earlier rows of
                         the same sequence, else the incoming conv state), SiLU,
                         ``+ gate * value``, valid mask, ``+ hidden_states``
  ``_ple_state_kernel``  the last ``state_len`` conv inputs of each sequence
                         into the conv-state pool (next state and track slot)

The reference rounds to bf16 after the norms, the gate products, the conv and
SiLU, and the two adds; the kernels keep those rounding points.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ple_gate_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    wq_ptr,
    wk_ptr,
    wc_ptr,
    gvn_ptr,
    g_ptr,
    stride_q,
    stride_k,
    stride_v,
    stride_gvn,
    eps,
    inv_sqrt_h,
    HC: tl.constexpr,
    H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    v = tl.load(v_ptr + t * stride_v + offs).to(tl.float32)
    for c in tl.static_range(HC):
        q = tl.load(q_ptr + t * stride_q + c * H + offs).to(tl.float32)
        k = tl.load(k_ptr + t * stride_k + c * H + offs).to(tl.float32)
        wq = tl.load(wq_ptr + c * H + offs).to(tl.float32) + 1.0
        wk = tl.load(wk_ptr + c * H + offs).to(tl.float32) + 1.0
        qn = _bf16(q * tl.rsqrt(tl.sum(q * q, 0) / H + eps) * wq)
        kn = _bf16(k * tl.rsqrt(tl.sum(k * k, 0) / H + eps) * wk)
        gate = _bf16(_bf16(tl.sum(_bf16(kn * qn), 0)) * inv_sqrt_h)
        mag = tl.sqrt(tl.maximum(tl.abs(gate), 1e-6))
        signed = tl.where(gate > 0, mag, tl.where(gate < 0, -mag, 0.0))
        g = _bf16(tl.sigmoid(_bf16(signed)))
        gv = _bf16(g * v)
        wc = tl.load(wc_ptr + c * H + offs).to(tl.float32) + 1.0
        gvn = gv * tl.rsqrt(tl.sum(gv * gv, 0) / H + eps) * wc
        tl.store(gvn_ptr + t * stride_gvn + c * H + offs, gvn.to(tl.bfloat16))
        tl.store(g_ptr + t * HC + c, g)


@triton.jit
def _ple_conv_kernel(
    gvn_ptr,
    snap_ptr,
    w_ptr,
    h_ptr,
    v_ptr,
    g_ptr,
    out_ptr,
    req_ptr,
    off_ptr,
    valid_ptr,
    t_proc,
    t_phys,
    stride_gvn,
    stride_h,
    stride_v,
    stride_out,
    stride_snap_s,
    stride_snap_c,
    C: tl.constexpr,
    H: tl.constexpr,
    HC: tl.constexpr,
    KS: tl.constexpr,
    DIL: tl.constexpr,
    SL: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    rows = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    in_phys = rows < t_phys
    proc = rows < t_proc
    h = tl.load(h_ptr + rows[:, None] * stride_h + cols[None, :], mask=in_phys[:, None], other=0.0)
    req = tl.load(req_ptr + rows, mask=proc, other=0).to(tl.int64)
    off = tl.load(off_ptr + rows, mask=proc, other=0)
    valid = tl.load(valid_ptr + rows, mask=proc, other=0) != 0
    acc = tl.zeros((BT, BC), dtype=tl.float32)
    for kk in tl.static_range(KS):
        lag = (KS - 1 - kk) * DIL
        pos = off - lag
        in_seq = pos >= 0
        x_seq = tl.load(
            gvn_ptr + (rows - lag)[:, None] * stride_gvn + cols[None, :],
            mask=(proc & in_seq)[:, None],
            other=0.0,
        ).to(tl.float32)
        scol = SL + pos
        x_state = tl.load(
            snap_ptr + req[:, None] * stride_snap_s + cols[None, :] * stride_snap_c + scol[:, None],
            mask=(proc & (~in_seq) & (scol >= 0))[:, None],
            other=0.0,
        ).to(tl.float32)
        w = _bf16(tl.load(w_ptr + cols * KS + kk).to(tl.float32))
        acc += (x_seq + x_state) * w[None, :]
    acc = _bf16(acc)
    conv = _bf16(acc * tl.sigmoid(acc))
    gate = tl.load(g_ptr + rows[:, None] * HC + (cols // H)[None, :], mask=proc[:, None], other=0.0)
    vv = tl.load(v_ptr + rows[:, None] * stride_v + (cols % H)[None, :], mask=proc[:, None], other=0.0)
    ple = _bf16(_bf16(gate * vv.to(tl.float32)) + conv)
    ple = tl.where((proc & valid)[:, None], ple, 0.0)
    out = h.to(tl.float32) + ple
    tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :], out.to(tl.bfloat16), mask=in_phys[:, None])


@triton.jit
def _ple_state_kernel(
    gvn_ptr,
    snap_ptr,
    state_ptr,
    dst_ptr,
    end_ptr,
    start_ptr,
    stride_gvn,
    stride_snap_s,
    stride_snap_c,
    stride_state_s,
    stride_state_c,
    SL: tl.constexpr,
    BSL: tl.constexpr,
    BC: tl.constexpr,
):
    s = tl.program_id(0)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    j = tl.arange(0, BSL)
    dst = tl.load(dst_ptr + s).to(tl.int64)
    end = tl.load(end_ptr + s).to(tl.int64)
    start = tl.load(start_ptr + s).to(tl.int64)
    pos = end - SL + j
    jm = j < SL
    in_seq = pos >= 0
    x_seq = tl.load(
        gvn_ptr + (start + pos)[None, :] * stride_gvn + cols[:, None],
        mask=(jm & in_seq)[None, :],
        other=0.0,
    )
    x_state = tl.load(
        snap_ptr + s * stride_snap_s + cols[:, None] * stride_snap_c + (SL + pos)[None, :],
        mask=(jm & (~in_seq) & (SL + pos >= 0))[None, :],
        other=0.0,
    )
    val = x_seq.to(tl.float32) + x_state.to(tl.float32)
    tl.store(
        state_ptr + dst * stride_state_s + cols[:, None] * stride_state_c + j[None, :],
        val.to(state_ptr.dtype.element_ty),
        mask=jm[None, :],
    )


def _write_state(gvn, snap, conv_state, dst, ends, starts, state_len):
    seqs = dst.shape[0]
    channels = gvn.shape[1]
    block_c = 256
    _ple_state_kernel[(seqs, triton.cdiv(channels, block_c))](
        gvn,
        snap,
        conv_state,
        dst,
        ends,
        starts,
        gvn.stride(0),
        snap.stride(0),
        snap.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        SL=state_len,
        BSL=triton.next_power_of_2(state_len),
        BC=block_c,
        num_warps=4,
    )


def supported(layer, hidden_states: torch.Tensor, batch) -> bool:
    return (
        batch is not None
        and not batch.use_decode_fast_path
        and batch.mode.is_extend()
        and not batch.mode.is_target_verify()
        and batch.processed_tokens > 0
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.stride(-1) == 1
        and hidden_states.shape[1] == layer.hc_hidden_size
        and layer.hidden_size == triton.next_power_of_2(layer.hidden_size)
        and layer.conv1d.weight.shape == (layer.conv_channels, 1, layer.conv_kernel_size)
        and layer.conv_channels == layer.hc_hidden_size
        and layer.short_conv_state_len == (layer.conv_kernel_size - 1) * layer.short_conv_dilation
    )


def fused_residual(layer, hidden_states: torch.Tensor, forward_batch, batch) -> Optional[torch.Tensor]:
    """``hidden_states + layer(hidden_states, forward_batch, batch)``, or None
    when the batch needs the reference path."""
    if not supported(layer, hidden_states, batch):
        return None
    from sglang.srt.models import qwen4_exp

    if layer._prefetch_state is not None:
        embeddings = layer._consume_prefetched_embeddings(forward_batch)
    else:
        embeddings = layer.ple_embedding(batch, forward_batch)
    key, _ = layer.key_proj(embeddings)
    value, _ = layer.value_proj(embeddings)
    conv_state = qwen4_exp.get_req_to_token_pool().short_conv_layer_cache(layer.layer_id)
    track = qwen4_exp._ple_track_targets(forward_batch, batch)
    return ple_core(layer, hidden_states, key, value, conv_state, batch, track)


def ple_core(layer, hidden_states, key, value, conv_state, batch, track=None) -> torch.Tensor:
    """Everything after the key/value projections; updates ``conv_state``."""
    t_proc = batch.processed_tokens
    key = key.contiguous()
    value = value.contiguous()
    hc, hs, channels = layer.hc_count, layer.hidden_size, layer.conv_channels
    eps = float(layer.norm_key.eps)

    gvn = torch.empty((t_proc, channels), dtype=torch.bfloat16, device=hidden_states.device)
    gate = torch.empty((t_proc, hc), dtype=torch.float32, device=hidden_states.device)
    _ple_gate_kernel[(t_proc,)](
        hidden_states,
        key,
        value,
        layer.norm_query.weight,
        layer.norm_key.weight,
        layer.norm_conv.weight,
        gvn,
        gate,
        hidden_states.stride(0),
        key.stride(0),
        value.stride(0),
        gvn.stride(0),
        eps,
        1.0 / math.sqrt(hs),
        HC=hc,
        H=hs,
        num_warps=8,
    )

    snap = conv_state.index_select(0, batch.state_indices).to(torch.bfloat16)
    state_len = layer.short_conv_state_len

    out = torch.empty_like(hidden_states)
    t_phys = hidden_states.shape[0]
    block_t, block_c = 32, 128
    _ple_conv_kernel[(triton.cdiv(t_phys, block_t), triton.cdiv(channels, block_c))](
        gvn,
        snap,
        layer.conv1d.weight,
        hidden_states,
        value,
        gate,
        out,
        batch.req_indices,
        batch.token_offsets,
        batch.valid_tokens,
        t_proc,
        t_phys,
        gvn.stride(0),
        hidden_states.stride(0),
        value.stride(0),
        out.stride(0),
        snap.stride(0),
        snap.stride(1),
        C=channels,
        H=hs,
        HC=hc,
        KS=layer.conv_kernel_size,
        DIL=layer.short_conv_dilation,
        SL=state_len,
        BT=block_t,
        BC=block_c,
        num_warps=4,
    )

    lengths = batch.lengths
    starts = torch.cumsum(lengths, 0) - lengths
    _write_state(gvn, snap, conv_state, batch.state_indices, lengths, starts, state_len)
    if track is not None:
        track_indices, track_offsets = track
        _write_state(gvn, snap, conv_state, track_indices, track_offsets, starts, state_len)
    return out
