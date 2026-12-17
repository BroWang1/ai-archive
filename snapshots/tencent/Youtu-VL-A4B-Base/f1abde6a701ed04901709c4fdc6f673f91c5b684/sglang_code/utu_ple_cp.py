"""Sequence-parallel PLE for single-sequence SP prefill (``UTU_OPT_SP_EARLY``).

``utu_ple.ple_core`` on this rank's token shard.  The dilated causal conv reaches
``state_len`` rows back, so rank r continues from the last ``state_len`` conv inputs of rank
r-1 (rank 0: the cached conv state, as before), and the new cached state, the last
``state_len`` conv inputs of the sequence, is read by every rank from the rank(s) holding them
(the conv-state pool is replicated).  The conv inputs live in one symmetric buffer
``[state_len + local, C]`` whose head is this rank's halo; one barrier orders the exchange,
and the buffer is rewritten only in the next forward.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton

from .utu_ple import _ple_conv_kernel, _ple_gate_kernel


class _Buffers:
    """Sized for shards of up to ``cap`` rows; a ``local``-row shard uses the leading
    ``[SL + local, C]`` of every rank's buffer."""

    def __init__(self, group, cap: int, C: int, SL: int, device):
        import torch.distributed._symmetric_memory as symm_mem

        self.world, self.rank = group.world_size, group.rank_in_group
        self.cap, self.key = cap, (C, SL)
        numel = (SL + cap) * C
        group_name = group.device_group.group_name
        symm_mem.enable_symm_mem_for_group(group_name)
        self.buf = symm_mem.empty(numel, dtype=torch.bfloat16, device=device)
        self.handle = symm_mem.rendezvous(self.buf, group_name)
        self.peer = [
            self.buf if p == self.rank else self.handle.get_buffer(p, (numel,), torch.bfloat16)
            for p in range(self.world)
        ]
        self.meta = {}

    def barrier(self) -> None:
        self.handle.barrier(channel=0)

    def seq_meta(self, tokens: int, local: int, per: int, t: int):
        """Per-rank conv-input views, and per row of this shard (one sequence) the request
        index / in-chunk offset / valid flag."""
        m = self.meta.get((tokens, local))
        if m is None:
            if len(self.meta) >= 64:
                self.meta.clear()
            C, SL = self.key
            dev = self.buf.device
            gvn = [p[: (SL + local) * C].view(SL + local, C) for p in self.peer]
            i = torch.arange(local, dtype=torch.int32, device=dev)
            m = self.meta[(tokens, local)] = (gvn, torch.zeros(local, dtype=torch.int32, device=dev),
                                              i + self.rank * per, (i < t).to(torch.int8))
        return m


_bufs: Optional[_Buffers] = None


def _buffers(group, local, C, SL, device) -> _Buffers:
    """Cached; grows (collectively) when a shard exceeds the capacity."""
    global _bufs
    if _bufs is None or _bufs.key != (C, SL) or _bufs.cap < local:
        _bufs = None
        _bufs = _Buffers(group, local, C, SL, device)
    return _bufs


def core(layer, group, tokens: int, hidden_states, key, value, conv_state, slot) -> torch.Tensor:
    """``hidden_states + PLE`` for this rank's shard.

    hidden_states [local, hc*H] residual stream shard, key [local, C] / value [local, H] the
    projections of its rows, conv_state the replicated pool, slot [1] the sequence's row.
    Rank r's real rows are tokens [r * per, ...) at the front of its shard (utu_sp layout).
    Updates ``conv_state``; pad rows pass through unchanged."""
    world, rank = group.world_size, group.rank_in_group
    local = hidden_states.shape[0]
    per = -(-tokens // world)
    t = min(per, tokens - rank * per)
    hc, hs, C = layer.hc_count, layer.hidden_size, layer.conv_channels
    SL = layer.short_conv_state_len
    b = _buffers(group, local, C, SL, hidden_states.device)
    peers, req, off, valid = b.seq_meta(tokens, local, per, t)
    gvn = peers[rank][SL:]
    key = key.contiguous()
    value = value.contiguous()

    gate = torch.empty((t, hc), dtype=torch.float32, device=hidden_states.device)
    _ple_gate_kernel[(t,)](
        hidden_states, key, value, layer.norm_query.weight, layer.norm_key.weight, layer.norm_conv.weight,
        gvn, gate, hidden_states.stride(0), key.stride(0), value.stride(0), gvn.stride(0),
        float(layer.norm_key.eps), 1.0 / math.sqrt(hs), HC=hc, H=hs, num_warps=8,
    )
    b.barrier()
    if rank > 0:
        peers[rank][:SL].copy_(peers[rank - 1][per:per + SL])

    slot = slot.long()
    snap = conv_state.index_select(0, slot).to(torch.bfloat16)
    out = torch.empty_like(hidden_states)
    block_t, block_c = 32, 128
    _ple_conv_kernel[(triton.cdiv(local, block_t), triton.cdiv(C, block_c))](
        gvn, snap, layer.conv1d.weight, hidden_states, value, gate, out, req, off, valid, t, local,
        gvn.stride(0), hidden_states.stride(0), value.stride(0), out.stride(0), snap.stride(0), snap.stride(1),
        C=C, H=hs, HC=hc, KS=layer.conv_kernel_size, DIL=layer.short_conv_dilation, SL=SL,
        BT=block_t, BC=block_c, num_warps=4,
    )

    parts = []
    for p in range(world):
        lo, hi = max(tokens - SL, p * per), min(tokens, (p + 1) * per)
        if lo < hi:
            parts.append(peers[p][SL + lo - p * per:SL + hi - p * per])
    last = parts[0] if len(parts) == 1 else torch.cat(parts)
    conv_state.index_copy_(0, slot, last.t().unsqueeze(0).to(conv_state.dtype))
    return out
