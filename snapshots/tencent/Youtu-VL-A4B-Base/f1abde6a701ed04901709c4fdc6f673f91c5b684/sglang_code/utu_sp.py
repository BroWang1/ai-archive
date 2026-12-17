# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel GR residual stream for long prefills (``UTU_OPT_SP``).

With plain TP every rank runs the GR mix / combine (``hc * hidden`` wide
residual) on all tokens.  In SP mode each rank keeps one contiguous token
shard of the residual stream: block inputs are all-gathered before attention
/ MoE, and the row-parallel partial sums are reduce-scattered instead of
all-reduced, so the communication volume is unchanged while the GR work is
divided by the TP size.

Token rows are padded to a multiple of the TP size; the pad rows of the last
shard carry zeros / garbage that is sliced away after every all-gather.
State is per forward and host-side: ``start`` at the first sharded layer,
``finish`` after the final gather (or on any exception path).

Bucketed forwards (``start(..., bucket=B)``, a prefill graph length B >= tokens) keep
shards of ``B / world`` rows so the captured graph of B serves any shorter chunk: rank r
holds real rows ``[r * per, r * per + rows_r)`` (``per = ceil(tokens / world)``) at the
front of its shard and a pad tail behind them.  ``gather`` then returns the padded
``[B, ...]`` layout; the batch-dependent eager cores move between it and the ``[tokens,
...]`` rows with ``compact`` / ``expand``.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from . import utu_opt

MIN_TOKENS = int(os.environ.get("UTU_OPT_SP_MIN_TOKENS", "12288"))
# Single-sequence forwards that run SP from layer 0 (UTU_OPT_SP_EARLY) have no attention
# collectives left, so SP (and its prefill graph, padded to the next captured length) pays
# off from short chunks.  The last shard holds >= tokens / world - 7 real rows and needs
# >= 9 (PLE conv halo), so keep this >= 128.
MIN_TOKENS_EARLY = max(128, int(os.environ.get("UTU_OPT_SP_MIN_TOKENS_EARLY", "256")))
CE_SPLITS = int(os.environ.get("UTU_OPT_SP_CE_SPLITS", "2"))
CE_MAX_TOKENS = int(os.environ.get("UTU_OPT_SP_CE_MAX_TOKENS", "32768"))
CARVEOUT = int(os.environ.get("UTU_OPT_SP_CARVEOUT", "8"))
CE_STREAMS = int(os.environ.get("UTU_OPT_SP_CE_STREAMS", "1"))
# Slot boundaries of the SM-free MoE groups (slot 0 = own shard, then arrival order).
SMFREE_GROUPS = os.environ.get("UTU_OPT_SP_SMFREE_GROUPS", "1,4")


class _State:
    __slots__ = ("group", "world", "rank", "tokens", "per", "rows", "local", "padded", "kda_cp", "bucketed")

    def __init__(self, group, tokens: int, kda_cp: bool = False, bucket: Optional[int] = None):
        self.group = group
        self.world = group.world_size
        self.rank = group.rank_in_group
        self.tokens = tokens
        self.per = -(-tokens // self.world)
        self.rows = max(0, min(self.per, tokens - self.rank * self.per))
        self.bucketed = bucket is not None
        self.local = bucket // self.world if self.bucketed else self.per
        assert self.local >= self.per and (not self.bucketed or self.local * self.world == bucket)
        self.padded = self.local * self.world
        self.kda_cp = kda_cp


_state: Optional[_State] = None
# Real rows of this rank's shard, on the device for code inside the prefill graphs.
_rows_dev: Optional[torch.Tensor] = None


def eligible(num_tokens: int, forward_batch) -> bool:
    floor = min(MIN_TOKENS, MIN_TOKENS_EARLY) if utu_opt.SP_EARLY else MIN_TOKENS
    if not utu_opt.SP or num_tokens < floor:
        return False
    mode = forward_batch.forward_mode
    if not mode.is_extend() or mode.is_target_verify():
        return False
    from sglang.srt.distributed.parallel_state import get_tp_group

    if get_tp_group().world_size == 1:
        return False
    if num_tokens >= MIN_TOKENS:
        return True
    from . import utu_kda_cp

    return utu_kda_cp.eligible(forward_batch)


def active() -> bool:
    return _state is not None


def group():
    """The SP (= TP) GroupCoordinator; only while active."""
    return _state.group


def tokens() -> int:
    return _state.tokens


def kda_cp() -> bool:
    """KDA layers run context-parallel on the shard (utu_kda_cp); only while active."""
    return _state.kda_cp


def per_rank() -> int:
    """Real-row stride between shards: rank r's rows start at token ``r * per_rank()``."""
    return _state.per


def rows() -> int:
    """Real rows of this rank's shard."""
    return _state.rows


def bucketed() -> bool:
    """The forward runs as a prefill graph length (batch-dependent values only on the device)."""
    return _state.bucketed


def rows_dev() -> Optional[torch.Tensor]:
    """[1] int32 real-row count of this shard on the device (bucketed forwards), else None."""
    return _rows_dev if _state.bucketed else None


def shard(x: torch.Tensor) -> torch.Tensor:
    """This rank's rows of a replicated [tokens, ...] tensor (zero-padded); only while active."""
    return _shard_rows(x)


def _shard_rows(x: torch.Tensor) -> torch.Tensor:
    s = _state
    lo = s.rank * s.per
    if s.rows == s.local:
        return x[lo:lo + s.rows]
    out = x.new_zeros((s.local,) + tuple(x.shape[1:]))
    if s.rows:
        out[: s.rows].copy_(x[lo:lo + s.rows])
    return out


def compact(x: torch.Tensor) -> torch.Tensor:
    """[padded, ...] gathered rows -> the [tokens, ...] real rows (no-op unless bucketed)."""
    s = _state
    if not s.bucketed or x.shape[0] == s.tokens:
        return x
    return x.view((s.world, s.local) + tuple(x.shape[1:]))[:, : s.per].flatten(0, 1)[: s.tokens]


def expand(x: torch.Tensor) -> torch.Tensor:
    """Inverse of ``compact``: [tokens, ...] -> [padded, ...] with zero pad rows."""
    s = _state
    if not s.bucketed or x.shape[0] == s.padded:
        return x
    rest = tuple(x.shape[1:])
    out = x.new_zeros((s.world, s.local) + rest)
    full = s.world * s.per
    if full != s.tokens:
        x = torch.cat([x, x.new_zeros((full - s.tokens,) + rest)])
    out[:, : s.per].copy_(x.view((s.world, s.per) + rest))
    return out.flatten(0, 1)


def start(hidden_states, num_tokens: int, kda_cp: bool = False, bucket: Optional[int] = None):
    """Enter SP mode; returns this rank's shard of the replicated residual stream.
    ``bucket``: run as a ``bucket``-row chunk (see the module docstring)."""
    global _state, _rows_dev
    from sglang.srt.distributed.parallel_state import get_moe_ep_group, get_tp_group

    from . import utu_gr

    group = get_tp_group()
    ep = get_moe_ep_group()
    if ep.world_size > 1 and (ep.world_size != group.world_size or ep.rank_in_group != group.rank_in_group):
        raise RuntimeError("UTU SP needs the MoE EP group to match the TP group.")
    _state = _State(group, num_tokens, kda_cp, bucket)
    if _state.bucketed:
        if _rows_dev is None:
            _rows_dev = torch.zeros(1, dtype=torch.int32, device=torch.cuda.current_device())
        _rows_dev.fill_(_state.rows)
    if isinstance(hidden_states, utu_gr.PendingGR):
        p = hidden_states
        return utu_gr.PendingGR(
            _shard_rows(p.block_output),
            _shard_rows(p.residual),
            _shard_rows(p.inject_logits) if p.inject_logits is not None else None,
            p.hc,
            p.hs,
        )
    return _shard_rows(hidden_states)


def finish() -> None:
    global _state
    _state = None


def gather(x: torch.Tensor) -> torch.Tensor:
    """[local, H] shard -> [tokens, H] on every rank ([padded, H] when bucketed)."""
    s = _state
    out = torch.empty((s.padded,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
    s.group.all_gather_into_tensor(out, x.contiguous())
    return out if s.bucketed else out[: s.tokens]


def all_to_all(x: torch.Tensor) -> torch.Tensor:
    """Gathered rows with rank-sharded columns [tokens | padded, C] -> [world, local, C]:
    block s holds rank s's columns of this rank's shard rows."""
    s = _state
    if x.shape[0] != s.padded:
        padded = x.new_empty((s.padded,) + tuple(x.shape[1:]))
        padded[: x.shape[0]].copy_(x)
        padded[x.shape[0] :].zero_()
        x = padded
    elif not x.is_contiguous():
        x = x.contiguous()
    out = x.new_empty((s.world, s.local) + tuple(x.shape[1:]))
    s.group.all_to_all_single(out, x)
    return out


def reduce(x: torch.Tensor) -> torch.Tensor:
    """Row-parallel partial sums [tokens, H] -> reduced local shard [local, H]."""
    s = _state
    if x.shape[0] != s.padded:
        padded = x.new_empty((s.padded,) + tuple(x.shape[1:]))
        padded[: x.shape[0]].copy_(x)
        padded[x.shape[0] :].zero_()
        x = padded
    elif not x.is_contiguous():
        x = x.contiguous()
    out = x.new_empty((s.local,) + tuple(x.shape[1:]))
    s.group.reduce_scatter_tensor(out, x)
    return out


_comm_stream: Optional[torch.cuda.Stream] = None


def _get_comm_stream(device) -> torch.cuda.Stream:
    global _comm_stream
    if _comm_stream is None:
        # High priority so the collective's CTAs are not queued behind MoE
        # blocks (a late rank stalls every peer inside the collective).
        _comm_stream = torch.cuda.Stream(device=device, priority=-1)
    return _comm_stream


class _CEBuffers:
    """Per-micro-batch symmetric-memory staging for the copy-engine collectives.

    ``ag[i]`` holds this rank's i-th shard part, ``rs[i]`` the i-th partial sums;
    peers read them with cudaMemcpyAsync (copy engines) through ``*_peer`` views.
    No buffer needs a trailing barrier: a peer passes its next barrier on the comm
    stream only after its pulls of the previous buffer finished, and every reuse of
    a buffer here is ordered after such a barrier.
    """

    def __init__(self, s: _State, hidden: int, dtype: torch.dtype, device):
        import torch.distributed._symmetric_memory as symm_mem

        name = s.group.device_group.group_name
        symm_mem.enable_symm_mem_for_group(name)
        self.key = (hidden, dtype)
        part_cap = _ce_part_cap(s.world)
        self.ag, self.rs, self.ag_peer, self.rs_peer = [], [], [], []
        self.handle = None
        for _ in range(CE_SPLITS):
            for rows, bufs, peers in ((part_cap, self.ag, self.ag_peer),
                                      (s.world * part_cap, self.rs, self.rs_peer)):
                t = symm_mem.empty(rows, hidden, dtype=dtype, device=device)
                h = symm_mem.rendezvous(t, name)
                if self.handle is None:
                    self.handle = h
                bufs.append(t)
                peers.append([t if p == s.rank else h.get_buffer(p, (rows, hidden), dtype)
                              for p in range(s.world)])

    def barrier(self) -> None:
        self.handle.barrier(channel=0)


_ce: Optional[_CEBuffers] = None
_copy_streams: list = []


def _pull(comm: torch.cuda.Stream, pairs) -> None:
    """``dst.copy_(src)`` for every pair, spread over CE_STREAMS streams forked from ``comm``."""
    if CE_STREAMS <= 1:
        for dst, src in pairs:
            dst.copy_(src)
        return
    while len(_copy_streams) < CE_STREAMS:
        _copy_streams.append(torch.cuda.Stream(device=comm.device, priority=-1))
    streams = _copy_streams[:CE_STREAMS]
    for st in streams:
        st.wait_stream(comm)
    for k, (dst, src) in enumerate(pairs):
        with torch.cuda.stream(streams[k % CE_STREAMS]):
            dst.copy_(src)
    for st in streams:
        comm.wait_stream(st)


def _ce_part_cap(world: int) -> int:
    return -(-(-(-CE_MAX_TOKENS // world)) // CE_SPLITS)


def _ce_buffers(x: torch.Tensor) -> Optional[_CEBuffers]:
    global _ce
    s = _state
    if s.local < CE_SPLITS or -(-s.local // CE_SPLITS) > _ce_part_cap(s.world):
        return None
    if _ce is None:
        _ce = _CEBuffers(s, x.shape[1], x.dtype, x.device)
    if _ce.key != (x.shape[1], x.dtype):
        return None
    return _ce


def _moe_overlapped_ce(x: torch.Tensor, partial_fn, b: _CEBuffers) -> torch.Tensor:
    s = _state
    world, rank = s.world, s.rank
    comm = _get_comm_stream(x.device)
    compute = torch.cuda.current_stream()
    x = x.contiguous()
    base, extra = divmod(s.local, CE_SPLITS)
    sizes = [base + (i < extra) for i in range(CE_SPLITS)]
    parts = x.split(sizes)
    out = x.new_empty(x.shape)
    outs = out.split(sizes)
    hidden = x.shape[1]
    gathered = [x.new_empty((world * h, hidden)) for h in sizes]
    pulled = [x.new_empty((world, h, hidden)) for h in sizes]

    comm.wait_stream(compute)
    ready = []
    with torch.cuda.stream(comm):
        for i, (p, g, h) in enumerate(zip(parts, gathered, sizes)):
            b.ag[i][:h].copy_(p)
            b.barrier()
            _pull(comm, [(g[q * h:(q + 1) * h], p if q == rank else b.ag_peer[i][q][:h])
                         for q in range(world)])
            ev = torch.cuda.Event()
            ev.record(comm)
            ready.append(ev)
    prev_carveout = torch._C._get_sm_carveout_experimental()
    if CARVEOUT:
        torch._C._set_sm_carveout_experimental(CARVEOUT)
    try:
        for i, (g, ev, o, t, h) in enumerate(zip(gathered, ready, outs, pulled, sizes)):
            compute.wait_event(ev)
            b.rs[i][: world * h].copy_(partial_fn(g))
            comm.wait_stream(compute)
            with torch.cuda.stream(comm):
                b.barrier()
                _pull(comm, [(t[q], b.rs_peer[i][q][rank * h:(rank + 1) * h]) for q in range(world)])
                torch.sum(t, dim=0, out=o)
    finally:
        if CARVEOUT:
            torch._C._set_sm_carveout_experimental(prev_carveout)
    compute.wait_stream(comm)
    del gathered, pulled, parts
    return out


def _smfree_groups(world: int):
    cuts = sorted({int(c) for c in SMFREE_GROUPS.split(",") if c.strip() and 0 < int(c) < world})
    bounds = [0] + cuts + [world]
    return list(zip(bounds[:-1], bounds[1:]))


def _moe_smfree(x: torch.Tensor, partial_fn) -> torch.Tensor:
    """MoE sub-layer with copy-engine all-gather / reduce-scatter (``UTU_OPT_SP_SMFREE``).

    Every rank pushes its shard to all peers (arrival layout: slot k holds rank
    ``rank - k``, own shard in slot 0).  The MoE runs on slot groups in arrival
    order, each waiting only for its own sources; a group's output rows go
    straight back to their source ranks, which sum the ``world`` contributions
    (fp32 accumulation, one rounding).
    """
    from . import utu_smfree

    s = _state
    world, rank, L = s.world, s.rank, s.local
    x = x.contiguous()
    hidden = x.shape[1]
    name = s.group.device_group.group_name
    ag = utu_smfree.get_exchange("moe_ag", world * L, hidden, x.dtype, name, world, rank, x.device)
    rs = utu_smfree.get_exchange("moe_rs", world * L, hidden, x.dtype, name, world, rank, x.device)
    compute = torch.cuda.current_stream()
    gathered = ag.all_gather(x, arrival_order=True)
    rs.begin()
    partials = []
    for k0, k1 in _smfree_groups(world):
        srcs = [ag.source_of_slot(k) for k in range(k0, k1)]
        ag.wait([q for q in srcs if q != rank])
        y = partial_fn(gathered[k0 * L:k1 * L]).contiguous()
        partials.append(y)
        rs.send(srcs, [y[i * L:(i + 1) * L] for i in range(k1 - k0)], [rank * L] * (k1 - k0))
    rs.wait(range(world))
    out = torch.sum(rs.buf[: world * L].view(world, L, hidden), dim=0)
    # The comm stream still reads the partials and the input shard.
    compute.wait_stream(rs.comm)
    del partials
    return out


def moe_overlapped(x: torch.Tensor, partial_fn) -> torch.Tensor:
    """``reduce(partial_fn(gather(x)))`` as two token micro-batches.

    Every rank splits its shard in two; micro-batch ``i`` is the all-gather of
    all ranks' ``i``-th halves (row order does not matter to a token-wise
    MoE), and its reduce-scatter returns each rank's own half.  The second
    all-gather and the first reduce-scatter run on a comm stream while the
    MoE of the other micro-batch computes.  Pad rows go through the MoE like
    any other row and stay in the pad.
    """
    s = _state
    if s.local < 2:
        return reduce(partial_fn(gather(x)))
    if utu_opt.SP_SMFREE:
        return _moe_smfree(x, partial_fn)
    if utu_opt.SP_CE:
        b = _ce_buffers(x)
        if b is not None:
            return _moe_overlapped_ce(x, partial_fn, b)
    comm = _get_comm_stream(x.device)
    compute = torch.cuda.current_stream()
    x = x.contiguous()
    half = s.local // 2
    parts = (x[:half], x[half:])
    out = x.new_empty(x.shape)
    outs = (out[:half], out[half:])
    gathered = [x.new_empty((s.world * p.shape[0],) + tuple(x.shape[1:])) for p in parts]

    comm.wait_stream(compute)
    ready = []
    with torch.cuda.stream(comm):
        for p, g in zip(parts, gathered):
            s.group.all_gather_into_tensor(g, p)
            ev = torch.cuda.Event()
            ev.record(comm)
            ready.append(ev)
    # Every buffer the comm stream touches is allocated on the compute stream
    # and stays referenced until the compute stream has waited on the comm
    # stream, so no record_stream is needed (it would hold the blocks past
    # this layer and push the allocator into synchronous frees).
    partials = []
    for g, ev, o in zip(gathered, ready, outs):
        compute.wait_event(ev)
        y = partial_fn(g).contiguous()
        partials.append(y)
        comm.wait_stream(compute)
        with torch.cuda.stream(comm):
            s.group.reduce_scatter_tensor(o, y)
    compute.wait_stream(comm)
    del partials, gathered, parts
    return out
