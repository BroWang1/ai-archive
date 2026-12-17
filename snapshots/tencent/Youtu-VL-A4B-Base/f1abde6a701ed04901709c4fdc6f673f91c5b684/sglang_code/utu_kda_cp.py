"""Context-parallel KDA for single-sequence SP prefill (``UTU_OPT_KDA_CP``).

In SP mode every rank holds one contiguous token shard of the residual stream.  The
head-parallel KDA layer all-gathers the shard (64 MB at 16K tokens), runs its 4 heads on
all tokens, and reduce-scatters the out_proj partial sums (another 64 MB).  Here each rank
runs all heads on its own shard instead (full projection weights, ``prepare_cp`` on the
layer), and only the recurrent state crosses ranks:

  conv halo   rank r's causal conv starts from the last ``W-1`` pre-conv rows of rank r-1
              (rank 0: the cached conv state, gathered from the head-sharded pool); the new
              cached state is rank ``world-1``'s tail, each rank stores its channels
  state scan  utu_kda_scan's segment-affine form with the segments spread over ranks: the
              affine pass stores the map (E, P) of every (segment, head) on the rank that
              owns the head in the TP layout (its state pool slice), the owner chains all
              ``world * NSEG`` segments of its heads in fp32 starting from the cached state,
              writes the final state to its pool and every segment's start state back to the
              segment's rank, which then recomputes h / v_new from it (apply pass)

Three symmetric-memory barriers per layer order the exchanges; every buffer is rewritten
only after the barrier that follows its last remote read.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from . import utu_kda_prep, utu_kda_scan, utu_opt

BT = 64


@triton.jit(do_not_specialize=["rank", "NSEG_ALL"])
def _cp_combine_kernel(
    aff,
    init,
    delta_ptr,
    state,
    state_idx,
    stride_state,
    rank,
    NSEG_ALL,
    NSEG: tl.constexpr,
    H: tl.constexpr,
    H_OWN: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    PREC: tl.constexpr,
):
    # utu_kda_scan._seg_combine_kernel over the received maps aff[(src * NSEG + s), H_OWN]
    # (global segment order); start states go to rank src's init[s, rank * H_OWN + i_h].
    i_v, i_h = tl.program_id(0), tl.program_id(1)
    hg = rank * H_OWN + i_h
    rows = i_v * BV + tl.arange(0, BV)
    c = tl.arange(0, 64)
    idx = tl.load(state_idx).to(tl.int64)
    m = (rows[:, None] < V) & (idx >= 0)
    p_s = state + tl.maximum(idx, 0) * stride_state + i_h * V * K + rows[:, None] * K + c[None, :]
    s1 = tl.load(p_s, mask=m, other=0.0).to(tl.float32)
    s2 = tl.load(p_s + 64, mask=m, other=0.0).to(tl.float32)
    o_s = rows[:, None] * K + c[None, :]
    o_p = (V + c)[:, None] * K + c[None, :]
    for j in range(NSEG_ALL):
        d = tl.multiple_of(tl.load(delta_ptr + j // NSEG), 16)
        p_i = init + d + (((j % NSEG) * H + hg) * V * K).to(tl.int64) + o_s
        tl.store(p_i, s1)
        tl.store(p_i + 64, s2)
        pa = aff + ((j * H_OWN + i_h) * (V + K) * K).to(tl.int64)
        p11 = tl.load(pa + o_p)
        p12 = tl.load(pa + o_p + 64)
        p21 = tl.load(pa + o_p + 64 * K)
        p22 = tl.load(pa + o_p + 64 * K + 64)
        n1 = tl.load(pa + o_s) + tl.dot(s1, p11, input_precision=PREC) + tl.dot(s2, p21, input_precision=PREC)
        n2 = tl.load(pa + o_s + 64) + tl.dot(s1, p12, input_precision=PREC) + tl.dot(s2, p22, input_precision=PREC)
        s1 = n1
        s2 = n2
    tl.store(p_s, s1.to(state.dtype.element_ty), mask=m)
    tl.store(p_s + 64, s2.to(state.dtype.element_ty), mask=m)


@triton.jit
def _halo_send_kernel(
    x, s_x, idx, tail, pool, s_p0, s_p1, s_p2, slot, cs_root, rank,
    D: tl.constexpr, SEC: tl.constexpr, OWN: tl.constexpr, BLOCK: tl.constexpr,
):
    # Before the halo barrier: pre-conv rows idx -> this rank's tail; this rank's channels of
    # the cached conv state (pool row slot, [W-1, 3 * OWN]) -> rank 0's cs columns.
    i, c = tl.program_id(0), tl.program_id(1)
    o = c * BLOCK + tl.arange(0, BLOCK)
    m = o < D
    r = tl.load(idx + i)
    tl.store(tail + i * D + o, tl.load(x + r * s_x + o, mask=m), mask=m)
    mo = o < 3 * OWN
    v = tl.load(pool + tl.load(slot) * s_p0 + i * s_p1 + o * s_p2, mask=mo)
    tl.store(cs_root + i * D + (o // OWN) * SEC + rank * OWN + o % OWN, v.to(cs_root.dtype.element_ty), mask=mo)


@triton.jit
def _halo_recv_kernel(
    src, prefix, prev, last, pool, s_p0, s_p1, s_p2, slot, rank,
    D: tl.constexpr, SEC: tl.constexpr, OWN: tl.constexpr, BLOCK: tl.constexpr, FIRST: tl.constexpr,
):
    # After the halo barrier: prev = rank r-1's tail (rank 0: the gathered cached state, or 0
    # without a prefix); this rank's channels of rank world-1's tail -> pool row slot.  The
    # peer rows are reread every layer at the same addresses: .cv so no cached copy is used.
    i, c = tl.program_id(0), tl.program_id(1)
    o = c * BLOCK + tl.arange(0, BLOCK)
    m = o < D
    v = tl.load(src + i * D + o, mask=m, cache_modifier=".cv")
    if FIRST:
        v = tl.where(tl.load(prefix) != 0, v, 0.0)
    tl.store(prev + i * D + o, v.to(prev.dtype.element_ty), mask=m)
    mo = o < 3 * OWN
    w = tl.load(last + i * D + (o // OWN) * SEC + rank * OWN + o % OWN, mask=mo, cache_modifier=".cv")
    tl.store(pool + tl.load(slot) * s_p0 + i * s_p1 + o * s_p2, w.to(pool.dtype.element_ty), mask=mo)


_HALO_BLOCK = 1024


def _layout(local: int):
    """(segment length, segments per rank) of a ``local``-row shard; nseg grows with local."""
    seg = min(utu_kda_scan.SEG_T, triton.cdiv(local, BT) * BT)
    return seg, triton.cdiv(local, seg)


class _Buffers:
    """One symmetric allocation per device, sized for shards of up to ``cap`` rows: received
    affine maps, segment start states, the conv halo tail and rank 0's gathered conv state."""

    def __init__(self, group, cap: int, H: int, K: int, V: int, D: int, W1: int, dtype, cs_dtype, device):
        import torch.distributed._symmetric_memory as symm_mem

        self.world, self.rank = group.world_size, group.rank_in_group
        self.H, self.h_own, self.D, self.W1 = H, H // self.world, D, W1
        self.cap = cap
        nseg = _layout(cap)[1]
        self.key = (H, K, V, D, W1, dtype, cs_dtype)
        parts, off = {}, 0
        for name, numel, dt in (
            ("aff", self.world * nseg * self.h_own * (V + K) * K, torch.float32),
            ("init", nseg * H * V * K, torch.float32),
            ("tail", W1 * D, dtype),
            ("cs", W1 * D, cs_dtype),
        ):
            parts[name] = (off, numel, dt)
            off += -(-numel * dt.itemsize // 4096) * 4096
        group_name = group.device_group.group_name
        symm_mem.enable_symm_mem_for_group(group_name)
        self.buf = symm_mem.empty(off, dtype=torch.uint8, device=device)
        self.handle = symm_mem.rendezvous(self.buf, group_name)
        ptrs = list(self.handle.buffer_ptrs)
        assert all((p - ptrs[self.rank]) % 64 == 0 for p in ptrs)
        self.delta32 = torch.tensor([(p - ptrs[self.rank]) // 4 for p in ptrs], dtype=torch.int64, device=device)

        def view(name, rank=None):
            o, numel, dt = parts[name]
            if rank is None or rank == self.rank:
                return self.buf[o:o + numel * dt.itemsize].view(dt)
            return self.handle.get_buffer(rank, (numel,), dt, storage_offset=o // dt.itemsize)

        self.aff = view("aff")
        self.init = view("init")
        self.tail = view("tail").view(W1, D)
        self.tail_peer = [view("tail", p).view(W1, D) for p in range(self.world)]
        self.cs = view("cs").view(W1, D)
        self.cs_root = view("cs", 0).view(W1, D)
        self.prev = torch.empty(1, W1, D, dtype=dtype, device=device)
        self.has_init = torch.ones(1, dtype=torch.bool, device=device)
        self.slot0 = torch.zeros(1, dtype=torch.int32, device=device)
        self.meta = {}
        # core_graph's, referenced by captured graphs: never evicted, and built here for every
        # graph length (a region re-captured after invalidate() has no eager warm-up run).
        self.meta_graph = {}
        from . import utu_graph

        for t in utu_graph.TOKENS:
            if t % self.world == 0 and t // self.world <= cap:
                self.seq_meta(t // self.world, graph=True)

    def barrier(self) -> None:
        self.handle.barrier(channel=0)

    def seq_meta(self, T: int, graph: bool = False):
        cache = self.meta_graph if graph else self.meta
        m = cache.get(T)
        if m is None:
            if not graph and len(cache) >= 64:
                cache.clear()
            cu = torch.tensor([0, T], dtype=torch.int32, device=self.prev.device)
            m = cache[T] = (cu, utu_kda_prep.prepare_chunk_indices(cu, BT))
        return m


class _Batch:
    """Per-forward state of ``core_graph`` at stable device addresses, written outside the
    prefill graphs (``set_batch``)."""

    def __init__(self, device, W1):
        self.slot = torch.zeros(1, dtype=torch.int64, device=device)
        self.rows = torch.zeros(1, dtype=torch.int64, device=device)
        self.prefix = torch.zeros(1, dtype=torch.bool, device=device)
        self.tail_off = torch.arange(-W1, 0, dtype=torch.int64, device=device)
        # Rows of the conv halo (this rank's last W - 1 real rows).
        self.tail_idx = torch.zeros(W1, dtype=torch.int64, device=device)


_batch: Optional[_Batch] = None


def set_batch(slot: torch.Tensor, rows: int, has_prefix: bool, W1: int) -> None:
    """The sequence's cache row, this rank's real rows, whether the chunk has a prefix and
    the conv window minus one."""
    global _batch
    if _batch is None or _batch.tail_idx.numel() != W1:
        _batch = _Batch(slot.device, W1)
    _batch.slot.copy_(slot[:1])
    _batch.rows.fill_(rows)
    _batch.prefix.fill_(has_prefix)
    torch.add(_batch.tail_off, rows, out=_batch.tail_idx)


_bufs: Optional[_Buffers] = None


def _buffers(group, local, H, K, V, D, W1, dtype, cs_dtype, device) -> _Buffers:
    """Cached, sized for the longest prefill graph length up front; grows (collectively) when
    a shard exceeds the capacity, so alternating chunk lengths do not re-rendezvous."""
    from . import utu_graph

    global _bufs
    key = (H, K, V, D, W1, dtype, cs_dtype)
    if _bufs is None or _bufs.key != key or _bufs.cap < local:
        if _bufs is not None:
            # Captured core_graph calls address the old buffers.
            torch.cuda.synchronize()
            utu_graph.invalidate()
        cap = max([local] + [t // group.world_size for t in utu_graph.TOKENS])
        _bufs = None
        _bufs = _Buffers(group, cap, H, K, V, D, W1, dtype, cs_dtype, device)
    return _bufs


def eligible(forward_batch) -> bool:
    """Same answer on every rank (batch-level properties only)."""
    return (
        forward_batch.batch_size == 1
        and getattr(forward_batch, "mamba_track_mask", None) is None
        and forward_batch.extend_prefix_lens_cpu is not None
    )


def _fwd_h(b: _Buffers, k, w, u, gk, state, state_idx, T: int, local: int):
    _, _, H, K = k.shape
    V = u.shape[-1]
    seg, nseg = _layout(local)
    h = k.new_empty(1, nseg * (seg // BT), H, V, K)
    v_new = torch.empty_like(u)
    bv, nw, ns = utu_kda_scan.AFFINE_CFG
    utu_kda_scan._seg_h_kernel[(triton.cdiv(V + K, bv), nseg * H)](
        k, u, w, gk, h, v_new, b.init, b.aff, T,
        SEG=seg, H=H, K=K, V=V, BT=BT, BV=bv, AFFINE=True,
        aff_delta=b.delta32, rank=b.rank, H_OWN=b.h_own, NSEG=nseg, num_warps=nw, num_stages=ns,
    )
    b.barrier()
    bv, nw, ns = utu_kda_scan.COMBINE_CFG
    _cp_combine_kernel[(triton.cdiv(V, bv), b.h_own)](
        b.aff, b.init, b.delta32, state, state_idx, state.stride(0), b.rank, b.world * nseg,
        NSEG=nseg, H=H, H_OWN=b.h_own, K=K, V=V, BV=bv, PREC=utu_kda_scan.COMBINE_PREC,
        num_warps=nw, num_stages=ns,
    )
    b.barrier()
    bv, nw, ns = utu_kda_scan.APPLY_CFG
    utu_kda_scan._seg_h_kernel[(triton.cdiv(V, bv), nseg * H)](
        k, u, w, gk, h, v_new, b.init, b.aff, T,
        SEG=seg, H=H, K=K, V=V, BT=BT, BV=bv, AFFINE=False, num_warps=nw, num_stages=ns,
    )
    return h, v_new


def core(group, tokens: int, local: int, mixed_qkv, forget_gate, beta, conv_w, conv_b, A_log, dt_bias,
         lower_bound, conv_pool, ssm_pool, slot, has_prefix: bool):
    """KDA core on this rank's shard.

    mixed_qkv  [local, D] pre-conv q | k | v of all heads (any row stride)
    forget_gate [1, local, H, K] raw gate, beta [1, local, H] fp32 (sigmoid applied)
    conv_pool  [slots, W-1, D / world] and ssm_pool [slots, H / world, V, K]: this rank's
               head slice of the cache; slot [1] its row.
    Rank r's real rows are tokens [r * per, ...) at the front of its shard (utu_sp layout,
    per = ceil(tokens / world)).  Returns [1, local, H, V]; the pad rows are zero.
    """
    from sglang.kernels.ops.attention.fla.chunk_intra import chunk_kda_fwd_intra
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

    world, rank = group.world_size, group.rank_in_group
    H, K = forget_gate.shape[-2], forget_gate.shape[-1]
    V = K
    D = mixed_qkv.shape[1]
    W1 = conv_pool.shape[-2]
    b = _buffers(group, local, H, K, V, D, W1, mixed_qkv.dtype, conv_pool.dtype, mixed_qkv.device)
    per = -(-tokens // world)
    T = min(per, tokens - rank * per)
    assert T >= W1, (tokens, local, rank)
    sec, own = D // 3, D // 3 // world
    slot = slot.long()

    b.tail.copy_(mixed_qkv[T - W1:T])
    if has_prefix:
        mine = conv_pool.index_select(0, slot)[0]
        for i in range(3):
            b.cs_root[:, i * sec + rank * own:i * sec + (rank + 1) * own].copy_(mine[:, i * own:(i + 1) * own])
    b.barrier()
    if rank > 0:
        b.prev[0].copy_(b.tail_peer[rank - 1])
    elif has_prefix:
        b.prev[0].copy_(b.cs)
    else:
        b.prev.zero_()
    last = b.tail_peer[world - 1]
    new_cs = torch.cat([last[:, i * sec + rank * own:i * sec + (rank + 1) * own] for i in range(3)], dim=1)
    conv_pool.index_copy_(0, slot, new_cs.unsqueeze(0).to(conv_pool.dtype))

    cu, ci = b.seq_meta(T)
    scale = K ** -0.5
    if utu_opt.KDA_CONV_PREP:
        qn, kn, vc, qg, gk, bf = utu_kda_prep.conv_prep(
            mixed_qkv, b.prev, b.has_init, conv_w, conv_b, forget_gate[:, :T], beta[:, :T], scale, T, H, K, A_log,
            dt_bias, lower_bound,
        )
    else:
        qkv = causal_conv1d_fn(
            mixed_qkv[:T].transpose(0, 1), conv_w, conv_b, activation="silu",
            conv_states=b.prev.transpose(-1, -2), has_initial_state=b.has_init, cache_indices=b.slot0,
            query_start_loc=cu, seq_lens_cpu=[T],
        ).transpose(0, 1)
        q, k, v = (x.unflatten(-1, (H, K)).unsqueeze(0) for x in qkv.split([sec, sec, sec], dim=-1))
        qn, kn, vc, qg, gk, bf = utu_kda_prep.prep(
            q, k, v, forget_gate[:, :T], beta[:, :T], scale, cu, ci, A_log, dt_bias, lower_bound,
            beta_is_raw=False,
        )
    small = ci.shape[0] * H <= 256
    w, u, _, kg, aqk, _ = chunk_kda_fwd_intra(
        q=qn, k=kn, v=vc, gk=gk, beta=bf, scale=scale, cu_seqlens=cu, chunk_size=BT,
        chunk_indices=ci, safe_gate=True, fuse_diagonal=small, fuse_recompute=small,
    )
    del qn, kn, vc, bf
    h, v_new = _fwd_h(b, kg, w, u, gk, ssm_pool, slot, T, local)
    del w, u, kg, gk
    o = utu_kda_prep.output(qg, v_new, h, aqk, cu, ci)
    if T < local:
        out = o.new_zeros(1, local, H, V)
        out[:, :T].copy_(o)
        o = out
    return o


def core_graph(group, mixed_qkv, forget_gate, beta, conv_w, conv_b, A_log, dt_bias, lower_bound, conv_pool,
               ssm_pool):
    """``core`` with no host value depending on the batch, for the prefill graphs; the batch
    state comes from ``set_batch``.  All ``local`` rows run: prep gives the pad rows beta = 0
    and log-decay 0 (decay 1, w = u = 0), so the recurrence passes them unchanged,
    and the conv halo / cached conv state index the real rows on the device.  The real rows
    match ``core`` bitwise (every intra-chunk dependency is on earlier rows)."""
    from sglang.kernels.ops.attention.fla.chunk_intra import chunk_kda_fwd_intra
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

    world, rank = group.world_size, group.rank_in_group
    local = mixed_qkv.shape[0]
    H, K = forget_gate.shape[-2], forget_gate.shape[-1]
    V = K
    D = mixed_qkv.shape[1]
    W1 = conv_pool.shape[-2]
    b = _buffers(group, local, H, K, V, D, W1, mixed_qkv.dtype, conv_pool.dtype, mixed_qkv.device)
    s = _batch
    sec, own = D // 3, D // 3 // world

    assert mixed_qkv.stride(1) == 1
    grid = (W1, triton.cdiv(D, _HALO_BLOCK))
    pool_strides = conv_pool.stride()
    _halo_send_kernel[grid](
        mixed_qkv, mixed_qkv.stride(0), s.tail_idx, b.tail, conv_pool, *pool_strides, s.slot, b.cs_root, rank,
        D=D, SEC=sec, OWN=own, BLOCK=_HALO_BLOCK,
    )
    b.barrier()
    _halo_recv_kernel[grid](
        b.tail_peer[rank - 1] if rank > 0 else b.cs, s.prefix, b.prev, b.tail_peer[world - 1], conv_pool,
        *pool_strides, s.slot, rank, D=D, SEC=sec, OWN=own, BLOCK=_HALO_BLOCK, FIRST=rank == 0,
    )

    cu, ci = b.seq_meta(local, graph=True)
    scale = K ** -0.5
    if utu_opt.KDA_CONV_PREP:
        qn, kn, vc, qg, gk, bf = utu_kda_prep.conv_prep(
            mixed_qkv, b.prev, b.has_init, conv_w, conv_b, forget_gate, beta, scale, local, H, K, A_log, dt_bias,
            lower_bound, valid_rows=s.rows,
        )
    else:
        qkv = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1), conv_w, conv_b, activation="silu",
            conv_states=b.prev.transpose(-1, -2), has_initial_state=b.has_init, cache_indices=b.slot0,
            query_start_loc=cu, seq_lens_cpu=[local],
        ).transpose(0, 1)
        q, k, v = (x.unflatten(-1, (H, K)).unsqueeze(0) for x in qkv.split([sec, sec, sec], dim=-1))
        qn, kn, vc, qg, gk, bf = utu_kda_prep.prep(
            q, k, v, forget_gate, beta, scale, cu, ci, A_log, dt_bias, lower_bound, beta_is_raw=False,
            valid_rows=s.rows,
        )
    small = ci.shape[0] * H <= 256
    w, u, _, kg, aqk, _ = chunk_kda_fwd_intra(
        q=qn, k=kn, v=vc, gk=gk, beta=bf, scale=scale, cu_seqlens=cu, chunk_size=BT,
        chunk_indices=ci, safe_gate=True, fuse_diagonal=small, fuse_recompute=small,
    )
    del qn, kn, vc, bf
    h, v_new = _fwd_h(b, kg, w, u, gk, ssm_pool, s.slot, local, local)
    del w, u, kg, gk
    return utu_kda_prep.output(qg, v_new, h, aqk, cu, ci, valid_rows=s.rows)
