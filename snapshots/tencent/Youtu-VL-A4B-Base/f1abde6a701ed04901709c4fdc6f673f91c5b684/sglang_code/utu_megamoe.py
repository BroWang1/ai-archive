# SPDX-License-Identifier: Apache-2.0
"""MegaMoE-lite: SP MoE sub-layer whose expert GEMM consumes the all-gather as it lands.

Per rank, with the SP shard ``x`` [L, H] of a T = world * L token chunk (natural layout:
rows q * L ... belong to rank q):

1. ``x`` is broadcast by the copy engine into the NVLS multicast buffer in PIECES row
   pieces, each followed by a 4-byte multicast flag (``utu_smfree.McBuffer``), so all
   ranks receive piece p of every source at about the same time and no SM is used.
   Router and the (full-weight) shared expert run on the local shard; the small top-k
   (ids | fp32 weight bits, int32) is pushed by one SM kernel (P2P stores + release flag).
2. The unpack kernel waits for the top-k in-kernel; the local (token, expert) pairs are
   laid out expert-major and piece-sorted inside an expert, padded per expert only (same
   padding as the plain path).  Every BLOCK_M block records the last piece it touches.
3. The gate/up GEMM is one launch over blocks ordered by (last piece, expert): a CTA spins
   on the piece flags of all sources first, so early pieces run while the gather is in
   flight and blocks of one expert stay adjacent (weight reuse in L2).  SiTU is one launch.
3. The down GEMM runs in the same schedule into a symmetric partial buffer (row = pair id)
   and counts finished tiles per piece; the CTA finishing a piece broadcasts a multicast
   flag.  A persistent tail kernel on a high-priority stream (``UTU_OPT_MEGAMOE_TAIL``)
   follows piece by piece: once every rank finished piece p, it reads the top-k pair rows
   of its own tokens of piece p straight from the expert-owning ranks (P2P), sums them in
   fp32 and adds the shared expert -- combine and reduce-scatter in one pass, overlapping
   the down GEMM of the later pieces.  ``UTU_OPT_MEGAMOE_TAIL=0``: local combine into a
   symmetric buffer, then an NVLS ``multimem.ld_reduce`` pull fused with the shared add.

Numerics vs the TP path: same bf16 GEMMs, but the shared expert accumulates its full K
in one fp32 GEMM instead of eight bf16 partials, and the cross-rank sum is accumulated in
fp32 instead of NCCL's bf16 ring; no reduced precision anywhere.

All Triton kernels go through ``_Launcher`` (cached compiled kernel): the regular
JIT launch path costs ~8 us of host time per kernel, and 16K prefill is close to
host-launch bound.
"""

from __future__ import annotations

import ctypes
import functools
import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from . import utu_smfree
from .utu_moe import PREFILL_CONFIGS, _moe_combine_kernel, _situ_sorted_kernel

PIECES = int(os.environ.get("UTU_OPT_MEGAMOE_PIECES", "4"))


def _spec(a):
    if isinstance(a, torch.Tensor):
        return (a.dtype, a.data_ptr() % 16 == 0)
    if isinstance(a, bool):
        return ("b", a)
    if isinstance(a, int):
        return ("i", a == 1, a % 16 == 0, -(2**31) <= a < 2**31)
    if isinstance(a, float):
        return "f"
    return a


@functools.cache
def _libcuda():
    return ctypes.CDLL("libcuda.so.1")


_CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9


class _Launcher:
    """``fn[grid](*args, **kw)`` through the cached CompiledKernel's launcher, keyed by Triton's
    specialization-relevant properties of the arguments.  ``carveout``: preferred shared
    memory carveout (percent) set on the compiled function."""

    def __init__(self, fn, carveout=None):
        self.fn = fn
        self.params = fn.params
        self.carveout = carveout
        self.cache = {}

    def __call__(self, grid, *args, **kw):
        key = (tuple(_spec(a) for a in args), tuple(sorted(kw.items())))
        k = self.cache.get(key)
        if k is None:
            if self.carveout is None:
                self.cache[key] = self.fn[grid](*args, **kw)
                return
            k = self.fn.warmup(*args, grid=grid, **kw)
            k._init_handles()
            err = _libcuda().cuFuncSetAttribute(
                ctypes.c_void_p(k.function), _CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, self.carveout
            )
            assert err == 0, f"cuFuncSetAttribute: {err}"
            self.cache[key] = k
        full = list(args)
        for p in self.params[len(args):]:
            full.append(kw[p.name] if p.name in kw else p.default)
        g = tuple(grid) + (1,) * (3 - len(grid))
        k.run(g[0], g[1], g[2], torch.cuda.current_stream().cuda_stream, k.function, k.packed_metadata, None, None,
              None, *full)


@triton.jit
def _wait_flag(flag_ptr, epoch, SPIN_NS: tl.constexpr):
    # Back off between polls: ~1000 warps hammering one L2 line starve the
    # copy-engine writes that land in the same slice.
    while tl.load(flag_ptr, volatile=True) < epoch:
        tl.inline_asm_elementwise(
            "nanosleep.u32 $1; mov.u32 $0, $1;", "=r,r", [epoch * 0 + SPIN_NS],
            dtype=tl.int32, is_pure=False, pack=1,
        )
    tl.atomic_add(flag_ptr, 0, sem="acquire", scope="sys")


@triton.jit
def _wait_flag_cta(flag_ptr, target, SPIN_NS: tl.constexpr):
    """_wait_flag with a single polling thread per CTA (thread 0, acquire loads), the
    others wait at the barrier: many resident CTAs polling with every thread starve the
    remote writes to the flag line."""
    tl.inline_asm_elementwise(
        """{
        .reg .pred %p<2>;
        .reg .u32 %t;
        .reg .s32 %v;
        mov.u32 %t, %tid.x;
        setp.ne.u32 %p0, %t, 0;
        @%p0 bra DONE;
        POLL:
        ld.acquire.sys.global.s32 %v, [$1];
        setp.ge.s32 %p1, %v, $2;
        @%p1 bra DONE;
        nanosleep.u32 $3;
        bra POLL;
        DONE:
        mov.u32 $0, 0;
        }""",
        "=r,l,r,r", [flag_ptr, target, target * 0 + SPIN_NS], dtype=tl.int32, is_pure=False, pack=1,
    )
    tl.debug_barrier()


@triton.jit(do_not_specialize=["epoch", "rank"])
def _push_topk_kernel(
    ids_ptr, w_ptr, bufs_ptr, pads_ptr, cnt_ptr, epoch, rank, buf_numel, L, ncnt, rows_ptr, e_pad,
    TOPK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr, MASK: tl.constexpr,
):
    """Program (j, c) stores chunk c of the packed shard [L, 2 * TOPK] (ids | fp32 weight bits)
    into rows rank * L ... of rank (rank + j)'s receive buffer, then adds 1 to its flag[rank]
    (release, system scope), so the flag counts chunks over all rounds.  Program (0, 0)
    also zeroes the (expert, piece) counters of the unpack kernel.  MASK: rows from
    rows_ptr[0] on (pad) get expert id e_pad."""
    j = tl.program_id(0)
    c = tl.program_id(1)
    d = (rank + j) % WORLD
    numel = L * 2 * TOPK
    dst = tl.load(bufs_ptr + d).to(tl.pointer_type(tl.int32)) + (epoch % 2) * buf_numel + rank * numel
    o = c * BLOCK + tl.arange(0, BLOCK)
    m = o < numel
    t = o // (2 * TOPK)
    col = o % (2 * TOPK)
    is_id = col < TOPK
    gid = tl.load(ids_ptr + t * TOPK + col, mask=m & is_id, other=0).to(tl.int32)
    if MASK:
        gid = tl.where(t < tl.load(rows_ptr), gid, e_pad)
    w = tl.load(w_ptr + t * TOPK + col - TOPK, mask=m & (col >= TOPK), other=0).to(tl.float32)
    tl.store(dst + o, tl.where(is_id, gid, w.to(tl.int32, bitcast=True)), mask=m)
    if j > 0:
        tl.debug_barrier()
        pad = tl.load(pads_ptr + d).to(tl.pointer_type(tl.int32))
        tl.atomic_add(pad + rank, 1, sem="release", scope="sys")
    elif c == 0:
        for off in range(0, ncnt, BLOCK):
            oc = off + tl.arange(0, BLOCK)
            tl.store(cnt_ptr + oc, 0, mask=oc < ncnt)


@triton.jit
def _piece_of(p, L, TOPK: tl.constexpr, PIECES: tl.constexpr):
    return (p // TOPK % L) * PIECES // L


@triton.jit(do_not_specialize=["epoch", "rank", "ut", "min_move", "copy_cost", "bias0"])
def _plan_kernel(
    packed_ptr, flag_ptr, st_ptr, epoch, rank, hist_ptr, mv_ptr, rep_ptr, n, L, ut, min_move, copy_cost, bias0,
    TOPK: tl.constexpr, E: tl.constexpr, E_LOCAL: tl.constexpr, WORLD: tl.constexpr, U: tl.constexpr,
    S: tl.constexpr, MOVES: tl.constexpr, BLOCK: tl.constexpr, SPIN_NS: tl.constexpr = 1000,
):
    """Replica plan (UTU_OPT_MEGAMOE_EPLB), identical on every rank.  Program q histograms
    source q's gathered top-k over (unit, expert), a unit = ut tokens (>= BLOCK // TOPK, so a
    block spans <= 2 units); WORLD programs only: they run next to the shared expert GEMM and
    wait for the top-k, and the expert GEMMs that wait for this plan may hold every SM before
    more programs would get one.
    The last program then repeatedly moves the top units of the most loaded rank's
    heaviest expert to the least loaded rank with a free replica slot, about half their load
    gap (load in pairs, + copy_cost for a new replica), until a move would be < min_move:
      mv[0..4, j] = expert (-1: none), first unit, end unit, holder, replica slot of move j
      rep[r, s]   = expert held in replica slot s of rank r, or -1.
    Rank 0 starts with bias0 extra pairs of load.
    hist_ptr = [U * E counts | E expert totals | ticket], zeroed by the top-k push."""
    q = tl.program_id(0)
    epoch += tl.load(st_ptr + 1)
    if q != rank:
        _wait_flag(flag_ptr + q, epoch + 0 * n, SPIN_NS)
    offs_e = tl.arange(0, E)
    tot = tl.zeros([E], dtype=tl.int32)
    for p0 in range(q * L * TOPK, (q + 1) * L * TOPK, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mask = p < (q + 1) * L * TOPK
        t = p // TOPK
        gid = tl.load(packed_ptr + t * (2 * TOPK) + p % TOPK, mask=mask, other=0)
        # gid == E: pad row of a bucketed chunk, routed nowhere.
        mask = mask & (gid < E)
        u = t // ut
        u0 = p0 // TOPK // ut
        h = tl.histogram(gid, E, mask=mask & (u == u0))
        tot += h
        tl.atomic_add(hist_ptr + u0 * E + offs_e, h, mask=h > 0, sem="relaxed")
        u1 = tl.minimum(p0 + BLOCK - 1, (q + 1) * L * TOPK - 1) // TOPK // ut
        if u1 != u0:
            h = tl.histogram(gid, E, mask=mask & (u == u1))
            tot += h
            tl.atomic_add(hist_ptr + u1 * E + offs_e, h, mask=h > 0, sem="relaxed")
    tl.atomic_add(hist_ptr + U * E + offs_e, tot, mask=tot > 0, sem="relaxed")
    tl.debug_barrier()
    ticket = tl.atomic_add(hist_ptr + U * E + E, 1, sem="acq_rel")
    if ticket == tl.num_programs(0) - 1:
        offs_u = tl.arange(0, U)
        offs_r = tl.arange(0, WORLD)
        offs_rs = tl.arange(0, WORLD * S)
        offs_m = tl.arange(0, MOVES)
        held = tl.load(hist_ptr + U * E + offs_e, volatile=True)
        owner_e = offs_e // E_LOCAL
        rank_load = tl.sum(tl.where(owner_e[None, :] == offs_r[:, None], held[None, :], 0), axis=1)
        rank_load += tl.where(offs_r == 0, bias0, 0)
        # Units [0, cut[e]) of expert e are still on its owner (moves take the top units).
        cut = tl.full([E], U, tl.int32)
        slots = tl.zeros([WORLD], dtype=tl.int32)
        rep = tl.full([WORLD * S], -1, tl.int32)
        mv_e = tl.full([MOVES], -1, tl.int32)
        mv_lo = tl.zeros([MOVES], dtype=tl.int32)
        mv_hi = tl.zeros([MOVES], dtype=tl.int32)
        mv_r = tl.zeros([MOVES], dtype=tl.int32)
        mv_s = tl.zeros([MOVES], dtype=tl.int32)
        it = 0
        go = 1
        while go > 0:
            r_max = tl.argmax(rank_load, axis=0)
            hi_load = tl.max(rank_load, axis=0)
            cand = tl.where(slots < S, rank_load, 1 << 30)
            r_min = tl.argmin(cand, axis=0)
            lo_load = tl.min(cand, axis=0)
            e = tl.argmax(tl.where(owner_e == r_max, held, -1), axis=0)
            prev = (rep == e) & (offs_rs // S == r_min)
            n_prev = tl.max(prev.to(tl.int32), axis=0)
            slot = tl.where(n_prev > 0, tl.max(tl.where(prev, offs_rs % S, 0), axis=0),
                            tl.sum(tl.where(offs_r == r_min, slots, 0), axis=0))
            cost = tl.where(n_prev > 0, 0, copy_cost)
            amt = (hi_load - lo_load - cost) // 2
            c_e = tl.sum(tl.where(offs_e == e, cut, 0), axis=0)
            col = tl.load(hist_ptr + offs_u * E + e, mask=offs_u < c_e, other=0, volatile=True)
            suf = tl.sum(col, axis=0) - tl.cumsum(col, axis=0) + col
            take = (offs_u < c_e) & (suf - col < amt)
            moved = tl.sum(tl.where(take, col, 0), axis=0)
            new_cut = tl.min(tl.where(take, offs_u, c_e), axis=0)
            do = (amt >= min_move) & (moved > 0) & (lo_load < (1 << 30)) & (r_min != r_max)
            at = do & (offs_m == it)
            mv_e = tl.where(at, e, mv_e)
            mv_lo = tl.where(at, new_cut, mv_lo)
            mv_hi = tl.where(at, c_e, mv_hi)
            mv_r = tl.where(at, r_min, mv_r)
            mv_s = tl.where(at, slot, mv_s)
            rep = tl.where(do & (offs_rs == r_min * S + slot), e, rep)
            cut = tl.where(do & (offs_e == e), new_cut, cut)
            held = tl.where(do & (offs_e == e), held - moved, held)
            rank_load = tl.where(do & (offs_r == r_max), rank_load - moved, rank_load)
            rank_load = tl.where(do & (offs_r == r_min), rank_load + moved + cost, rank_load)
            slots = tl.where(do & (n_prev == 0) & (offs_r == r_min), slots + 1, slots)
            it += 1
            go = (do & (it < MOVES)).to(tl.int32)
        tl.store(mv_ptr + offs_m, mv_e)
        tl.store(mv_ptr + MOVES + offs_m, mv_lo)
        tl.store(mv_ptr + 2 * MOVES + offs_m, mv_hi)
        tl.store(mv_ptr + 3 * MOVES + offs_m, mv_r)
        tl.store(mv_ptr + 4 * MOVES + offs_m, mv_s)
        tl.store(rep_ptr + offs_rs, rep)


@triton.jit
def _pull_kernel(rep_ptr, peers13_ptr, peers2_ptr, dst13_ptr, dst2_ptr, done_ptr, rank, n13, n2, chunks13,
                 E_LOCAL: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """Replica slot s of this rank <- expert rep[rank, s] of its owner (P2P reads over NVLink):
    programs (s, c < chunks13) copy w13 (n13 int64 words per expert), the others w2;
    peers*_ptr[q] = byte address of rank q's [E_LOCAL, ...] weight.  Every program then adds
    1 to done_ptr (release), which the replica blocks of the expert GEMMs wait for."""
    s = tl.program_id(0)
    c = tl.program_id(1)
    e = tl.load(rep_ptr + rank * S + s)
    if e >= 0:
        is13 = c < chunks13
        n = tl.where(is13, n13, n2)
        peers = tl.where(is13, peers13_ptr, peers2_ptr)
        src = tl.load(peers + e // E_LOCAL).to(tl.pointer_type(tl.int64)) + (e % E_LOCAL).to(tl.int64) * n
        dst = tl.where(is13, dst13_ptr, dst2_ptr) + s.to(tl.int64) * n
        c = tl.where(is13, c, c - chunks13)
        for i in tl.static_range(ITERS):
            o = (c * ITERS + i) * BLOCK + tl.arange(0, BLOCK)
            tl.store(dst + o, tl.load(src + o, mask=o < n), mask=o < n)
    tl.debug_barrier()
    tl.atomic_add(done_ptr, 1, sem="release", scope="gpu")


@triton.jit(do_not_specialize=["epoch", "rank"])
def _unpack_kernel(
    packed_ptr, flag_ptr, st_ptr, epoch, rank, lids_ptr, w_ptr, cnt_ptr, base_ptr, num_post_pad_ptr, nloc_ptr,
    arrive_ptr, mv_ptr, n, expert_offset, L, ut,
    TOPK: tl.constexpr, E_LOCAL: tl.constexpr, WORLD: tl.constexpr, PIECES: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK: tl.constexpr, NPN: tl.constexpr = 0, MOVES: tl.constexpr = 0, E_OWN: tl.constexpr = 0,
    SPIN_NS: tl.constexpr = 1000,
):
    """Gathered [T, 2 * TOPK] -> local ids, weights, (expert, piece) counts; the last program
    turns the counts into the per-(expert, piece) start offsets of the per-expert padded
    layout (cnt_ptr[E * PIECES] is its ticket).  NPN > 0 (combine in the down GEMM): also the
    number of local pairs per token and zeroed [token, NPN] arrival counters.  The flag
    target is the credit count epoch + st[1] (utu_smfree.McBuffer).  MOVES > 0: a pair moves to
    the holder of the _plan_kernel move covering its (expert, unit of ut tokens); E_OWN = owned
    experts, E_LOCAL = owned + replica slots (padded)."""
    pid = tl.program_id(0)
    epoch += tl.load(st_ptr + 1)
    src_lo = pid * BLOCK // (L * TOPK)
    src_hi = (pid * BLOCK + BLOCK - 1) // (L * TOPK)
    for q in tl.static_range(WORLD):
        if (q >= src_lo) & (q <= src_hi) & (q != rank):
            _wait_flag(flag_ptr + q, epoch, SPIN_NS)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    mask = p < n
    t = p // TOPK
    k = p % TOPK
    gid = tl.load(packed_ptr + t * (2 * TOPK) + k, mask=mask, other=-1)
    w = tl.load(packed_ptr + t * (2 * TOPK) + TOPK + k, mask=mask, other=0).to(tl.float32, bitcast=True)
    if MOVES > 0:
        u = t // ut
        dest = gid // E_OWN
        local = gid % E_OWN
        for j in tl.static_range(MOVES):
            hit = ((gid == tl.load(mv_ptr + j)) & (u >= tl.load(mv_ptr + MOVES + j))
                   & (u < tl.load(mv_ptr + 2 * MOVES + j)))
            dest = tl.where(hit, tl.load(mv_ptr + 3 * MOVES + j), dest)
            local = tl.where(hit, E_OWN + tl.load(mv_ptr + 4 * MOVES + j), local)
        valid = mask & (dest == rank)
    else:
        local = gid - expert_offset
        valid = mask & (local >= 0) & (local < E_LOCAL)
    tl.store(lids_ptr + p, tl.where(valid, local, -1), mask=mask)
    tl.store(w_ptr + p, w, mask=mask)
    tl.atomic_add(cnt_ptr + local * PIECES + _piece_of(p, L, TOPK, PIECES), 1, mask=valid, sem="relaxed")
    if NPN > 0:
        tok = pid * (BLOCK // TOPK) + tl.arange(0, BLOCK // TOPK)
        tmask = tok * TOPK < n
        tl.store(nloc_ptr + tok, tl.sum(tl.reshape(valid.to(tl.int32), [BLOCK // TOPK, TOPK]), axis=1), mask=tmask)
        tl.store(arrive_ptr + tok[:, None] * NPN + tl.arange(0, NPN)[None, :], 0, mask=tmask[:, None])
    tl.debug_barrier()
    ticket = tl.atomic_add(cnt_ptr + E_LOCAL * PIECES, 1, sem="acq_rel")
    if ticket == tl.num_programs(0) - 1:
        offs_e = tl.arange(0, E_LOCAL)
        offs_s = tl.arange(0, PIECES)
        cnt = tl.load(cnt_ptr + offs_e[:, None] * PIECES + offs_s[None, :], volatile=True)
        tot = tl.sum(cnt, axis=1)
        nblk = tl.cdiv(tot, BLOCK_M)
        start = (tl.cumsum(nblk, axis=0) - nblk) * BLOCK_M
        tl.store(base_ptr + offs_e[:, None] * PIECES + offs_s[None, :], start[:, None] + tl.cumsum(cnt, axis=1) - cnt)
        tl.store(num_post_pad_ptr, tl.sum(nblk, axis=0) * BLOCK_M)


@triton.jit
def _layout_kernel(
    lids_ptr, cnt_ptr, base_ptr, sorted_ids_ptr, expert_ids_ptr, block_piece_ptr, block_order_ptr, block_first_ptr,
    expected_ptr, n, L,
    TOPK: tl.constexpr, E_LOCAL: tl.constexpr, PIECES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK: tl.constexpr,
    BB: tl.constexpr,
):
    """Scatter the local pairs (expert-major, piece-sorted inside an expert) and fill the
    per-block metadata: expert, last piece, and the schedule position ordered by (last piece,
    expert, block).  All closed form in the (expert, piece) counts."""
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    mask = p < n
    local = tl.load(lids_ptr + p, mask=mask, other=-1)
    valid = mask & (local >= 0)
    pos = tl.atomic_add(base_ptr + local * PIECES + _piece_of(p, L, TOPK, PIECES), 1, mask=valid, sem="relaxed")
    tl.store(sorted_ids_ptr + pos, p, mask=valid)

    offs_e = tl.arange(0, E_LOCAL)
    offs_s = tl.arange(0, PIECES)
    cnt = tl.load(cnt_ptr + offs_e[:, None] * PIECES + offs_s[None, :])
    tot = tl.sum(cnt, axis=1)
    nblk = tl.cdiv(tot, BLOCK_M)
    blk_end = tl.cumsum(nblk, axis=0)
    blk_start = blk_end - nblk
    total = tl.sum(nblk, axis=0)
    cum = tl.cumsum(cnt, axis=1)
    # blocks of expert e whose last piece is <= s
    n_le = tl.where(cum == tot[:, None], nblk[:, None], cum // BLOCK_M)

    b = pid * BB + tl.arange(0, BB)
    bvalid = b < total
    e_b = tl.sum((blk_end[None, :] <= b[:, None]).to(tl.int32), axis=1)
    oh = offs_e[None, :] == e_b[:, None]
    bs_b = tl.sum(tl.where(oh, blk_start[None, :], 0), axis=1)
    tot_b = tl.sum(tl.where(oh, tot[None, :], 0), axis=1)
    j = b - bs_b
    nle_b = tl.sum(tl.where(oh[:, :, None], n_le[None, :, :], 0), axis=1)
    piece_b = tl.sum((nle_b <= j[:, None]).to(tl.int32), axis=1)
    s3 = offs_s[None, None, :]
    prev_all = tl.sum(tl.where(s3 == (piece_b - 1)[:, None, None], n_le[None, :, :], 0), axis=2)
    last_all = tl.sum(tl.where(s3 == piece_b[:, None, None], n_le[None, :, :], 0), axis=2)
    order = (tl.sum(prev_all, axis=1)
             + tl.sum(tl.where(offs_e[None, :] < e_b[:, None], last_all - prev_all, 0), axis=1)
             + j - tl.sum(tl.where(oh, prev_all, 0), axis=1))
    tl.store(expert_ids_ptr + b, e_b, mask=bvalid)
    tl.store(block_piece_ptr + b, piece_b, mask=bvalid)
    tl.store(block_order_ptr + order, b, mask=bvalid)
    rows = b[:, None] * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]
    pad = bvalid[:, None] & (rows >= (bs_b * BLOCK_M + tot_b)[:, None])
    tl.store(sorted_ids_ptr + rows, n, mask=pad)
    # First piece of each block, and per piece the number of blocks holding its pairs
    # (the down GEMM's completion target, in blocks).
    cum_b = tl.sum(tl.where(oh[:, :, None], cum[None, :, :], 0), axis=1)
    first_b = tl.sum((cum_b <= (j * BLOCK_M)[:, None]).to(tl.int32), axis=1)
    tl.store(block_first_ptr + b, first_b, mask=bvalid)
    for s in tl.static_range(PIECES):
        hit = bvalid & (first_b <= s) & (piece_b >= s)
        tl.atomic_add(expected_ptr + s, tl.sum(hit.to(tl.int32), axis=0), sem="relaxed")


# epoch changes every call: without do_not_specialize Triton recompiles whenever it
# first hits 1 or a multiple of 16.
@triton.jit(do_not_specialize=["epoch", "rank", "done_epoch"])
def _gemm_kernel(
    a_ptr, b_ptr, b_rep_ptr, c_ptr, topk_w_ptr, sorted_ids_ptr, expert_ids_ptr, block_piece_ptr, block_order_ptr,
    block_first_ptr, done_ptr, expected_ptr, done_mc, done_st_ptr, done_epoch, num_post_pad_ptr, flag_ptr, st_ptr,
    epoch, rank, N, K,
    num_valid, stride_am, stride_be, stride_bn, stride_cm, lids_ptr, nloc_ptr, arrive_ptr, routed_ptr, out_scale,
    rep_done_ptr, rep_target,
    A_DIV: tl.constexpr,
    WORLD: tl.constexpr,
    PIECES: tl.constexpr,
    ORDERED: tl.constexpr,
    WAIT: tl.constexpr,
    DONE: tl.constexpr,
    COMBINE: tl.constexpr,
    TOPK: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    REP_FROM: tl.constexpr = 0,
    SPIN_NS: tl.constexpr = 1000,
    OUT_SORTED: tl.constexpr = False,
):
    """SGLang's bf16 fused_moe_kernel (row-major B [E, N, K], K % BLOCK_SIZE_K == 0).
    REP_FROM > 0: local experts >= REP_FROM are replica slots expert - REP_FROM of b_rep, read
    once rep_done[0] reaches rep_target (_pull_kernel runs concurrently).
    OUT_SORTED (no COMBINE): c row = sorted position instead of pair id.
    ORDERED: blocks run in the (last piece, expert) schedule, otherwise in expert order.
    WAIT = 1: a CTA first waits for its block's last piece of every source; WAIT = 2: for
    the whole gather.  DONE >= 1: after its tile, a CTA adds 1 to done[s] for every piece s
    its block holds pairs of; DONE = 2: the CTA completing piece s also broadcasts
    done_mc[rank * PIECES + s].  COMBINE (down GEMM): per row, the CTA whose tile is the last
    local pair of that token to finish (arrive[token, pid_n] reaches nloc[token]) sums the
    token's local pair rows of its columns in fp32 and writes routed[token] =
    bf16(out_scale * sum) -- the top-k combine, done while the rows are hot in L2.
    Epochs are relative to the device bases st_ptr[0] / done_st_ptr[0] (utu_smfree.McBuffer)."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.load(num_post_pad_ptr) // BLOCK_SIZE_M
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    if first_pid_m >= num_pid_m:
        return
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    blk = pid_m
    if ORDERED:
        blk = tl.load(block_order_ptr + pid_m)
    if WAIT > 0:
        epoch += tl.load(st_ptr)
    # Own rows are read from the gather buffer too, written by this rank's copy engine
    # concurrently: wait for the own flags as well.
    if WAIT == 1:
        piece = tl.load(block_piece_ptr + blk)
        for q in tl.static_range(WORLD):
            _wait_flag(flag_ptr + q * PIECES + piece, epoch, SPIN_NS)
    if WAIT == 2:
        for q in tl.static_range(WORLD):
            _wait_flag(flag_ptr + q * PIECES + PIECES - 1, epoch, SPIN_NS)

    offs_token_id = blk * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid
    expert = tl.load(expert_ids_ptr + blk).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // A_DIV * stride_am + offs_k[None, :])
    b_base = b_ptr + expert * stride_be
    if REP_FROM > 0:
        if expert >= REP_FROM:
            _wait_flag_cta(rep_done_ptr, rep_target, SPIN_NS)
        b_base = tl.where(expert < REP_FROM, b_base, b_rep_ptr + (expert - REP_FROM) * stride_be)
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    b_ptrs = b_base + (offs_k[:, None] + offs_bn[None, :] * stride_bn)
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_SIZE_K):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_w_ptr + offs_token, mask=token_mask, other=0)
        accumulator *= moe_weight[:, None]
    accumulator = accumulator.to(c_ptr.dtype.element_ty)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * (offs_token_id if OUT_SORTED else offs_token)[:, None] + offs_cn[None, :]
    tl.store(c_ptrs, accumulator, mask=token_mask[:, None] & (offs_cn[None, :] < N))
    if COMBINE:
        tl.debug_barrier()
        tok = offs_token // TOPK
        old = tl.atomic_add(arrive_ptr + tok * num_pid_n + pid_n, 1, mask=token_mask, sem="acq_rel", scope="gpu")
        win = token_mask & (old + 1 == tl.load(nloc_ptr + tok, mask=token_mask, other=0))
        tl.debug_barrier()
        kk = tl.arange(0, TOPK)
        lk2 = tl.load(lids_ptr + tok[:, None] * TOPK + kk[None, :], mask=win[:, None], other=-1)
        # Narrow column chunks keep the epilogue's registers low; the k loads of a chunk are
        # independent (one L2 round trip per chunk).
        for c0 in tl.static_range(0, BLOCK_SIZE_N, 32):
            cols = pid_n * BLOCK_SIZE_N + c0 + tl.arange(0, 32)
            cmask = cols[None, :] < N
            total = tl.zeros((BLOCK_SIZE_M, 32), dtype=tl.float32)
            for k in tl.static_range(TOPK):
                lk = tl.sum(tl.where(kk[None, :] == k, lk2, 0), axis=1)
                total += tl.load(c_ptr + stride_cm * (tok * TOPK + k)[:, None] + cols[None, :],
                                 mask=(lk >= 0)[:, None] & cmask, other=0.0, cache_modifier=".cg").to(tl.float32)
            tl.store(routed_ptr + N * tok[:, None] + cols[None, :],
                     (total * out_scale).to(routed_ptr.dtype.element_ty), mask=win[:, None] & cmask)
    if DONE == 1:
        tl.debug_barrier()
        first = tl.load(block_first_ptr + blk)
        last = tl.load(block_piece_ptr + blk)
        for s in tl.static_range(PIECES):
            if (s >= first) & (s <= last):
                tl.atomic_add(done_ptr + s, 1, sem="release", scope="gpu")
    if DONE == 2:
        tl.debug_barrier()
        first = tl.load(block_first_ptr + blk)
        last = tl.load(block_piece_ptr + blk)
        for s in tl.static_range(PIECES):
            if (s >= first) & (s <= last):
                target = tl.load(expected_ptr + s) * num_pid_n
                if tl.atomic_add(done_ptr + s, 1, sem="acq_rel", scope="sys") == target - 1:
                    _mc_store_release(done_mc + 4 * (rank * PIECES + s), done_epoch + tl.load(done_st_ptr))


@triton.jit(do_not_specialize=["rep_target"])
def _down_tma_kernel(
    a_desc, w_ptr, w_rep_ptr, c_ptr, topk_w_ptr, sorted_ids_ptr, expert_ids_ptr, num_post_pad_ptr, rep_done_ptr,
    rep_target, num_valid, N, K, stride_cm,
    REP_FROM: tl.constexpr, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    SPIN_NS: tl.constexpr = 1000,
):
    """Down GEMM of _gemm_kernel (expert order, GROUP_SIZE_M = 1, x routed weight, row = pair
    id) with A = act in the sorted layout (SiTU OUT_SORTED), TMA-loaded: same tiles and K
    order, bitwise equal.  B: contiguous [experts, N, K] w2, or its replica slots for local
    experts >= REP_FROM (read once rep_done reaches rep_target).  B stays a pointer load: one
    K loop for both sources (two TMA loops double the shared memory, half the occupancy)."""
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m * BLOCK_SIZE_M >= tl.load(num_post_pad_ptr):
        return
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    b_base = w_ptr + expert * N * K
    if REP_FROM > 0:
        if expert >= REP_FROM:
            _wait_flag_cta(rep_done_ptr, rep_target, SPIN_NS)
            b_base = w_rep_ptr + (expert - REP_FROM) * N * K
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    b_ptrs = b_base + offs_cn[None, :] * K + tl.arange(0, BLOCK_SIZE_K)[:, None]
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K // BLOCK_SIZE_K):
        a = a_desc.load([pid_m * BLOCK_SIZE_M, k * BLOCK_SIZE_K])
        accumulator = tl.dot(a, tl.load(b_ptrs), accumulator)
        b_ptrs += BLOCK_SIZE_K
    offs_token = tl.load(sorted_ids_ptr + pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
    token_mask = offs_token < num_valid
    accumulator *= tl.load(topk_w_ptr + offs_token, mask=token_mask, other=0)[:, None]
    tl.store(c_ptr + stride_cm * offs_token[:, None] + offs_cn[None, :], accumulator.to(c_ptr.dtype.element_ty),
             mask=token_mask[:, None])


@triton.jit
def _add_store(s, shared_ptr, out_ptr, idx, mask):
    """bf16x2 words: out = bf16(fp32(s) + fp32(shared))."""
    lo = (s << 16).to(tl.float32, bitcast=True)
    hi = (s & -65536).to(tl.float32, bitcast=True)
    sh = tl.load(shared_ptr + idx, mask=mask, other=0)
    lo += (sh << 16).to(tl.float32, bitcast=True)
    hi += (sh & -65536).to(tl.float32, bitcast=True)
    lo_b = lo.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi_b = hi.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16
    tl.store(out_ptr + idx, lo_b | hi_b, mask=mask)


@triton.jit
def _nvls_reduce_add(mc_ptr, shared_ptr, out_ptr, v, mask):
    """16-byte vectors v: out = bf16(bf16(sum over ranks at mc_ptr, fp32 accumulation) + shared)."""
    s0, s1, s2, s3 = tl.inline_asm_elementwise(
        "@$5 multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,b", [mc_ptr + v.to(tl.int64) * 16, mask],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32), is_pure=False, pack=1,
    )
    w = v * 4
    _add_store(s0, shared_ptr, out_ptr, w, mask)
    _add_store(s1, shared_ptr, out_ptr, w + 1, mask)
    _add_store(s2, shared_ptr, out_ptr, w + 2, mask)
    _add_store(s3, shared_ptr, out_ptr, w + 3, mask)


@triton.jit(do_not_specialize=["epoch", "rank"])
def _nvls_reduce_kernel(
    mc_ptr, flag_ptr, st_ptr, epoch, rank, shared_ptr, out_ptr, nvec,
    WORLD: tl.constexpr, PIECES: tl.constexpr, BLOCK: tl.constexpr, SPIN_NS: tl.constexpr = 1000,
):
    """out = shared + sum over ranks of their bf16 rows at the multicast address mc_ptr (int64,
    already offset to this rank's shard); nvec 16-byte vectors.  Waits for every peer's ready
    flag (flag q * PIECES) first."""
    epoch += tl.load(st_ptr)
    for q in tl.static_range(WORLD):
        if q != rank:
            _wait_flag(flag_ptr + q * PIECES, epoch, SPIN_NS)
    v = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    _nvls_reduce_add(mc_ptr, shared_ptr, out_ptr, v, v < nvec)


@triton.jit
def _mc_store_release(addr, val):
    tl.inline_asm_elementwise(
        "multimem.st.release.sys.global.u32 [$1], $2; mov.u32 $0, 0;", "=r,l,r", [addr, val],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit(do_not_specialize=["epoch"])
def _signal_kernel(flag_mc, st_ptr, epoch):
    """Broadcast flag_mc = st[0] + epoch once the preceding kernels on the stream finished
    (McBuffer.signal without the copy-engine round trips around a 4-byte copy)."""
    _mc_store_release(flag_mc, tl.load(st_ptr) + epoch)


@triton.jit(do_not_specialize=["rank", "L"])
def _push_combine_kernel(partial_ptr, lids_ptr, buf_ptr, peer_delta_ptr, rank, L, out_scale,
                         H: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    """Top-k combine of this rank's pairs of token t (as _moe_combine_kernel: bf16(out_scale *
    fp32 sum)), stored straight into row rank * L + t % L of the owning rank's receive buffer
    buf (P2P over NVLink; peer buffer = buf + peer_delta[owner] elements).  Tokens without a
    local pair send nothing: per rank ~(1 - (7/8)^8) of the rows the NVLS reduce moves.
    Consecutive programs cycle through the owners (rank r from r + 1 on), so every owner's
    NVLink ingress takes an even share at any time (in token order all ranks would write to
    the same owner)."""
    p = tl.program_id(1)
    WORLD = tl.num_programs(1) // L
    t = ((p + rank + 1) % WORLD) * L + p // WORLD
    kk = tl.arange(0, TOPK)
    if tl.max(tl.load(lids_ptr + t * TOPK + kk), axis=0) < 0:
        return
    h = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        slot = t * TOPK + k
        is_local = tl.load(lids_ptr + slot) >= 0
        total += tl.load(partial_ptr + slot.to(tl.int64) * H + h, mask=is_local, other=0.0).to(tl.float32)
    owner = t // L
    # peer_delta is a multiple of 16 elements (McBuffer); spelled out for 16-byte stores.
    off = tl.load(peer_delta_ptr + owner) // 16 * 16 + (rank * L + t - owner * L).to(tl.int64) * H
    tl.store(buf_ptr + off + h, (total * out_scale).to(buf_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["epoch", "rank", "L", "ut"])
def _push_reduce_kernel(
    buf_ptr, packed_ptr, mv_ptr, flag_ptr, st_ptr, epoch, rank, L, ut, shared_ptr, out_ptr,
    H: tl.constexpr, TOPK: tl.constexpr, E_OWN: tl.constexpr, WORLD: tl.constexpr, PIECES: tl.constexpr,
    MOVES: tl.constexpr, R: tl.constexpr, SPIN_NS: tl.constexpr = 1000,
):
    """out[i] = bf16(bf16(fp32 sum over the ranks q holding a pair of token rank * L + i of
    buf[q * L + i]) + shared[i]) once every rank's _push_combine_kernel finished (flag
    q * PIECES).  The holders follow from the gathered top-k (packed [T, 2 * TOPK], pad rows
    routed to expert E_OWN * WORLD) and the replica moves exactly as in _unpack_kernel."""
    epoch += tl.load(st_ptr)
    for q in tl.static_range(WORLD):
        if q != rank:
            _wait_flag(flag_ptr + q * PIECES, epoch, SPIN_NS)
    i = tl.program_id(0) * R + tl.arange(0, R)
    rmask = i < L
    t = rank * L + i
    kk = tl.arange(0, TOPK)
    gid = tl.load(packed_ptr + t[:, None] * (2 * TOPK) + kk[None, :], mask=rmask[:, None], other=E_OWN * WORLD)
    dest = gid // E_OWN
    if MOVES > 0:
        u = (t // ut)[:, None]
        for j in tl.static_range(MOVES):
            hit = ((gid == tl.load(mv_ptr + j)) & (u >= tl.load(mv_ptr + MOVES + j))
                   & (u < tl.load(mv_ptr + 2 * MOVES + j)))
            dest = tl.where(hit, tl.load(mv_ptr + 3 * MOVES + j), dest)
    h = tl.arange(0, H)
    total = tl.zeros([R, H], dtype=tl.float32)
    for q in tl.static_range(WORLD):
        has = tl.max((dest == q).to(tl.int32), axis=1) > 0
        total += tl.load(buf_ptr + (q * L + i).to(tl.int64)[:, None] * H + h[None, :], mask=has[:, None],
                         other=0.0).to(tl.float32)
    offs = i.to(tl.int64)[:, None] * H + h[None, :]
    sh = tl.load(shared_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (total.to(out_ptr.dtype.element_ty).to(tl.float32) + sh).to(out_ptr.dtype.element_ty),
             mask=rmask[:, None])


@triton.jit(do_not_specialize=["epoch", "rank"])
def _gather_tail_kernel(
    ids_ptr, partial_ptr, peer_delta_ptr, flag_ptr, flags_mc, expected_ptr, shared_ptr, out_ptr, st_ptr, epoch, rank,
    L, out_scale, ts_ptr,
    H: tl.constexpr, TOPK: tl.constexpr, E_LOCAL: tl.constexpr, WORLD: tl.constexpr, PIECES: tl.constexpr,
    ROWS: tl.constexpr, TS: tl.constexpr = False, SPIN_NS: tl.constexpr = 1000,
):
    """Persistent gather-combine of this rank's rows, piece by piece, next to the down GEMM
    (``UTU_OPT_MEGAMOE_TAIL=gather``).  Each rank's outbound NVLink traffic is proportional
    to the pairs it holds, so this loses to the reduce tail under imbalanced routing.

    Every rank's down GEMM writes its pairs into its symmetric partial buffer (row = pair id
    t * TOPK + k) and broadcasts flag[q * PIECES + p] once all pairs of piece p are written
    (pieces without local pairs: flagged here).  For its rows of piece p, a rank then reads
    the TOPK pair rows straight from the owning ranks (P2P over NVLink) and writes
    out = bf16(bf16(out_scale * sum_k fp32 partial) + shared).  Peer rows are addressed as
    partial_ptr + peer_delta[q] (elements) so the loads keep their 16-byte vectorization."""
    epoch += tl.load(st_ptr)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if pid == 0:
        for s in tl.static_range(PIECES):
            if tl.load(expected_ptr + s) == 0:
                _mc_store_release(flags_mc + 4 * (rank * PIECES + s), epoch)
    h = tl.arange(0, H)
    if TS:
        _stamp(ts_ptr, pid, nprog, 0)
    for p in tl.static_range(PIECES):
        r0 = (p * L + PIECES - 1) // PIECES
        r1 = ((p + 1) * L + PIECES - 1) // PIECES
        for q in tl.static_range(WORLD):
            _wait_flag_cta(flag_ptr + q * PIECES + p, epoch, SPIN_NS)
        if TS:
            _stamp(ts_ptr, pid, nprog, 1 + 2 * p)
        for i0 in range(r0 + pid * ROWS, r1, nprog * ROWS):
            i = i0 + tl.arange(0, ROWS)
            rmask = i < r1
            t = (rank * L + i).to(tl.int64)
            total = tl.zeros([ROWS, H], dtype=tl.float32)
            for k in tl.static_range(TOPK):
                e = tl.load(ids_ptr + i * TOPK + k, mask=rmask, other=0)
                off = tl.load(peer_delta_ptr + e // E_LOCAL, mask=rmask, other=0) + (t * TOPK + k) * H
                off = tl.multiple_of(off, 8)
                total += tl.load(partial_ptr + off[:, None] + h[None, :], mask=rmask[:, None], other=0.0,
                                 cache_modifier=".cg").to(tl.float32)
            routed = (total * out_scale).to(tl.bfloat16).to(tl.float32)
            offs = i[:, None].to(tl.int64) * H + h[None, :]
            sh = tl.load(shared_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)
            tl.store(out_ptr + offs, (routed + sh).to(out_ptr.dtype.element_ty), mask=rmask[:, None])
        if TS:
            tl.debug_barrier()
            _stamp(ts_ptr, pid, nprog, 2 + 2 * p)


@triton.jit(do_not_specialize=["epoch", "rank"])
def _reduce_tail_kernel(
    nloc_ptr, routed_ptr, mc_routed, done_ptr, expected_ptr, zdone_ptr, flag_ptr, flags_mc, shared_ptr, out_ptr,
    st_ptr, epoch, rank, L, num_pid_n, ts_ptr,
    H: tl.constexpr, WORLD: tl.constexpr, PIECES: tl.constexpr, ZROWS: tl.constexpr, BLOCK_V: tl.constexpr,
    TS: tl.constexpr = False, SPIN_NS: tl.constexpr = 1000,
):
    """Persistent reduce-scatter next to the down GEMM, whose epilogue does the top-k combine
    into the symmetric routed buffer (COMBINE) and counts finished tiles per piece.

    Piece p = rows ceil(p * L / PIECES) ... of every source.  CTA 0 broadcasts
    flag[rank * PIECES + p] once the down GEMM finished every block holding pairs of piece p
    (and the zero rows are written).  The other CTAs first zero the routed rows of tokens
    without a local pair, then per piece wait for every rank's flag and pull this rank's rows
    through NVLS (fp32 accumulation) + shared -> out.  Every rank sends one row per token
    whatever the routing."""
    epoch += tl.load(st_ptr)
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if TS:
        _stamp(ts_ptr, pid, nprog, 0)
    if pid == 0:
        _wait_flag_cta(zdone_ptr, nprog - 1, SPIN_NS)
        for p in tl.static_range(PIECES):
            _wait_flag_cta(done_ptr + p, tl.load(expected_ptr + p) * num_pid_n, SPIN_NS)
            if TS:
                _stamp(ts_ptr, pid, nprog, 1 + 3 * p)
            _mc_store_release(flags_mc + 4 * (rank * PIECES + p), epoch)
    else:
        rid = pid - 1
        nred = nprog - 1
        h = tl.arange(0, H)
        for t0 in range(rid * ZROWS, WORLD * L, nred * ZROWS):
            t = t0 + tl.arange(0, ZROWS)
            z = tl.load(nloc_ptr + t, mask=t < WORLD * L, other=1) == 0
            tl.store(routed_ptr + t[:, None].to(tl.int64) * H + h[None, :],
                     tl.zeros((ZROWS, H), dtype=routed_ptr.dtype.element_ty), mask=z[:, None])
        tl.debug_barrier()
        tl.atomic_add(zdone_ptr, 1, sem="release", scope="gpu")
        mc = mc_routed + (rank * L * H) * 2
        for p in tl.static_range(PIECES):
            r0 = (p * L + PIECES - 1) // PIECES
            rows = ((p + 1) * L + PIECES - 1) // PIECES - r0
            for q in tl.static_range(WORLD):
                _wait_flag_cta(flag_ptr + q * PIECES + p, epoch, SPIN_NS)
            if TS:
                _stamp(ts_ptr, pid, nprog, 2 + 3 * p)
            nvec = rows * H // 8
            base = (r0 * H) // 8
            for v0 in range(rid * BLOCK_V, nvec, nred * BLOCK_V):
                v = base + v0 + tl.arange(0, BLOCK_V)
                _nvls_reduce_add(mc, shared_ptr, out_ptr, v, v < base + nvec)
            if TS:
                tl.debug_barrier()
                _stamp(ts_ptr, pid, nprog, 3 + 3 * p)


@triton.jit
def _stamp(ts_ptr, pid, nprog, slot):
    """Debug: ts[slot, pid] = %globaltimer (ns)."""
    t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [pid], dtype=tl.int64, is_pure=False, pack=1)
    tl.store(ts_ptr + slot * nprog + pid, t)


_push_topk = _Launcher(_push_topk_kernel)
_plan = _Launcher(_plan_kernel)
_pull = _Launcher(_pull_kernel)
_unpack = _Launcher(_unpack_kernel)
_layout = _Launcher(_layout_kernel)
_gemm = _Launcher(_gemm_kernel)
_situ = _Launcher(_situ_sorted_kernel)
_combine = _Launcher(_moe_combine_kernel)
_nvls_reduce = _Launcher(_nvls_reduce_kernel)
_signal = _Launcher(_signal_kernel)
_push_combine = _Launcher(_push_combine_kernel)
_push_reduce = _Launcher(_push_reduce_kernel)
# Resident next to the down GEMM: without the full shared-memory carveout an SM hosting a
# tail CTA (no shared memory) cannot take a down-GEMM CTA, and a full-SM tail grid deadlocks.
_gather_tail = _Launcher(_gather_tail_kernel, carveout=100)
_reduce_tail = _Launcher(_reduce_tail_kernel, carveout=100)

_PAIR_BLOCK = 1024
_PUSH_BLOCK = 4096
# Gate/up GEMM tile grouping in the (last piece, expert) block order; larger groups wait on
# later pieces (4K: 330 -> 305 us per layer, tools/bench_megamoe.py GPU_ONLY=1).
_UP_GROUP_M = int(os.environ.get("UTU_OPT_MEGAMOE_UP_GROUP_M", "4"))
_RED_BLOCK = 1024
# Down GEMM with TMA loads of a sorted-layout act (no tail, BLOCK_M 128): 16K 146 -> 113 us
# per layer, bitwise equal (tools/bench_moe_down.py).
_DOWN_TMA = os.environ.get("UTU_OPT_MEGAMOE_DOWN_TMA", "1").strip().lower() not in ("0", "false", "off", "")
_DOWN_TMA_CONFIG = dict(BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, num_warps=4, num_stages=3)
# No tail: combine + P2P push of the non-empty token rows to their owner + local reduce
# (_push_combine_kernel / _push_reduce_kernel) instead of combine + NVLS reduce.
PUSH = os.environ.get("UTU_OPT_MEGAMOE_PUSH", "0").strip().lower() not in ("0", "false", "off", "")
_PUSH_ROWS = 2
# 0 (default: separate combine + NVLS reduce after the down GEMM) | reduce | gather.  Both
# tails lose to 0 under imbalanced routing (16K bench, rank load max/mean 1.16).
TAIL = os.environ.get("UTU_OPT_MEGAMOE_TAIL", "0")
if TAIL in ("0", "off", "none", ""):
    TAIL = None
# Tail grid (0 = SM count - 4): the tail CTAs stay resident next to the down GEMM, so a few
# SMs are left without one -- the down GEMM always has room even if a tail CTA and a GEMM
# CTA do not fit on one SM (otherwise: deadlock).
TAIL_PROGRAMS = int(os.environ.get("UTU_OPT_MEGAMOE_TAIL_PROGRAMS", "0"))
# Share of the reduce tail CTAs that combine (the rest pull the NVLS reduce).
TAIL_COMB_FRAC = float(os.environ.get("UTU_OPT_MEGAMOE_TAIL_COMB_FRAC", "0.33"))
TAIL_ROWS = int(os.environ.get("UTU_OPT_MEGAMOE_TAIL_ROWS", "2"))
TAIL_WARPS = int(os.environ.get("UTU_OPT_MEGAMOE_TAIL_WARPS", "4"))
TAIL_MAXNREG = int(os.environ.get("UTU_OPT_MEGAMOE_TAIL_MAXNREG", "0"))
_TAIL_BLOCK_V = int(os.environ.get("UTU_OPT_MEGAMOE_TAIL_BLOCK_V", "1024"))
# Debug: per-CTA %globaltimer stamps of the tail phases of the last call -> last_tail_ts.
TAIL_TS = os.environ.get("UTU_OPT_MEGAMOE_TAIL_TS") == "1"
last_tail_ts = None
_workspaces = {}
_tail_streams = {}
_replicas = {}
# Replica plan (UTU_OPT_MEGAMOE_EPLB): token units per call, greedy moves, smallest move and
# the cost charged to a new replica's rank (its weight pull), both in (token, expert) pairs.
EPLB_UNITS = 64
EPLB_MOVES = 16
EPLB_MIN_MOVE = int(os.environ.get("UTU_OPT_MEGAMOE_EPLB_MIN_MOVE", "512"))
EPLB_COPY_COST = int(os.environ.get("UTU_OPT_MEGAMOE_EPLB_COPY_COST", "1024"))
# Extra load charged to rank 0, in percent of the mean rank load: it owns the multicast buffers,
# and its SM-issued multicast copies slow its kernels down every MoE layer.
EPLB_RANK0_PCT = int(os.environ.get("UTU_OPT_MEGAMOE_EPLB_RANK0_PCT", "0"))
_PULL_BLOCK = 1024
_PULL_ITERS = 8


@functools.cache
def _min_rows():
    """Multicast buffers start at the longest prefill graph length: growing them drops every
    captured graph (utu_smfree._get)."""
    from . import utu_graph, utu_opt

    return max(utu_graph.TOKENS) if utu_opt.PREFILL_GRAPH else 0


def _workspace(n, topk, e_local, pieces, block_m, npn, device, nhist=0):
    """Small plan tensors, reused across layers (stream-ordered on the compute stream).
    ``cnt`` = [expert x piece counts | unpack ticket | done[P] | expected[P] | tail tickets[P] |
    replica histogram + ticket (nhist)], zeroed by the top-k push kernel every call."""
    key = (n, topk, e_local, pieces, block_m, npn, nhist, torch.device(device).index)
    ws = _workspaces.get(key)
    if ws is None:
        max_blocks = triton.cdiv(n, block_m) + e_local
        i32 = dict(dtype=torch.int32, device=device)
        ncnt = e_local * pieces + 1
        cnt = torch.empty(ncnt + 3 * pieces + nhist, **i32)
        ws = dict(
            lids=torch.empty(n, **i32), rw=torch.empty(n, dtype=torch.float32, device=device),
            cnt=cnt, done=cnt[ncnt:ncnt + pieces], expected=cnt[ncnt + pieces:ncnt + 2 * pieces],
            tick=cnt[ncnt + 2 * pieces:ncnt + 3 * pieces], hist=cnt[ncnt + 3 * pieces:],
            base=torch.empty(e_local * pieces, **i32),
            num_post_pad=torch.empty(1, **i32), sorted_ids=torch.empty(max_blocks * block_m, **i32),
            expert_ids=torch.empty(max_blocks, **i32), block_piece=torch.empty(max_blocks, **i32),
            block_order=torch.empty(max_blocks, **i32), block_first=torch.empty(max_blocks, **i32),
            nloc=torch.empty(n // topk, **i32), arrive=torch.empty(n // topk * npn, **i32), max_blocks=max_blocks,
        )
        _workspaces[key] = ws
    return ws


@functools.cache
def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _tail_stream(device):
    idx = torch.device(device).index
    s = _tail_streams.get(idx)
    if s is None:
        s = _tail_streams[idx] = torch.cuda.Stream(device=device, priority=-1)
    return s


def _pull_stream(device):
    key = ("pull", torch.device(device).index)
    s = _tail_streams.get(key)
    if s is None:
        s = _tail_streams[key] = torch.cuda.Stream(device=device, priority=-1)
    return s


def _replica_buffers(w13, w2, slots):
    """Per-device replica slots [slots, ...] of w13 / w2, shared by all layers (every use is
    stream-ordered on the compute stream)."""
    key = (w13.device.index, slots, tuple(w13.shape[1:]), tuple(w2.shape[1:]), w13.dtype)
    r = _replicas.get(key)
    if r is None:
        r = _replicas[key] = (w13.new_empty((slots, *w13.shape[1:])), w2.new_empty((slots, *w2.shape[1:])))
    return r


def share_expert_weights(experts, group_name, rank):
    """Collective: move every module's routed w13 / w2 into one symmetric buffer (so peers can
    read them) and set module._utu_peers = ([world] byte addresses of w13 per rank, same for
    w2).  Run before the KV pool is sized; the old storages are released."""
    import torch.distributed._symmetric_memory as symm_mem

    params = [p for m in experts for p in (m.w13_weight, m.w2_weight)]
    align = 128
    offs, total = [], 0
    for p in params:
        assert p.is_contiguous()
        offs.append(total)
        total += -(-p.numel() // align) * align
    device = params[0].device
    symm_mem.enable_symm_mem_for_group(group_name)
    buf = symm_mem.empty(total, dtype=params[0].dtype, device=device)
    handle = symm_mem.rendezvous(buf, group_name)
    ptrs = list(handle.buffer_ptrs)
    esize = buf.element_size()
    for p, o in zip(params, offs):
        v = buf[o:o + p.numel()].view(p.shape)
        v.copy_(p.data)
        p.data = v
    for i, m in enumerate(experts):
        m._utu_peers = tuple(
            torch.tensor([q + offs[2 * i + j] * esize for q in ptrs], dtype=torch.int64, device=device)
            for j in (0, 1)
        )
    torch.cuda.synchronize(device)
    handle.barrier(channel=0)
    torch.cuda.empty_cache()
    return total * esize


def _launch_down_tma(act, w, c, ws, n, block_m, w_rep=None, rep_done=None, rep_target=0):
    """Down GEMM through _down_tma_kernel; ``act`` in the sorted layout ([max_blocks * block_m, I])."""
    e, n_out, k = w.shape
    assert w.is_contiguous() and (w_rep is None or w_rep.is_contiguous())
    assert n_out % _DOWN_TMA_CONFIG["BLOCK_SIZE_N"] == 0 and k % _DOWN_TMA_CONFIG["BLOCK_SIZE_K"] == 0
    _down_tma_kernel[(ws["max_blocks"] * (n_out // _DOWN_TMA_CONFIG["BLOCK_SIZE_N"]),)](
        TensorDescriptor.from_tensor(act, [block_m, _DOWN_TMA_CONFIG["BLOCK_SIZE_K"]]),
        w, w if w_rep is None else w_rep,
        c, ws["rw"], ws["sorted_ids"], ws["expert_ids"], ws["num_post_pad"],
        ws["cnt"] if rep_done is None else rep_done, rep_target, n, n_out, k, c.stride(0),
        REP_FROM=0 if w_rep is None else e, BLOCK_SIZE_M=block_m, **_DOWN_TMA_CONFIG,
    )


def _launch_gemm(a, w, c, ws, n, config, a_div, ordered, wait, mul_routed_weight, ex_x, rank, world, pieces,
                 done=0, ex_done=None, routed=None, out_scale=1.0, w_rep=None, rep_done=None, rep_target=0,
                 out_sorted=False):
    """done: 1 = count finished tiles per piece, 2 = also broadcast completion flags into
    ex_done's flags.  routed: top-k combine into it in the epilogue.  w_rep: replica slots,
    local experts >= w.shape[0], read once rep_done reaches rep_target.  out_sorted: c rows
    in the sorted layout ([max_blocks * BLOCK_M, N])."""
    _, n_out, k = w.shape
    assert k % config["BLOCK_SIZE_K"] == 0
    grid = (ws["max_blocks"] * triton.cdiv(n_out, config["BLOCK_SIZE_N"]),)
    _gemm(
        grid, a, w, w if w_rep is None else w_rep, c, ws["rw"], ws["sorted_ids"], ws["expert_ids"], ws["block_piece"], ws["block_order"],
        ws["block_first"], ws["done"], ws["expected"], ex_done.flags_mc if ex_done else 0,
        ex_done.st if ex_done else ex_x.st, ex_done.epoch if ex_done else 0, ws["num_post_pad"], ex_x.flags, ex_x.st,
        ex_x.epoch, rank, n_out, k, n, a.stride(0),
        w.stride(0), w.stride(1), c.stride(0), ws["lids"], ws["nloc"], ws["arrive"],
        routed if routed is not None else c, float(out_scale), ws["cnt"] if rep_done is None else rep_done,
        rep_target, A_DIV=a_div, WORLD=world, PIECES=pieces,
        ORDERED=ordered, WAIT=wait, DONE=done, COMBINE=routed is not None, TOPK=n // ws["nloc"].numel(),
        MUL_ROUTED_WEIGHT=mul_routed_weight, REP_FROM=0 if w_rep is None else w.shape[0], OUT_SORTED=out_sorted,
        **config,
    )


def forward(
    x: torch.Tensor,
    route_fn,
    shared_fn,
    w13: torch.Tensor,
    w2: torch.Tensor,
    expert_offset: int,
    beta: float,
    linear_beta,
    out_scale: float,
    group_name: str,
    world: int,
    rank: int,
    up_config=None,
    down_config=None,
    overlap: bool = True,
    pieces: int | None = None,
    peers=None,
    slots: int = 0,
    rows=None,
) -> torch.Tensor:
    """SP MoE sub-layer on this rank's shard x [L, H] -> reduced output shard [L, H].

    ``route_fn(x) -> (topk_weights [L, k], topk_ids [L, k])`` (contiguous); ``shared_fn(x)
    -> [L, H]`` with full (not TP-sharded) shared-expert weights.  ``overlap=False`` makes
    every gate/up CTA wait for the whole gather (A/B reference).  ``slots`` > 0 with
    ``peers`` (share_expert_weights): replica plan + weight pull, see _plan_kernel.
    ``rows`` [1] int32 (device): only the first ``rows`` rows of x are routed; the rest
    (pad of a bucketed chunk) get the shared expert only.

    Buffer reuse: the x / top-k receive buffers of round e + 1 are written only after the
    writer finished round e, which waited for every rank's down GEMM (tail) or combine of
    round e, so every rank finished reading round e.  The single partial buffer (tail) of
    round e + 1 is written only after the writer's unpack waited for every rank's top-k of
    round e + 1, pushed after that rank's tail of round e (its last read of partial).
    """
    pieces = pieces or PIECES
    x = x.contiguous()
    L, h = x.shape
    T = world * L
    device = x.device
    e_local, two_i, _ = w13.shape
    i = two_i // 2
    if up_config is None or down_config is None:
        _, up_default, down_default = next(c for c in PREFILL_CONFIGS if T >= c[0])
        up_config = up_config or dict(up_default, GROUP_SIZE_M=min(up_default["GROUP_SIZE_M"], _UP_GROUP_M))
        down_config = down_config or down_default
    down_config = dict(down_config, BLOCK_SIZE_M=up_config["BLOCK_SIZE_M"])
    block_m = up_config["BLOCK_SIZE_M"]

    cap = max(T, _min_rows())
    ex_x = utu_smfree.get_mc_buffer("mm_x", cap, h, x.dtype, world * pieces, group_name, world, rank, device)
    g_x = ex_x.mc_all_gather(x, pieces)
    topk_w, topk_ids = route_fn(x)
    # The gather tail reads topk_ids itself; otherwise the top-k push applies the pad mask.
    if rows is not None and TAIL == "gather":
        pad = torch.arange(L, device=device, dtype=torch.int32).unsqueeze(1) >= rows
        topk_ids = topk_ids.masked_fill(pad, e_local * world)
        rows = None
    topk = topk_ids.shape[1]
    n = T * topk
    ex_topk = utu_smfree.get_mc_buffer("mm_topk", cap, 2 * topk, torch.int32, world, group_name, world, rank, device)
    npn = triton.cdiv(h, down_config["BLOCK_SIZE_N"])
    combine = TAIL == "reduce"
    assert not combine or npn & (npn - 1) == 0
    rep = slots > 0 and peers is not None
    n_exp = e_local * world
    e_slots = triton.next_power_of_2(e_local + slots) if rep else e_local
    # [unit x expert counts | expert totals | plan ticket | pull done counter]
    nhist = EPLB_UNITS * n_exp + n_exp + 2 if rep else 0
    assert not rep or TAIL in (None, "reduce")
    ws = _workspace(n, topk, e_slots, pieces, block_m, npn, device, nhist)

    ex_topk.begin()
    push_chunks = triton.cdiv(L * 2 * topk, _PUSH_BLOCK)
    ex_topk.credits += push_chunks
    _push_topk(
        (world, push_chunks), topk_ids, topk_w, ex_topk.buf_ptrs_dev, ex_topk.pad_ptrs_dev, ws["cnt"], ex_topk.epoch,
        rank, ex_topk.rows * ex_topk.hidden, L, ws["cnt"].numel(), topk_ids if rows is None else rows, n_exp,
        TOPK=topk, WORLD=world, BLOCK=_PUSH_BLOCK, MASK=rows is not None, num_warps=4,
    )
    compute = torch.cuda.current_stream()
    grid = (triton.cdiv(n, _PAIR_BLOCK),)
    w13_rep = w2_rep = None
    mv = ws["lids"]
    tok_block = _PAIR_BLOCK // topk
    ut = triton.cdiv(triton.cdiv(T, EPLB_UNITS), tok_block) * tok_block
    rep_done, rep_target = None, 0
    if rep:
        # The plan runs next to the shared expert, the weight pull next to the expert GEMMs
        # (only their replica blocks wait for it).
        ws_rep = ws.get("rep")
        if ws_rep is None:
            ws_rep = ws["rep"] = (torch.empty(5 * EPLB_MOVES, dtype=torch.int32, device=device),
                                  torch.empty(world * slots, dtype=torch.int32, device=device))
        mv, rep_tab = ws_rep
        w13_rep, w2_rep = _replica_buffers(w13, w2, slots)
        rep_done = ws["hist"][-1:]
        side, pull = _tail_stream(device), _pull_stream(device)
        side.wait_stream(compute)
        with torch.cuda.stream(side):
            _plan(
                (world,), ex_topk.buf, ex_topk.flags, ex_topk.st, ex_topk.credits, rank, ws["hist"], mv, rep_tab, n, L,
                ut, EPLB_MIN_MOVE, EPLB_COPY_COST, L * topk * EPLB_RANK0_PCT // 100, TOPK=topk, E=n_exp,
                E_LOCAL=e_local, WORLD=world, U=EPLB_UNITS, S=slots, MOVES=EPLB_MOVES, BLOCK=_PAIR_BLOCK, num_warps=4,
            )
        pull.wait_stream(side)
        with torch.cuda.stream(pull):
            n13 = w13[0].numel() * w13.element_size() // 8
            n2 = w2[0].numel() * w2.element_size() // 8
            chunks13 = triton.cdiv(n13, _PULL_BLOCK * _PULL_ITERS)
            chunks = chunks13 + triton.cdiv(n2, _PULL_BLOCK * _PULL_ITERS)
            rep_target = slots * chunks
            _pull(
                (slots, chunks), rep_tab, peers[0], peers[1], w13_rep.view(torch.int64), w2_rep.view(torch.int64),
                rep_done, rank, n13, n2, chunks13, E_LOCAL=e_local, S=slots, BLOCK=_PULL_BLOCK, ITERS=_PULL_ITERS,
                num_warps=4,
            )
    shared = shared_fn(x)
    if rep:
        compute.wait_stream(side)
    _unpack(
        grid, ex_topk.buf, ex_topk.flags, ex_topk.st, ex_topk.credits, rank, ws["lids"], ws["rw"], ws["cnt"], ws["base"],
        ws["num_post_pad"], ws["nloc"], ws["arrive"], mv, n, expert_offset, L, ut,
        TOPK=topk, E_LOCAL=e_slots, WORLD=world, PIECES=pieces, BLOCK_M=block_m, BLOCK=_PAIR_BLOCK,
        NPN=npn if combine else 0, MOVES=EPLB_MOVES if rep else 0, E_OWN=e_local,
    )
    _layout(
        grid, ws["lids"], ws["cnt"], ws["base"], ws["sorted_ids"], ws["expert_ids"], ws["block_piece"],
        ws["block_order"], ws["block_first"], ws["expected"], n, L, TOPK=topk, E_LOCAL=e_slots, PIECES=pieces,
        BLOCK_M=block_m, BLOCK=_PAIR_BLOCK, BB=triton.next_power_of_2(triton.cdiv(ws["max_blocks"], grid[0])),
    )

    down_tma = _DOWN_TMA and TAIL is None and block_m == 128 and x.dtype == torch.bfloat16
    sorted_ids = ws["sorted_ids"]
    act = torch.empty((sorted_ids.shape[0] if down_tma else n, i), dtype=x.dtype, device=device)
    gate_up = torch.empty((n, two_i), dtype=x.dtype, device=device)
    _launch_gemm(g_x, w13, gate_up, ws, n, up_config, topk, overlap, 1 if overlap else 2, False, ex_x, rank,
                 world, pieces, w_rep=w13_rep, rep_done=rep_done, rep_target=rep_target)
    # 16K: 61 -> 38 us vs the (16, 256, 4 warps) 2-D grid (tools/bench_situ.py).
    _situ(
        (triton.cdiv(sorted_ids.shape[0], 8),), gate_up, act, sorted_ids, ws["num_post_pad"], n, float(beta),
        float(linear_beta) if linear_beta is not None else 1.0,
        I=i, BLOCK_R=8, BLOCK_I=128, HAS_LINEAR_BETA=linear_beta is not None, OUT_SORTED=down_tma, LOOP_I=True,
        num_warps=8,
    )
    del gate_up
    out = torch.empty((L, h), dtype=x.dtype, device=device)

    tail_kw = dict(num_warps=TAIL_WARPS, **({"maxnreg": TAIL_MAXNREG} if TAIL_MAXNREG else {}))
    if TAIL:
        programs = TAIL_PROGRAMS or _num_sms(device) - 4
        global last_tail_ts
        ts = ws["cnt"]
        if TAIL_TS:
            ts = last_tail_ts = torch.zeros((1 + 3 * pieces, programs), dtype=torch.int64, device=device)
        tail = _tail_stream(device)
        tail.wait_stream(compute)
    if TAIL == "reduce":
        partial = torch.empty((n, h), dtype=x.dtype, device=device)
        ex_out = utu_smfree.get_mc_buffer("mm_out", cap, h, x.dtype, world * pieces, group_name, world, rank, device)
        ex_out.begin()
        _launch_gemm(
            act, w2, partial, ws, n, down_config, 1, True, 0, True, ex_x, rank, world, pieces, done=1,
            routed=ex_out.buf, out_scale=out_scale, w_rep=w2_rep, rep_done=rep_done, rep_target=rep_target,
        )
        with torch.cuda.stream(tail):
            _reduce_tail(
                (programs,), ws["nloc"], ex_out.buf, ex_out.buf_mc + ex_out.parity * ex_out.buf_bytes, ws["done"],
                ws["expected"], ws["tick"], ex_out.flags, ex_out.flags_mc, shared.view(torch.int32),
                out.view(torch.int32), ex_out.st, ex_out.epoch, rank, L, npn, ts,
                H=h, WORLD=world, PIECES=pieces, ZROWS=TAIL_ROWS, BLOCK_V=_TAIL_BLOCK_V, TS=TAIL_TS, **tail_kw,
            )
        # partial / shared / out stay alive until the compute stream has joined the tail.
        compute.wait_stream(tail)
    elif TAIL == "gather":
        ex_part = utu_smfree.get_mc_buffer(
            "mm_partial", n, h, x.dtype, world * pieces, group_name, world, rank, device, copies=1
        )
        ex_part.begin()
        _launch_gemm(
            act, w2, ex_part.buf, ws, n, down_config, 1, True, 0, True, ex_x, rank, world, pieces, done=2,
            ex_done=ex_part,
        )
        with torch.cuda.stream(tail):
            _gather_tail(
                (programs,), topk_ids, ex_part.buf, ex_part.peer_delta, ex_part.flags, ex_part.flags_mc,
                ws["expected"], shared, out, ex_part.st, ex_part.epoch, rank, L, float(out_scale), ts,
                H=h, TOPK=topk, E_LOCAL=e_local, WORLD=world, PIECES=pieces, ROWS=TAIL_ROWS, TS=TAIL_TS, **tail_kw,
            )
        compute.wait_stream(tail)
    else:
        partial = torch.empty((n, h), dtype=x.dtype, device=device)
        if down_tma:
            _launch_down_tma(act, w2, partial, ws, n, block_m, w_rep=w2_rep, rep_done=rep_done, rep_target=rep_target)
        else:
            _launch_gemm(act, w2, partial, ws, n, down_config, 1, False, 0, True, ex_x, rank, world, pieces,
                         w_rep=w2_rep, rep_done=rep_done, rep_target=rep_target)
        ex_out = utu_smfree.get_mc_buffer("mm_out", cap, h, x.dtype, world * pieces, group_name, world, rank, device)
        ex_out.begin()
        routed = ex_out.buf[:T]
        block = 1024
        if PUSH:
            # routed: rows q * L + i = rank q's combined row of local token i (P2P stores).
            _push_combine((h // block, T), partial, ws["lids"], routed, ex_out.peer_delta, rank, L, float(out_scale),
                          H=h, TOPK=topk, BLOCK=block, num_warps=4)
        else:
            _combine(
                (h // block, T), partial, ws["lids"], routed, routed, 0, float(out_scale),
                E_LOCAL=e_slots, H=h, TOPK=topk, HAS_SHARED=False, BLOCK=block, num_warps=4,
            )
        _signal((1,), ex_out.flags_mc + 4 * rank * pieces, ex_out.st, ex_out.epoch, num_warps=1)
        if PUSH:
            _push_reduce(
                (triton.cdiv(L, _PUSH_ROWS),), routed, ex_topk.buf, mv, ex_out.flags, ex_out.st, ex_out.epoch, rank, L,
                ut, shared, out, H=h, TOPK=topk, E_OWN=e_local, WORLD=world, PIECES=pieces,
                MOVES=EPLB_MOVES if rep else 0, R=_PUSH_ROWS, num_warps=8,
            )
        else:
            nvec = L * h * x.element_size() // 16
            _nvls_reduce(
                (triton.cdiv(nvec, _RED_BLOCK),), ex_out.buf_mc + ex_out.parity * ex_out.buf_bytes + rank * L * h * 2,
                ex_out.flags, ex_out.st, ex_out.epoch, rank, shared.view(torch.int32), out.view(torch.int32), nvec,
                WORLD=world, PIECES=pieces, BLOCK=_RED_BLOCK, num_warps=4,
            )
    # The comm stream still reads x.
    compute.wait_stream(ex_x.comm)
    if rep:
        compute.wait_stream(pull)
    return out
