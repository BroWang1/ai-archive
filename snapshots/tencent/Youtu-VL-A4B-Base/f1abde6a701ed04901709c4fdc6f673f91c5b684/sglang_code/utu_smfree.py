"""SM-free sequence-parallel exchange (copy engines + stream memory operations).

See csrc/utu_smfree.cpp for the flag protocol.  A round of an ``Exchange`` is
``begin`` -> ``send`` (any number of times) -> ``wait`` for the sources a
consumer needs.  Rounds alternate between two receive buffers.  Reuse is safe
without a release handshake as long as every rank waits for *all* peers'
chunks of round e before it sends round e + 1 of the same exchange: a peer's
round e chunk is sent only after that peer finished reading its round e - 1
buffer (stream order), so a round e + 1 write cannot hit a buffer still in use.
"""

import functools
import os
from pathlib import Path

import torch
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl

_CSRC = Path(__file__).resolve().parent / "csrc"
CHAIN = os.environ.get("UTU_OPT_SMFREE_CHAIN", "1").strip().lower() not in ("0", "false", "off", "")


@functools.cache
def ext():
    from torch.utils.cpp_extension import load

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    return load(
        name="utu_smfree",
        sources=[str(_CSRC / "utu_smfree.cpp")],
        extra_include_paths=[f"{cuda_home}/include"],
        extra_ldflags=[f"-L{cuda_home}/lib64", "-lcuda", "-lcudart"],
        extra_cflags=["-O2"],
        verbose=False,
    )


_comm_streams = {}


def comm_stream(device) -> torch.cuda.Stream:
    key = torch.device(device).index
    if key not in _comm_streams:
        _comm_streams[key] = torch.cuda.Stream(device=device, priority=-1)
    return _comm_streams[key]


class Exchange:
    """Two symmetric receive buffers of ``rows`` x ``hidden`` plus a flag pad.

    Collective to construct (symmetric-memory rendezvous on ``group_name``).
    """

    def __init__(self, rows, hidden, dtype, group_name, world, rank, device):
        self.world, self.rank, self.rows, self.hidden, self.dtype = world, rank, rows, hidden, dtype
        symm_mem.enable_symm_mem_for_group(group_name)
        self.bufs = symm_mem.empty(2, rows, hidden, device=device, dtype=dtype)
        hb = symm_mem.rendezvous(self.bufs, group_name)
        self.flags = symm_mem.empty(2 * world, device=device, dtype=torch.int32)
        self.flags.zero_()
        hf = symm_mem.rendezvous(self.flags, group_name)
        torch.cuda.synchronize(device)
        hf.barrier(channel=0)
        self.buf_ptrs = list(hb.buffer_ptrs)
        self.pad_ptrs = list(hf.buffer_ptrs)
        # Peer addresses for SM-side pushes (utu_megamoe).
        self.buf_ptrs_dev = torch.tensor(self.buf_ptrs, dtype=torch.int64, device=device)
        self.pad_ptrs_dev = torch.tensor(self.pad_ptrs, dtype=torch.int64, device=device)
        self.row_bytes = hidden * self.bufs.element_size()
        self.comm = comm_stream(device)
        self.epoch = 0
        ext()

    def begin(self):
        self.epoch += 1

    @property
    def buf(self):
        """This round's receive buffer."""
        return self.bufs[self.epoch % 2]

    def send(self, dests, srcs, row_offsets, chain=False):
        """srcs[i] (contiguous rows) -> dests[i]'s buffer at row_offsets[i], on the comm stream."""
        base = (self.epoch % 2) * self.rows
        ext().send(
            self.pad_ptrs, self.rank, self.world, self.epoch, torch.cuda.current_stream().cuda_stream,
            self.comm.cuda_stream, list(dests),
            [self.buf_ptrs[d] + (base + o) * self.row_bytes for d, o in zip(dests, row_offsets)],
            [s.data_ptr() for s in srcs], [s.numel() * s.element_size() for s in srcs], chain,
        )

    def wait(self, srcs, stream=None):
        """Stream-order wait until every rank in srcs delivered this round's chunk."""
        stream = stream or torch.cuda.current_stream()
        base = self.pad_ptrs[self.rank]
        ext().stream_wait_geq(stream.cuda_stream, [base + 4 * q for q in srcs], self.epoch)

    def all_gather(self, shard, arrival_order=False):
        """Push this rank's shard to every rank; returns the [world * L, hidden] view.

        Natural layout: chunk p = rank p.  Arrival layout: chunk k = rank
        (rank - k) % world, i.e. own shard first, then in the order pushes land.
        """
        L, w, r = shard.shape[0], self.world, self.rank
        assert shard.is_contiguous() and w * L <= self.rows
        self.begin()
        dests = [(r + k) % w for k in range(1, w)]
        offs = [((d - r) % w if arrival_order else r) * L for d in dests]
        self.send(dests, [shard] * (w - 1), offs, chain=CHAIN)
        own = 0 if arrival_order else r
        out = self.buf[: w * L]
        out[own * L:(own + 1) * L].copy_(shard)
        return out

    def source_of_slot(self, k):
        return (self.rank - k) % self.world


class McBuffer:
    """`copies` (epoch parity) symmetric [rows, hidden] buffers and nflags int32 flags, with
    their NVLS multicast addresses; collective to construct."""

    def __init__(self, rows, hidden, dtype, nflags, group_name, world, rank, device, copies=2):
        self.world, self.rank, self.rows, self.hidden, self.dtype = world, rank, rows, hidden, dtype
        self.copies = copies
        symm_mem.enable_symm_mem_for_group(group_name)
        self.bufs = symm_mem.empty(copies, rows, hidden, device=device, dtype=dtype)
        hb = symm_mem.rendezvous(self.bufs, group_name)
        self.flags = symm_mem.empty(nflags, device=device, dtype=torch.int32)
        self.flags.zero_()
        hf = symm_mem.rendezvous(self.flags, group_name)
        assert hb.multicast_ptr and hf.multicast_ptr, "NVLS multicast unavailable"
        torch.cuda.synchronize(device)
        hf.barrier(channel=0)
        self.buf_mc, self.flags_mc = hb.multicast_ptr, hf.multicast_ptr
        self.buf_ptrs_dev = torch.tensor(list(hb.buffer_ptrs), dtype=torch.int64, device=device)
        self.pad_ptrs_dev = torch.tensor(list(hf.buffer_ptrs), dtype=torch.int64, device=device)
        # Peer buffer q = own buffer + peer_delta[q] elements.
        esize = self.bufs.element_size()
        assert all((p - hb.buffer_ptrs[rank]) % (16 * esize) == 0 for p in hb.buffer_ptrs)
        self.peer_delta = (self.buf_ptrs_dev - hb.buffer_ptrs[rank]) // esize
        # Device-side epoch state: st[0] = epoch base, st[1] = credit base, st[2 + k] =
        # st[0] + k.  Host counters (epoch, credits) restart at 0 every SP forward
        # (end_forward folds them into the bases), kernels add the bases, and the copy
        # engine broadcasts flags from the st[2 + k] table, so a forward issues the same
        # launches every time and can be replayed as a CUDA graph (utu_graph).
        self.st = torch.arange(-2, MAX_ROUNDS, dtype=torch.int32, device=device)
        self.st[:2] = 0
        self.smcopy_cnt = torch.zeros(16, dtype=torch.int32, device=device)
        self.buf_bytes = rows * hidden * self.bufs.element_size()
        self.comm = comm_stream(device)
        self.epoch = 0
        # Running total for counting flags (each sender adds its chunk count per round).
        self.credits = 0
        ext()

    def begin(self):
        if self.epoch + 1 >= MAX_ROUNDS:
            self.advance()
        self.epoch += 1

    def stage(self, epoch=None):
        """Device address holding the full value of `epoch` (default: this round's)."""
        return self.st.data_ptr() + 4 * (2 + (self.epoch if epoch is None else epoch))

    def advance(self):
        """Fold the host counters into the device bases (stream-ordered on the current
        stream, after every copy-engine read of the table: callers join the comm stream
        first).  Every rank must call it at the same point of the sequence."""
        if self.epoch or self.credits:
            _advance_kernel[(1,)](self.st, self.epoch, self.credits, self.st.numel() - 2, BLOCK=1024)
            self.epoch = self.credits = 0

    @property
    def parity(self):
        return self.epoch % self.copies

    @property
    def buf(self):
        return self.bufs[self.parity]

    def mc_all_gather(self, shard, pieces):
        """Copy-engine broadcast of shard (rows rank * L ...) in `pieces` row pieces (piece of
        row i is i * pieces // L); flag rank * pieces + p is set on every rank once piece p
        landed.  Returns the [W * L, H] view."""
        L = shard.shape[0]
        assert shard.is_contiguous() and self.world * L <= self.rows
        self.begin()
        row_bytes = shard[0].numel() * shard.element_size()
        bounds = [-(-p * L // pieces) * row_bytes for p in range(pieces + 1)]
        if self.rank == 0 and MC_SMCOPY_CTAS > 0 and row_bytes % 16 == 0 and pieces <= self.smcopy_cnt.numel():
            # The multicast object belongs to rank 0, where a captured cudaMemcpyAsync into it
            # becomes a 512-CTA copy kernel that starves the compute stream for the whole
            # (NVLS-ingress-bound) transfer; a few CTAs reach the same rate.  One launch for
            # all pieces that also posts the flags: a kernel queued behind it would need a
            # free SM while consumers already spin on every SM waiting for this data.
            self.comm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.comm):
                _mc_copy_kernel[(MC_SMCOPY_CTAS,)](
                    self.buf_mc + self.parity * self.buf_bytes + self.rank * L * row_bytes, shard.view(-1).view(torch.int32),
                    row_bytes // 4, L, self.pad_ptrs_dev, self.rank * pieces, self.st[2 + self.epoch:], self.smcopy_cnt,
                    PIECES=pieces, WORLD=self.world, BLOCK=2048, num_warps=4)
            return self.buf[: self.world * L]
        ext().mc_copy(
            torch.cuda.current_stream().cuda_stream, self.comm.cuda_stream,
            self.buf_mc + self.parity * self.buf_bytes + self.rank * L * row_bytes, shard.data_ptr(), bounds,
            self.stage(), self.flags_mc + 4 * self.rank * pieces,
        )
        return self.buf[: self.world * L]

    def signal(self, index, stream=None):
        """Broadcast flags[index] = epoch after the work queued so far on stream."""
        stream = stream or torch.cuda.current_stream()
        ext().mc_signal(stream.cuda_stream, self.stage(), self.flags_mc + 4 * index)


MAX_ROUNDS = 1024
MC_SMCOPY_CTAS = int(os.environ.get("UTU_OPT_MC_SMCOPY", "0"))


@triton.jit
def _mc_copy_kernel(dst_addr, src_ptr, row_elems, L, pads_ptr, flag_base, stage_ptr, cnt_ptr,
                    PIECES: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr):
    """Rows [ceil(p L / PIECES), ceil((p + 1) L / PIECES)) of src -> multicast dst for each piece p, then
    flags[flag_base + p] = *stage_ptr on every rank (release after all CTAs' stores of the piece)."""
    dst = dst_addr.to(tl.pointer_type(tl.int32))
    nprog = tl.num_programs(0)
    for p in tl.static_range(PIECES):
        b0 = (p * L + PIECES - 1) // PIECES * row_elems
        b1 = ((p + 1) * L + PIECES - 1) // PIECES * row_elems
        for off in range(b0 + tl.program_id(0) * BLOCK, b1, nprog * BLOCK):
            i = off + tl.arange(0, BLOCK)
            m = i < b1
            tl.store(dst + i, tl.load(src_ptr + i, mask=m), mask=m)
        tl.debug_barrier()
        if tl.atomic_add(cnt_ptr + p, 1, sem="acq_rel", scope="sys") == nprog - 1:
            tl.store(cnt_ptr + p, 0)
            v = tl.load(stage_ptr)
            for q in tl.static_range(WORLD):
                pad = tl.load(pads_ptr + q).to(tl.pointer_type(tl.int32))
                tl.atomic_xchg(pad + flag_base + p, v, sem="release", scope="sys")


@triton.jit(do_not_specialize=["d_epoch", "d_credits"])
def _advance_kernel(st_ptr, d_epoch, d_credits, n, BLOCK: tl.constexpr):
    base = tl.load(st_ptr) + d_epoch
    tl.store(st_ptr, base)
    tl.store(st_ptr + 1, tl.load(st_ptr + 1) + d_credits)
    for off in range(0, n, BLOCK):
        k = off + tl.arange(0, BLOCK)
        tl.store(st_ptr + 2 + k, base + k, mask=k < n)


def end_forward():
    """End of an SP forward: fold every multicast buffer's host epoch counters into its
    device bases, so the next forward starts from host counters 0."""
    for ex in _exchanges.values():
        if isinstance(ex, McBuffer):
            ex.advance()


_exchanges = {}


def _get(name, device, make, fits):
    key = (name, torch.device(device).index)
    ex = _exchanges.get(key)
    if ex is None or not fits(ex):
        if ex is not None:
            from . import utu_graph

            torch.cuda.current_stream().wait_stream(ex.comm)
            torch.cuda.synchronize(device)
            utu_graph.invalidate()
        ex = make()
        _exchanges[key] = ex
    return ex


def get_exchange(name, rows, hidden, dtype, group_name, world, rank, device):
    """Cached per (name, device); grows (collectively) when rows exceed the capacity."""
    return _get(name, device, lambda: Exchange(rows, hidden, dtype, group_name, world, rank, device),
                lambda ex: ex.rows >= rows and ex.hidden == hidden and ex.dtype == dtype)


def get_mc_buffer(name, rows, hidden, dtype, nflags, group_name, world, rank, device, copies=2):
    return _get(name, device, lambda: McBuffer(rows, hidden, dtype, nflags, group_name, world, rank, device, copies),
                lambda ex: ex.rows >= rows and ex.hidden == hidden and ex.dtype == dtype and ex.flags.numel() >= nflags
                and ex.copies == copies)
