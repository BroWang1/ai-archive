# SPDX-License-Identifier: Apache-2.0
"""Piecewise CUDA graphs for the SP layers of long prefill chunks (``UTU_OPT_PREFILL_GRAPH``).

A 16K-token SP forward launches ~2000 kernels, and the Python behind them costs about as much
host time as the GPU needs (~120 ms each), so the GPU only gains if the host does too.  For a
chunk length in ``UTU_OPT_PREFILL_GRAPH_TOKENS`` the SP region (layers sp_start.. plus the
final mix / gather) is captured once as a chain of graphs, split at the attention cores: those
depend on the batch (KV cache, request metadata, prefix lengths) and stay eager.  The model
marks them with ``eager(fn, *tensors)``, which calls ``fn(ctx(), *tensors)``.

Capture runs inside a real forward: at every boundary the open graph is closed and replayed,
fn runs eagerly, its outputs are copied into persistent buffers that the next graph reads, and
the next capture begins.  Replay: copy the region inputs into the captured ones, then graph 0,
core 0, graph 1, ...  All graphs share one memory pool and replay in capture order; a core
keeps only non-owning views of its graph-pool inputs (later graphs may reuse that memory, but
only after the core ran).

Everything inside the graphs must be a function of the token count alone: no host syncs and no
host state that changes from call to call (MegaMoE's flag epochs live on the device, see
``utu_smfree.McBuffer``).
"""

from __future__ import annotations

import logging
import os
from typing import NamedTuple, Optional

import torch

logger = logging.getLogger(__name__)

TOKENS = {
    int(t)
    for t in os.environ.get(
        "UTU_OPT_PREFILL_GRAPH_TOKENS", "1024,2048,3072,4096,5120,6144,7168,8192,10240,12288,14336,16384"
    ).split(",")
    if t.strip()
}
# Eager runs of a token count before it is captured (Triton / symmetric-memory warm-up).
WARMUP = int(os.environ.get("UTU_OPT_PREFILL_GRAPH_WARMUP", "1"))
# Pad other chunk lengths up to the next captured length (utu_sp row layout with a pad tail per shard).
PAD = os.environ.get("UTU_OPT_PREFILL_GRAPH_PAD", "1") == "1"


def bucket(tokens: int) -> Optional[int]:
    """The captured length a ``tokens``-row chunk runs as, or None (eager at its own length)."""
    if tokens in TOKENS:
        return tokens
    if not PAD:
        return None
    return min((t for t in TOKENS if t > tokens), default=None)


class Ctx(NamedTuple):
    positions: torch.Tensor
    forward_batch: object
    zero_allocator: object


_ctx: Optional[Ctx] = None
_capturing: Optional["_Region"] = None
_regions = {}
_seen = {}


def set_ctx(positions, forward_batch, zero_allocator) -> None:
    global _ctx
    _ctx = Ctx(positions, forward_batch, zero_allocator)


def ctx() -> Ctx:
    return _ctx


def eager(fn, *args):
    """``fn(ctx(), *args)``, kept out of the graphs."""
    if _capturing is None:
        return fn(_ctx, *args)
    return _capturing.boundary(fn, args)


def _weak(x):
    if isinstance(x, torch.Tensor):
        from . import utu_smfree

        return utu_smfree.ext().weak_view(x)
    return x


def _clone(x):
    from . import utu_gr

    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, utu_gr.PendingGR):
        return utu_gr.PendingGR(_clone(x.block_output), _clone(x.residual), _clone(x.inject_logits), x.hc, x.hs)
    if isinstance(x, (tuple, list)):
        return type(x)(_clone(v) for v in x)
    assert x is None or isinstance(x, (int, float, bool)), type(x)
    return x


def _copy(dst, src):
    from . import utu_gr

    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, utu_gr.PendingGR):
        _copy(dst.block_output, src.block_output)
        _copy(dst.residual, src.residual)
        _copy(dst.inject_logits, src.inject_logits)
    elif isinstance(dst, (tuple, list)):
        for d, s in zip(dst, src):
            _copy(d, s)


_pool = None


class _Region:
    def __init__(self, tokens: int):
        global _pool
        # Regions never replay concurrently and nothing in a region's pool memory outlives the
        # forward that consumes its output, so all lengths share one pool.
        if _pool is None:
            _pool = torch.cuda.graph_pool_handle()
        self.tokens = tokens
        self.pool = _pool
        self.graphs = []
        self.cores = []
        self.inputs = None
        self.outputs = None
        self._buffers = {}

    def _begin(self) -> None:
        g = torch.cuda.CUDAGraph()
        g.capture_begin(pool=self.pool, capture_error_mode="thread_local")
        self.graphs.append(g)

    def _end(self) -> None:
        g = self.graphs[-1]
        g.capture_end()
        g.replay()

    def _persist(self, out, slot=0):
        """Copy a core's outputs into persistent buffers, shared by every core with the
        same output position / shape / dtype (each is consumed by the next graph)."""
        if out is None:
            return None
        if isinstance(out, tuple):
            return tuple(self._persist(o, i) for i, o in enumerate(out))
        key = (slot, tuple(out.shape), out.dtype)
        buf = self._buffers.get(key)
        if buf is None:
            buf = self._buffers[key] = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        buf.copy_(out)
        return buf

    def boundary(self, fn, args):
        self._end()
        out = self._persist(fn(_ctx, *args))
        self.cores.append((fn, tuple(_weak(a) for a in args), out))
        self._begin()
        return out

    def capture(self, fn, inputs):
        global _capturing
        self.inputs = _clone(inputs)
        _capturing = self
        try:
            self._begin()
            out = fn(self.inputs)
            self._end()
        except BaseException:
            if torch.cuda.is_current_stream_capturing():
                try:
                    self.graphs[-1].capture_end()
                except Exception:  # noqa: BLE001 - already failing
                    pass
            raise
        finally:
            _capturing = None
        self.outputs = out
        logger.info(
            "UTU prefill graph: captured %d tokens as %d graphs + %d eager cores", self.tokens, len(self.graphs),
            len(self.cores),
        )
        return out

    def replay(self, inputs):
        _copy(self.inputs, inputs)
        for g, (fn, args, out) in zip(self.graphs, self.cores):
            g.replay()
            _copy(out, fn(_ctx, *args))
        self.graphs[-1].replay()
        return self.outputs


def invalidate() -> None:
    """Drop every captured region (a buffer they write was reallocated, e.g. a MegaMoE
    exchange grown for a longer chunk); each is captured again on its next call.  Warm-up
    counts stay, so the run that grew the buffer still counts as its length's warm-up."""
    global _pool
    if _regions:
        logger.info("UTU prefill graph: dropping %d captured regions", len(_regions))
    _regions.clear()
    # The allocator releases a private pool once its last graph is gone; the handle cannot
    # be captured into again.
    _pool = None


def run(tokens: int, fn, inputs, variant: int = 0):
    """``fn(inputs)`` (the SP region) eagerly, captured, or replayed.  ``variant`` keys
    batch-dependent structure the token count does not determine (KDA CP)."""
    key = (tokens, variant)
    region = _regions.get(key)
    if region is not None:
        return region.replay(inputs)
    if tokens not in TOKENS:
        return fn(inputs)
    if torch.cuda.current_stream() == torch.cuda.default_stream():
        if key not in _seen:
            logger.warning("UTU prefill graph: forward runs on the default stream, not capturing")
            _seen[key] = 0
        return fn(inputs)
    n = _seen[key] = _seen.get(key, 0) + 1
    if n <= WARMUP:
        return fn(inputs)
    region = _Region(tokens)
    out = region.capture(fn, inputs)
    _regions[key] = region
    return out
