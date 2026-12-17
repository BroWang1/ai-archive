"""Multi-CTA greedy argmax over the vocab for SGLang's sampler.

torch's reduce only splits one output across CTAs once a thread would scan
>= 256 values; UTU's 129280-entry vocab is 252.5 values per thread of a
512-thread block, so ``torch.argmax(logits, -1)`` runs on a single CTA
(~28 us per decode step on H200).

Here NB CTAs per row each reduce one chunk; the last CTA (atomic ticket)
merges the partials.  Ties resolve to the lowest index and NaN counts as the
maximum, as in torch.argmax.
"""

import types

import torch
import triton
import triton.language as tl

BLOCK = 1024
NUM_CTAS = 32
MIN_VOCAB = 16384
INT_MAX = 2**31 - 1


@triton.jit
def _argmax_kernel(x_ptr, stride_x, part_v_ptr, part_i_ptr, counter_ptr, out_ptr, V,
                   CHUNK: tl.constexpr, NB: tl.constexpr, NB_POW2: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.program_id(1)
    x = x_ptr + row.to(tl.int64) * stride_x
    best_v = tl.full([BLOCK], float("-inf"), tl.float32)
    best_i = tl.full([BLOCK], 2147483647, tl.int32)
    for off in range(pid * CHUNK, pid * CHUNK + CHUNK, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        valid = offs < V
        v = tl.load(x + offs, mask=valid, other=float("-inf")).to(tl.float32)
        v = tl.where(v != v, float("inf"), v)
        upd = valid & ((v > best_v) | (best_i == 2147483647))
        best_v = tl.where(upd, v, best_v)
        best_i = tl.where(upd, offs, best_i)
    m = tl.max(best_v, 0)
    i = tl.min(tl.where(best_v == m, best_i, 2147483647), 0)
    slot = row * NB + pid
    tl.store(part_v_ptr + slot, m)
    tl.store(part_i_ptr + slot, i)
    # Single-thread ticket: order every partial store before its release and
    # the last CTA's partial loads after its acquire.
    tl.debug_barrier()
    ticket = tl.atomic_add(counter_ptr + row, 1, sem="acq_rel", scope="gpu")
    tl.debug_barrier()
    if ticket == NB - 1:
        k = tl.arange(0, NB_POW2)
        pv = tl.load(part_v_ptr + row * NB + k, mask=k < NB, other=float("-inf"), cache_modifier=".cg")
        pi = tl.load(part_i_ptr + row * NB + k, mask=k < NB, other=2147483647, cache_modifier=".cg")
        m = tl.max(pv, 0)
        i = tl.min(tl.where(pv == m, pi, 2147483647), 0)
        tl.store(out_ptr + row, i.to(tl.int64))
        tl.store(counter_ptr + row, 0)


_buffers = {}


def _scratch(device, rows):
    buf = _buffers.get(device)
    if buf is None or buf[2].shape[0] < rows:
        cap = max(rows, 64)
        buf = (
            torch.empty(cap * NUM_CTAS, dtype=torch.float32, device=device),
            torch.empty(cap * NUM_CTAS, dtype=torch.int32, device=device),
            torch.zeros(cap, dtype=torch.int32, device=device),
        )
        _buffers[device] = buf
    return buf


def argmax_lastdim(x: torch.Tensor) -> torch.Tensor:
    """``torch.argmax(x, -1)`` for a CUDA ``[B, V]`` float tensor with unit last stride."""
    b, v = x.shape
    chunk = triton.cdiv(triton.cdiv(v, NUM_CTAS), BLOCK) * BLOCK
    nb = triton.cdiv(v, chunk)
    part_v, part_i, counter = _scratch(x.device, b)
    out = torch.empty(b, dtype=torch.int64, device=x.device)
    _argmax_kernel[(nb, b)](x, x.stride(0), part_v, part_i, counter, out, v,
                            CHUNK=chunk, NB=nb, NB_POW2=triton.next_power_of_2(nb), BLOCK=BLOCK, num_warps=4)
    return out


def _eligible(x, args, kwargs) -> bool:
    dim = args[0] if args else kwargs.get("dim")
    keepdim = args[1] if len(args) > 1 else kwargs.get("keepdim", False)
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dim() == 2
        and dim in (-1, 1)
        and not keepdim
        and set(kwargs) <= {"dim", "keepdim"}
        and len(args) <= 2
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and x.stride(1) == 1
        and x.shape[1] >= MIN_VOCAB
        and x.shape[0] <= 4096
    )


class _SamplerTorch(types.ModuleType):
    """``torch`` as seen by sglang's sampler module, with argmax rerouted."""

    def __init__(self):
        super().__init__("torch")

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def argmax(x, *args, **kwargs):
        if _eligible(x, args, kwargs):
            return argmax_lastdim(x)
        return torch.argmax(x, *args, **kwargs)


def apply_argmax_patch() -> None:
    """Process-local: only ``sglang.srt.layers.sampler``'s ``torch`` global changes."""
    from .utu_opt import ARGMAX

    if not ARGMAX:
        return
    import sglang.srt.layers.sampler as sampler

    if isinstance(getattr(sampler, "torch", None), _SamplerTorch):
        return
    sampler.torch = _SamplerTorch()
