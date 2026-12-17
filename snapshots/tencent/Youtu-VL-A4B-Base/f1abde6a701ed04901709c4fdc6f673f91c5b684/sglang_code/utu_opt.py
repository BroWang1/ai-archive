# SPDX-License-Identifier: Apache-2.0
"""Inference-only fast paths for the Youtu-VL-A4B-Base SGLang adapter.

Every path is behind an environment switch so it can be A/B tested against
the reference implementation in ``youtu_vl_moe.py``.  ``UTU_OPT=0`` turns all
of them off; individual ``UTU_OPT_*`` variables override the master switch.

  UTU_OPT_FUSED_SITU      fused SiTU-GLU for shared/dense MLPs and routed experts
  UTU_OPT_TEXT_ONLY       host-side text-only batches skip modality masks,
                          the vision shared expert and PLE boundary handling
  UTU_OPT_FUSED_QB        cached fp32 router weight + one-kernel QB Top-K
  UTU_OPT_MOE_SINGLE_AR   routed + shared expert partials share one all-reduce
  UTU_OPT_MLA_GATE        one-kernel head-wise MLA output gate
  UTU_OPT_MLA_FUSED_A     q_a_proj + kv_a_proj_with_mqa as one GEMM
  UTU_OPT_KDA_FUSED_PROJ  decode: qkv/b/f_a/g KDA input projections as one GEMM
  UTU_OPT_KDA_FUSED_PROJ_PREFILL  (needs KDA_FUSED_PROJ) the same GEMM for extend; the
                          consumers read strided column views of its output
  UTU_OPT_MLA_GATE_LATENT (needs MLA_PROJ) extend: the head gate comes from the g_proj
                          rows of the fused q_a/kv_a GEMM instead of a second g_proj GEMM
  UTU_OPT_SHARED_STREAM   decode graphs: shared expert overlaps routing + routed
                          experts on a side stream
  UTU_OPT_FUSED_KDA_DECODE  H=4 fused KDA decode (conv + delta-rule + gated RMSNorm)
  UTU_OPT_FUSED_GR        decode: one-barrier GR mix that also emits the combine
                          injection logits + elementwise combine (utu_gr.py)
  UTU_OPT_GR_FUSE_NORM    (needs FUSED_GR) grouped RMSNorm inside the mix kernel,
                          each combine deferred into the next mix
  UTU_OPT_GR_PREFILL      (needs FUSED_GR) prefill-size GR: one row-tiled kernel
                          for combine + grouped RMSNorm + low-rank mix
  UTU_OPT_FUSED_ROUTER    (needs FUSED_QB) decode: router GEMV + QB Top-K, one kernel
  UTU_OPT_FUSED_MOE_DECODE  (needs MOE_SINGLE_AR) decode: 3-kernel routed experts
                          whose top-k sum also adds the shared output (utu_moe.py)
  UTU_OPT_DECODE_GEMV     T<=2: decoder-layer bf16 linears use a Triton GEMV
                          instead of cuBLAS (utu_linear.py)
  UTU_OPT_MLA_DECODE      decode: Triton split-KV absorbed-MLA attention over
                          req_to_token instead of FA3 (utu_mla.py)
  UTU_OPT_MLA_PROJ        (needs MLA_DECODE, MLA_FUSED_A, DECODE_GEMV) decode:
                          straight-line MLA layer; q_a/kv_a RMSNorm, KV write,
                          W_kc/W_vc and head gate fused (utu_mla_proj.py), g_proj
                          rows appended to the fused q_a/kv_a weight
  UTU_OPT_KDA_SPLIT       (needs FUSED_KDA_DECODE) decode: split-V Triton KDA step
                          (8 CTAs per head) replaces SGLang's fused kernel (utu_kda.py)
  UTU_OPT_MLA_CUDA        (needs MLA_DECODE) decode: warp-specialized CUDA split
                          kernel (cp.async ring + mma.sync) for 4 local heads
                          (csrc/utu_mla_decode.cuh); Triton combine kept
  UTU_OPT_MLA_PREFIX      chunked-prefix MHA extend: each prefix piece's per-head K / V
                          come from one kernel (pool-row gather + kv_b_proj + k_pe
                          concat) instead of gather, GEMM and two copies (utu_mla_prefix.py)
  UTU_OPT_ARGMAX          sampler greedy torch.argmax over the vocab -> multi-CTA
                          Triton argmax (utu_argmax.py)
  UTU_OPT_ROUTER_PREFILL  (needs FUSED_ROUTER) prefill router logits as a bf16 GEMM
                          with fp32 output instead of x.float() + fp32/TF32 GEMM
  UTU_OPT_KDA_PREFILL_H   KDA prefill state recurrence (FLA chunk_gated_delta_rule_fwd_h)
                          launches BV=16 / 4 warps / 5 stages: 32 CTAs instead of 16
  UTU_OPT_MOE_PREFILL     (needs MOE_SINGLE_AR) prefill routed experts on this rank's
                          local (token, expert) pairs only, top-k sum + shared add
                          fused (utu_moe.prefill_moe)
  UTU_OPT_SP              (needs GR_PREFILL, MOE_SINGLE_AR) prefill >= UTU_OPT_SP_MIN_TOKENS:
                          token-sharded GR residual stream; reduce-scatter +
                          all-gather replace each all-reduce (utu_sp.py)
  UTU_OPT_KDA_NOSYNC      KDA extend reads its token count from extend_seq_lens_cpu
                          instead of a per-layer device sync on query_start_loc
  UTU_OPT_KDA_SCAN        single-sequence KDA extend >= UTU_OPT_KDA_SCAN_MIN tokens:
                          segment-parallel chunk-state recurrence (utu_kda_scan.py)
  UTU_OPT_KDA_PREP        KDA extend (safe gate): one kernel reads the raw conv-output
                          q/k/v views and gate (and a raw beta) and writes the FLA
                          intra-chunk inputs + the output query operand; replaces the
                          .contiguous() copies, l2norm, gate cumsum (beta sigmoid) and
                          the output kernel's fp32 g read (utu_kda_prep.py)
  UTU_OPT_PLE_FUSED       text-only PLE extend: gate / dilated conv / residual add
                          and conv-state writes in three Triton kernels (utu_ple.py)
  UTU_OPT_SP_OVERLAP      (opt-in, default 0; needs SP) MoE layers run as two token
                          micro-batches with all-gather / reduce-scatter on a comm stream
  UTU_OPT_SP_CE           (opt-in, default 0; needs SP_OVERLAP) the overlapped collectives
                          pull over NVLink with copy engines from symmetric-memory buffers
                          (no SMs held while waiting); cuBLAS leaves UTU_OPT_SP_CARVEOUT
                          SMs free inside the overlapped region
  UTU_OPT_SP_SMFREE       (opt-in, default 0; needs SP_OVERLAP) MoE all-gather / reduce-scatter
                          as copy-engine pushes with stream-memop flags (utu_smfree.py): the
                          MoE runs per source-rank group as shards land and each group's
                          rows are pushed back as soon as they are done
  UTU_OPT_SP_MEGAMOE      (opt-in, default 0; needs SP) MoE sub-layer as MegaMoE-lite
                          (utu_megamoe.py): copy-engine NVLS multicast gather consumed by a
                          flag-waiting gate/up GEMM, router / full-weight shared expert on
                          the local shard, NVLS pull reduce fused with the shared add
  UTU_OPT_MEGAMOE_EPLB    (opt-in, default 0 = off; needs SP_MEGAMOE) replica slots per rank:
                          per call, every rank derives the same plan from the gathered
                          top-k that moves token ranges of hot experts to the least loaded
                          ranks, which pull those experts' weights over NVLink (routed
                          expert weights live in symmetric memory)
  UTU_OPT_KDA_CP          (opt-in, default 0; needs SP) single-sequence SP prefill runs the
                          KDA layers context-parallel on the token shard (full-head
                          projection weights, cross-rank chunk-state scan) instead of
                          all-gather -> head-parallel KDA -> reduce-scatter
  UTU_OPT_KDA_CONV_PREP   (opt-in, default 0; needs KDA_CP) the KDA-CP causal conv runs inside
                          the prep kernel (utu_kda_prep.conv_prep, bitwise equal) instead of
                          causal_conv1d_fn + prep
  UTU_OPT_SP_EARLY        (opt-in, default 0; needs KDA_CP and PLE_FUSED) KDA-CP forwards
                          start SP at layer 0: the dense MLP runs on the shard with its
                          full weights and the PLE layer sequence-parallel (utu_ple_cp);
                          such forwards use SP from UTU_OPT_SP_MIN_TOKENS_EARLY (256) tokens
  UTU_OPT_MLA_SP          (opt-in, default 0; needs SP) SP MLA layers project their own token
                          shard (q_a / kv_a / all-head gate), all-gather that latent instead
                          of the hidden states, swap the attention output all-to-all and run
                          the full o_proj on the shard -- no reduce-scatter
  UTU_OPT_PDL             (opt-in, default 0) programmatic dependent launch for
                          the decode Triton kernels: constant weights prefetch
                          before griddepcontrol.wait
  UTU_OPT_PREFILL_GRAPH   (opt-in, default 0; needs SP) SP layers of a chunk whose token
                          count is in UTU_OPT_PREFILL_GRAPH_TOKENS replay as CUDA graphs
                          split at the eager attention cores (utu_graph.py); SP_EARLY
                          chunks of other lengths run padded to the next captured length
                          (UTU_OPT_PREFILL_GRAPH_PAD=0 disables)
"""

from __future__ import annotations

import inspect
import logging
import os
import textwrap
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _opt_in(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "off", "")


def _flag(name: str) -> bool:
    return _opt_in(name, os.environ.get("UTU_OPT", "1"))


FUSED_SITU = _flag("UTU_OPT_FUSED_SITU")
TEXT_ONLY = _flag("UTU_OPT_TEXT_ONLY")
FUSED_QB = _flag("UTU_OPT_FUSED_QB")
MOE_SINGLE_AR = _flag("UTU_OPT_MOE_SINGLE_AR")
MLA_GATE = _flag("UTU_OPT_MLA_GATE")
MLA_FUSED_A = _flag("UTU_OPT_MLA_FUSED_A")
KDA_FUSED_PROJ = _flag("UTU_OPT_KDA_FUSED_PROJ")
KDA_FUSED_PROJ_PREFILL = KDA_FUSED_PROJ and _flag("UTU_OPT_KDA_FUSED_PROJ_PREFILL")
SHARED_STREAM = _flag("UTU_OPT_SHARED_STREAM")
FUSED_KDA_DECODE = _flag("UTU_OPT_FUSED_KDA_DECODE")
FUSED_GR = _flag("UTU_OPT_FUSED_GR")
GR_FUSE_NORM = FUSED_GR and _flag("UTU_OPT_GR_FUSE_NORM")
GR_PREFILL = FUSED_GR and _flag("UTU_OPT_GR_PREFILL")
FUSED_ROUTER = FUSED_QB and _flag("UTU_OPT_FUSED_ROUTER")
FUSED_MOE_DECODE = MOE_SINGLE_AR and _flag("UTU_OPT_FUSED_MOE_DECODE")
DECODE_GEMV = _flag("UTU_OPT_DECODE_GEMV")
MLA_DECODE = _flag("UTU_OPT_MLA_DECODE")
MLA_PROJ = MLA_DECODE and MLA_FUSED_A and DECODE_GEMV and _flag("UTU_OPT_MLA_PROJ")
MLA_GATE_LATENT = MLA_PROJ and _flag("UTU_OPT_MLA_GATE_LATENT")
KDA_SPLIT = FUSED_KDA_DECODE and _flag("UTU_OPT_KDA_SPLIT")
MLA_CUDA = MLA_DECODE and _flag("UTU_OPT_MLA_CUDA")
MLA_PREFIX = _flag("UTU_OPT_MLA_PREFIX")
ARGMAX = _flag("UTU_OPT_ARGMAX")
ROUTER_PREFILL = FUSED_ROUTER and _flag("UTU_OPT_ROUTER_PREFILL")
MOE_PREFILL = MOE_SINGLE_AR and _flag("UTU_OPT_MOE_PREFILL")
SP = GR_PREFILL and MOE_SINGLE_AR and _flag("UTU_OPT_SP")
KDA_NOSYNC = _flag("UTU_OPT_KDA_NOSYNC")
KDA_SCAN = _flag("UTU_OPT_KDA_SCAN")
KDA_PREP = _flag("UTU_OPT_KDA_PREP")
PLE_FUSED = TEXT_ONLY and _flag("UTU_OPT_PLE_FUSED")
# Opt-in: on 8xH200 the waiting NCCL kernels hold SMs that the full-grid MoE /
# GEMM kernels expect, which costs more than the hidden communication.
SP_OVERLAP = SP and _opt_in("UTU_OPT_SP_OVERLAP")
SP_CE = SP_OVERLAP and _opt_in("UTU_OPT_SP_CE")
SP_SMFREE = SP_OVERLAP and _opt_in("UTU_OPT_SP_SMFREE")
SP_MEGAMOE = SP and MOE_PREFILL and FUSED_SITU and _opt_in("UTU_OPT_SP_MEGAMOE")
MEGAMOE_EPLB = int(os.environ.get("UTU_OPT_MEGAMOE_EPLB", "0") or 0) if SP_MEGAMOE else 0
KDA_CP = SP and KDA_PREP and _opt_in("UTU_OPT_KDA_CP")
SP_EARLY = KDA_CP and PLE_FUSED and _opt_in("UTU_OPT_SP_EARLY")
MLA_SP = SP and _opt_in("UTU_OPT_MLA_SP")
KDA_CONV_PREP = KDA_CP and _opt_in("UTU_OPT_KDA_CONV_PREP")
# Applied in launch.py (env read when SGLang imports chunk_delta_h); shown here for describe().
KDA_PREFILL_H = _flag("UTU_OPT_KDA_PREFILL_H")
# Opt-in until validated end to end (not covered by the UTU_OPT master switch).
PDL = _opt_in("UTU_OPT_PDL")
PREFILL_GRAPH = SP and _opt_in("UTU_OPT_PREFILL_GRAPH")
SP_MEGAMOE_MM = SP_MEGAMOE and _opt_in("UTU_OPT_SP_MEGAMOE_MM")
SHARED_MM_SELECT = MOE_PREFILL and FUSED_SITU and _opt_in("UTU_OPT_SHARED_MM_SELECT")


def describe() -> str:
    return (
        f"FUSED_SITU={int(FUSED_SITU)} TEXT_ONLY={int(TEXT_ONLY)} "
        f"FUSED_QB={int(FUSED_QB)} MOE_SINGLE_AR={int(MOE_SINGLE_AR)} "
        f"MLA_GATE={int(MLA_GATE)} MLA_FUSED_A={int(MLA_FUSED_A)} "
        f"KDA_FUSED_PROJ={int(KDA_FUSED_PROJ)} SHARED_STREAM={int(SHARED_STREAM)} "
        f"FUSED_KDA_DECODE={int(FUSED_KDA_DECODE)} FUSED_GR={int(FUSED_GR)} "
        f"GR_FUSE_NORM={int(GR_FUSE_NORM)} GR_PREFILL={int(GR_PREFILL)} FUSED_ROUTER={int(FUSED_ROUTER)} "
        f"FUSED_MOE_DECODE={int(FUSED_MOE_DECODE)} DECODE_GEMV={int(DECODE_GEMV)} "
        f"MLA_DECODE={int(MLA_DECODE)} MLA_PROJ={int(MLA_PROJ)} KDA_SPLIT={int(KDA_SPLIT)} "
        f"MLA_CUDA={int(MLA_CUDA)} MLA_PREFIX={int(MLA_PREFIX)} ARGMAX={int(ARGMAX)} ROUTER_PREFILL={int(ROUTER_PREFILL)} "
        f"KDA_PREFILL_H={int(KDA_PREFILL_H)} MOE_PREFILL={int(MOE_PREFILL)} SP={int(SP)} KDA_NOSYNC={int(KDA_NOSYNC)} "
        f"KDA_SCAN={int(KDA_SCAN)} KDA_PREP={int(KDA_PREP)} PLE_FUSED={int(PLE_FUSED)} SP_OVERLAP={int(SP_OVERLAP)} SP_CE={int(SP_CE)} SP_SMFREE={int(SP_SMFREE)} SP_MEGAMOE={int(SP_MEGAMOE)} MEGAMOE_EPLB={MEGAMOE_EPLB} KDA_CP={int(KDA_CP)} SP_EARLY={int(SP_EARLY)} MLA_SP={int(MLA_SP)} KDA_CONV_PREP={int(KDA_CONV_PREP)} PDL={int(PDL)} PREFILL_GRAPH={int(PREFILL_GRAPH)} SP_MEGAMOE_MM={int(SP_MEGAMOE_MM)} SHARED_MM_SELECT={int(SHARED_MM_SELECT)}"
    )


def fuse_linear_weights(*linears, row_multiple: int = 1) -> Tuple[torch.Tensor, list]:
    """Concatenate unquantized linear weights row-wise and re-point each module
    at its slice, so the fused GEMM adds no weight memory.  Zero rows pad the
    total to ``row_multiple`` (output row stride alignment)."""
    weights = [layer.weight.data for layer in linears]
    pad = -sum(w.shape[0] for w in weights) % row_multiple
    if pad:
        weights.append(weights[0].new_zeros((pad, weights[0].shape[1])))
    fused = torch.cat(weights, dim=0)
    sizes = []
    offset = 0
    for layer, weight in zip(linears, weights):
        rows = weight.shape[0]
        layer.weight.data = fused[offset : offset + rows]
        sizes.append(rows)
        offset += rows
    return fused, sizes


# ──────────────────────────────────────────────────────────────────────────────
# SiTU-GLU
# ──────────────────────────────────────────────────────────────────────────────


def situ_and_mul(
    x: torch.Tensor,
    beta: float,
    linear_beta: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    from sglang.kernels.ops.kimi_k3.activation import situ_and_mul as _situ

    return _situ(x, out, beta, linear_beta)


_ROUTED_SITU_REFERENCE = """\
    elif activation == "situ" and is_gated:
        d = N // 2
        x = intermediate_cache1.view(-1, N)
        gate = x[..., :d].float()
        up = x[..., d:].float()
        situ_beta = gemm1_alpha if gemm1_alpha is not None else 4.0
        gate = situ_beta * torch.tanh(gate / situ_beta) * torch.sigmoid(gate)
        situ_linear_beta = gemm1_limit
        if situ_linear_beta is not None:
            up = situ_linear_beta * torch.tanh(up / situ_linear_beta)
        intermediate_cache2.copy_((gate * up).to(intermediate_cache1.dtype))
"""

_ROUTED_SITU_FUSED = """\
    elif activation == "situ" and is_gated:
        _utu_situ_and_mul(
            intermediate_cache1.view(-1, N),
            intermediate_cache2,
            gemm1_alpha if gemm1_alpha is not None else 4.0,
            gemm1_limit,
        )
"""

_routed_situ_patched = False


def patch_routed_situ() -> bool:
    """Swap SGLang's torch routed-expert SiTU for the fused CUDA kernel.

    SGLang 0.5.20 computes ``activation="situ"`` between the two fused-MoE
    GEMMs with ~11 elementwise kernels.  The function is rebuilt from its own
    source with only that block replaced; any source drift disables the patch.
    """
    global _routed_situ_patched
    if _routed_situ_patched or not FUSED_SITU:
        return _routed_situ_patched
    from sglang.kernels.ops.kimi_k3.activation import situ_and_mul as _situ
    from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm

    fn = fm._fused_moe_kernel_sequence
    src = textwrap.dedent(inspect.getsource(fn))
    if src.count(_ROUTED_SITU_REFERENCE) != 1:
        logger.warning("UTU opt: fused_moe SiTU block not found; routed SiTU stays unfused")
        return False
    src = src.replace(_ROUTED_SITU_REFERENCE, _ROUTED_SITU_FUSED)
    fm.__dict__["_utu_situ_and_mul"] = _situ
    namespace: dict = {}
    exec(compile(src, inspect.getsourcefile(fn) or "<fused_moe>", "exec"), fm.__dict__, namespace)
    patched = namespace[fn.__name__]
    patched.__wrapped_reference__ = fn
    fm._fused_moe_kernel_sequence = patched
    _routed_situ_patched = True
    return True


# ──────────────────────────────────────────────────────────────────────────────
# KDA extend: host-side token count
# ──────────────────────────────────────────────────────────────────────────────

_KDA_SYNC_REFERENCE = "logical_num_tokens = int(query_start_loc[-1])"
_KDA_SYNC_HOST = "logical_num_tokens = _utu_logical_num_tokens(forward_batch, query_start_loc)"
_kda_nosync_patched = False


def _logical_num_tokens(forward_batch, query_start_loc: torch.Tensor) -> int:
    lens = forward_batch.extend_seq_lens_cpu
    if lens is None or torch.cuda.is_current_stream_capturing():
        return int(query_start_loc[-1])
    return int(sum(lens))


def patch_kda_extend_sync() -> bool:
    """Read the KDA extend token count from host metadata.

    SGLang's ``KDAAttnBackend.forward_extend`` calls ``int(query_start_loc[-1])``
    once per KDA layer; the device sync drains the launch queue 36 times per
    prefill forward and the FLA kernels that follow run at host launch speed.
    ``query_start_loc[-1]`` equals ``sum(extend_seq_lens_cpu)``.  Rebuilt from
    its own source; any drift disables the patch.
    """
    global _kda_nosync_patched
    if _kda_nosync_patched or not KDA_NOSYNC:
        return _kda_nosync_patched
    from sglang.srt.layers.attention.linear import kda_backend as kb

    fn = kb.KDAAttnBackend.forward_extend
    src = textwrap.dedent(inspect.getsource(fn))
    if src.count(_KDA_SYNC_REFERENCE) != 1:
        logger.warning("UTU opt: KDA extend token-count sync not found; left unpatched")
        return False
    src = src.replace(_KDA_SYNC_REFERENCE, _KDA_SYNC_HOST)
    kb.__dict__["_utu_logical_num_tokens"] = _logical_num_tokens
    namespace: dict = {}
    exec(compile(src, inspect.getsourcefile(fn) or "<kda_backend>", "exec"), kb.__dict__, namespace)
    patched = namespace[fn.__name__]
    patched.__wrapped_reference__ = fn
    kb.KDAAttnBackend.forward_extend = patched
    _kda_nosync_patched = True
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Quantile-Balancing Top-K
# ──────────────────────────────────────────────────────────────────────────────


@triton.jit
def _qb_topk_kernel(
    logits_ptr,
    beta_ptr,
    group_ptr,
    weights_ptr,
    ids_ptr,
    stride_logits,
    scale,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BETA_ROWS: tl.constexpr,
    HAS_GROUP: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    logits = tl.load(logits_ptr + t * stride_logits + offs, mask=mask, other=0.0).to(tl.float32)
    scores = tl.sigmoid(logits)
    if BETA_ROWS == 2:
        if HAS_GROUP:
            row = tl.load(group_ptr + t).to(tl.int32)
        else:
            row = 0
        beta = tl.load(beta_ptr + row * E + offs, mask=mask, other=0.0)
    else:
        beta = tl.load(beta_ptr + offs, mask=mask, other=0.0)
    adjusted = tl.where(mask, scores + beta, float("-inf"))

    kk = tl.arange(0, K)
    ids = tl.zeros([K], dtype=tl.int32)
    weights = tl.zeros([K], dtype=tl.float32)
    for k in tl.static_range(K):
        best = tl.max(adjusted, axis=0)
        idx = tl.min(tl.where(adjusted == best, offs, BLOCK_E), axis=0)
        w = tl.sum(tl.where(offs == idx, scores, 0.0), axis=0)
        ids = tl.where(kk == k, idx, ids)
        weights = tl.where(kk == k, w, weights)
        adjusted = tl.where(offs == idx, float("-inf"), adjusted)
    if NORMALIZE:
        weights = weights / (tl.sum(weights, axis=0) + 1e-20)
    weights = weights * scale
    tl.store(weights_ptr + t * K + kk, weights)
    tl.store(ids_ptr + t * K + kk, ids)


@triton.jit
def _gate_gemv_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    H: tl.constexpr,
    E: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """fp32 GEMV: out[e] = sum_h x[h] * w[e, h] for one token."""
    e0 = tl.program_id(0) * BLOCK_E
    e = e0 + tl.arange(0, BLOCK_E)
    em = e < E
    acc = tl.zeros([BLOCK_E], dtype=tl.float32)
    for h0 in tl.static_range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hm = h < H
        x = tl.load(x_ptr + h, mask=hm, other=0.0)
        w = tl.load(w_ptr + e[:, None] * H + h[None, :], mask=em[:, None] & hm[None, :], other=0.0)
        acc += tl.sum(w * x[None, :], axis=1)
    tl.store(out_ptr + e, acc, mask=em)


def gate_gemv(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """fp32 router GEMV for T=1 decode; falls back to F.linear for T>1."""
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    num_tokens, hidden = flat.shape
    num_experts = weight.shape[0]
    if num_tokens != 1 or not flat.is_cuda:
        return torch.nn.functional.linear(flat.float(), weight.float(), None)
    out = torch.empty((1, num_experts), dtype=torch.float32, device=flat.device)
    x = flat.float().contiguous()
    w = weight if weight.dtype == torch.float32 else weight.float()
    if w.stride(-1) != 1:
        w = w.contiguous()
    block_e = 32 if num_experts <= 128 else 64
    _gate_gemv_kernel[((num_experts + block_e - 1) // block_e,)](
        x,
        w,
        out,
        H=hidden,
        E=num_experts,
        BLOCK_H=64,
        BLOCK_E=block_e,
        num_warps=4,
    )
    return out


def qb_topk(
    router_logits: torch.Tensor,
    qb_beta: torch.Tensor,
    top_k: int,
    *,
    route_group: Optional[torch.Tensor],
    normalize: bool,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """sigmoid + qb_beta Top-K selection, sigmoid-score weights, one launch.

    Matches ``select_quantile_topk`` + gather + optional renormalization +
    routed scaling.  Returns ``(weights fp32 [T, K], ids int32 [T, K])``.
    """
    num_tokens, num_experts = router_logits.shape
    weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=router_logits.device)
    ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=router_logits.device)
    if num_tokens == 0:
        return weights, ids
    if router_logits.stride(-1) != 1:
        router_logits = router_logits.contiguous()
    beta_rows = 2 if qb_beta.dim() == 2 else 1
    has_group = route_group is not None and beta_rows == 2
    group = route_group.reshape(-1) if has_group else ids
    _qb_topk_kernel[(num_tokens,)](
        router_logits,
        qb_beta,
        group,
        weights,
        ids,
        router_logits.stride(0),
        float(scale),
        E=num_experts,
        K=top_k,
        BLOCK_E=triton.next_power_of_2(num_experts),
        BETA_ROWS=beta_rows,
        HAS_GROUP=has_group,
        NORMALIZE=normalize,
        num_warps=1 if num_experts <= 128 else 4,
    )
    return weights, ids


@triton.jit
def _router_qb_topk_kernel(
    x_ptr,
    w_ptr,
    beta_ptr,
    group_ptr,
    logits_ptr,
    weights_ptr,
    ids_ptr,
    counter_ptr,
    num_rows,
    num_ctas,
    scale,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BETA_ROWS: tl.constexpr,
    HAS_GROUP: tl.constexpr,
    NORMALIZE: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """fp32 router GEMV (bf16 operands) + QB Top-K in one launch.

    Each CTA computes BLOCK_E logits per row; the last CTA to finish (ticket)
    runs the Top-K for every row, so no CTA ever spins.
    """
    pid = tl.program_id(0)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    offs_h = tl.arange(0, H)
    w = tl.load(w_ptr + e[:, None] * H + offs_h[None, :]).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    for r in tl.static_range(ROWS):
        if r < num_rows:
            x = tl.load(x_ptr + r * H + offs_h).to(tl.float32)
            tl.store(logits_ptr + r * E + e, tl.sum(w * x[None, :], axis=1))

    ticket = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        offs = tl.arange(0, E)
        kk = tl.arange(0, K)
        for r in tl.static_range(ROWS):
            if r < num_rows:
                logits = tl.load(logits_ptr + r * E + offs, cache_modifier=".cg")
                scores = tl.sigmoid(logits)
                if BETA_ROWS == 2:
                    if HAS_GROUP:
                        brow = tl.load(group_ptr + r).to(tl.int32)
                    else:
                        brow = 0
                    beta = tl.load(beta_ptr + brow * E + offs)
                else:
                    beta = tl.load(beta_ptr + offs)
                adjusted = scores + beta
                ids = tl.zeros([K], dtype=tl.int32)
                weights = tl.zeros([K], dtype=tl.float32)
                for k in tl.static_range(K):
                    best = tl.max(adjusted, axis=0)
                    idx = tl.min(tl.where(adjusted == best, offs, E), axis=0)
                    wk = tl.sum(tl.where(offs == idx, scores, 0.0), axis=0)
                    ids = tl.where(kk == k, idx, ids)
                    weights = tl.where(kk == k, wk, weights)
                    adjusted = tl.where(offs == idx, float("-inf"), adjusted)
                if NORMALIZE:
                    weights = weights / (tl.sum(weights, axis=0) + 1e-20)
                weights = weights * scale
                tl.store(weights_ptr + r * K + kk, weights)
                tl.store(ids_ptr + r * K + kk, ids)
        tl.store(counter_ptr, 0)


ROUTER_MAX_ROWS = 2
_router_counters = {}


def router_qb_topk(
    hidden_states: torch.Tensor,
    weight_bf16: torch.Tensor,
    qb_beta: torch.Tensor,
    top_k: int,
    *,
    route_group: Optional[torch.Tensor],
    normalize: bool,
    scale: float,
    block_e: int = 1,
    num_warps: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``F.linear(x.float(), W.float())`` + ``qb_topk`` for T <= ROUTER_MAX_ROWS.

    Returns ``(weights fp32 [T, K], ids int32 [T, K], logits fp32 [T, E])``.
    """
    num_tokens, hidden = hidden_states.shape
    num_experts = weight_bf16.shape[0]
    device = hidden_states.device
    counter = _router_counters.get(device)
    if counter is None:
        counter = torch.zeros(1, dtype=torch.int32, device=device)
        _router_counters[device] = counter
    logits = torch.empty((num_tokens, num_experts), dtype=torch.float32, device=device)
    weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=device)
    ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    beta_rows = 2 if qb_beta.dim() == 2 else 1
    has_group = route_group is not None and beta_rows == 2
    group = route_group.reshape(-1) if has_group else ids
    num_ctas = num_experts // block_e
    _router_qb_topk_kernel[(num_ctas,)](
        hidden_states,
        weight_bf16,
        qb_beta,
        group,
        logits,
        weights,
        ids,
        counter,
        num_tokens,
        num_ctas,
        float(scale),
        H=hidden,
        E=num_experts,
        K=top_k,
        ROWS=triton.next_power_of_2(num_tokens),
        BLOCK_E=block_e,
        BETA_ROWS=beta_rows,
        HAS_GROUP=has_group,
        NORMALIZE=normalize,
        PDL=PDL,
        num_warps=num_warps,
        launch_pdl=PDL,
    )
    return weights, ids, logits


def router_qb_topk_supported(hidden_states: torch.Tensor, weight_bf16: Optional[torch.Tensor]) -> bool:
    return (
        weight_bf16 is not None
        and hidden_states.is_cuda
        and hidden_states.dim() == 2
        and 0 < hidden_states.shape[0] <= ROUTER_MAX_ROWS
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and triton.next_power_of_2(hidden_states.shape[1]) == hidden_states.shape[1]
        and triton.next_power_of_2(weight_bf16.shape[0]) == weight_bf16.shape[0]
    )


# ──────────────────────────────────────────────────────────────────────────────
# MLA head-wise output gate
# ──────────────────────────────────────────────────────────────────────────────


@triton.jit
def _head_gate_mul_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    stride_x,
    stride_gate,
    stride_out,
    H: tl.constexpr,
    V: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_V: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)
    v = tl.arange(0, BLOCK_V)
    hm = h < H
    m = hm[:, None] & (v[None, :] < V)
    g = tl.load(gate_ptr + t * stride_gate + h, mask=hm, other=0.0).to(tl.float32)
    g = tl.sigmoid(g).to(x_ptr.dtype.element_ty).to(tl.float32)
    offs = h[:, None] * V + v[None, :]
    x = tl.load(x_ptr + t * stride_x + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * stride_out + offs, (x * g[:, None]).to(out_ptr.dtype.element_ty), mask=m)


def head_gate_mul(x: torch.Tensor, gate_logits: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """``x.view(T, H, V) * bf16(sigmoid(fp32(gate)))[..., None]`` in one kernel."""
    x = x.reshape(-1, num_heads * head_dim)
    gate_logits = gate_logits.reshape(-1, num_heads)
    num_tokens = x.shape[0]
    out = torch.empty((num_tokens, num_heads * head_dim), dtype=x.dtype, device=x.device)
    if num_tokens == 0:
        return out
    if x.stride(-1) != 1:
        x = x.contiguous()
    if gate_logits.stride(-1) != 1:
        gate_logits = gate_logits.contiguous()
    _head_gate_mul_kernel[(num_tokens,)](
        x,
        gate_logits,
        out,
        x.stride(0),
        gate_logits.stride(0),
        out.stride(0),
        H=num_heads,
        V=head_dim,
        BLOCK_H=triton.next_power_of_2(num_heads),
        BLOCK_V=triton.next_power_of_2(head_dim),
        PDL=PDL,
        num_warps=4,
        launch_pdl=PDL,
    )
    return out
