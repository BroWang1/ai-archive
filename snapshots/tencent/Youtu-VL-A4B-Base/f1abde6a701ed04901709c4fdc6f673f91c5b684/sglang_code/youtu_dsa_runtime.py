# SPDX-License-Identifier: Apache-2.0
"""Trained lightning-indexer DeepSeek Sparse Attention (DSA) runtime.

When ``config.index_topk`` is set, MLA layers attach the trained indexer
weights from the checkpoint and execute sparse top-k attention.
"""
from __future__ import annotations

import logging
import os

import torch
import torch.nn as nn

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import add_prefix

from . import youtu_dsa_kernels as dsa_kernels

logger = logging.getLogger(__name__)

_DSA_CHUNK_ELEMS = int(os.environ.get("YOUTU_DSA_CHUNK_ELEMS", str(1 << 28)))
# Indexer q/k precision: "bf16" (as trained) or "fp8"
# (Hadamard + e4m3, DeepSeek-V3.2 serving recipe).
_DSA_INDEX_DTYPE = os.environ.get("YOUTU_DSA_INDEX_DTYPE", "bf16")
# Speed probe: build a narrower indexer and slice the leading heads from a
# wider checkpoint (quality is not meaningful; shapes match a model trained
# with this many index heads).
_DSA_INDEX_N_HEADS = os.environ.get("YOUTU_DSA_INDEX_N_HEADS")


def _apply_index_n_heads_override(config) -> None:
    """Narrow ``config.index_n_heads`` before modules are constructed."""
    if not _DSA_INDEX_N_HEADS:
        return
    want = int(_DSA_INDEX_N_HEADS)
    have = getattr(config, "index_n_heads", None)
    if have is None:
        raise ValueError("YOUTU_DSA_INDEX_N_HEADS set but config has no index_n_heads")
    if want < 1 or want > int(have):
        raise ValueError(
            f"YOUTU_DSA_INDEX_N_HEADS={want} must be in [1, checkpoint index_n_heads={have}]"
        )
    if want != int(have):
        logger.info(
            "DSA: index_n_heads %s -> %s (YOUTU_DSA_INDEX_N_HEADS; slice first heads from ckpt)",
            have, want,
        )
        config.index_n_heads = want


def _slice_indexer_loaded_weight(name: str, param, loaded_weight):
    """Keep the leading index heads when the checkpoint is wider than the module."""
    if "indexer.wq_b" not in name and "indexer.weights_proj" not in name:
        return loaded_weight
    if loaded_weight.shape == param.data.shape:
        return loaded_weight
    if (
        loaded_weight.ndim == param.data.ndim
        and loaded_weight.shape[0] > param.data.shape[0]
        and loaded_weight.shape[1:] == param.data.shape[1:]
    ):
        logger.info(
            "DSA: slicing %s %s -> %s", name, tuple(loaded_weight.shape), tuple(param.data.shape),
        )
        return loaded_weight[: param.data.shape[0]].contiguous()
    raise RuntimeError(
        f"DSA indexer head slice failed for {name}: ckpt {tuple(loaded_weight.shape)} "
        f"vs param {tuple(param.data.shape)}"
    )

def _max_seq_len(forward_batch: ForwardBatch) -> int:
    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
        return int(seq_lens_cpu.max())
    if forward_batch.seq_lens is None or forward_batch.seq_lens.numel() == 0:
        return 0
    return int(forward_batch.seq_lens.max())


def _tokens_to_heads(group, tp: int, parts, local_tokens: int) -> torch.Tensor:
    """[T, h, d_i] parts (all tokens, local heads) -> [local_tokens, tp * h, sum d_i]
    holding tokens ``g * tp + rank`` with every rank's heads; rows past T are zero."""
    tokens, heads = parts[0].shape[:2]
    dim = sum(p.shape[-1] for p in parts)
    full_rows, rem = divmod(tokens, tp)
    send = parts[0].new_empty(tp, local_tokens, heads, dim)
    col = 0
    for p in parts:
        dst = send[..., col:col + p.shape[-1]]
        col += p.shape[-1]
        if full_rows:
            dst[:, :full_rows].copy_(
                p[:full_rows * tp].view(full_rows, tp, heads, p.shape[-1]).transpose(0, 1)
            )
        if rem:
            dst[:rem, full_rows].copy_(p[full_rows * tp:])
    if rem:
        send[rem:, full_rows].zero_()
    if tp == 1:
        return send[0]
    recv = torch.empty_like(send)
    group.all_to_all_single(recv, send)
    return recv.permute(1, 0, 2, 3).reshape(local_tokens, tp * heads, dim)


def _heads_to_tokens(group, tp: int, y: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Inverse of ``_tokens_to_heads``: [local_tokens, tp * h, d] -> [T, h, d]."""
    if tp == 1:
        return y
    local_tokens, all_heads, dim = y.shape
    send = y.view(local_tokens, tp, all_heads // tp, dim).transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    group.all_to_all_single(recv, send)
    return recv.permute(1, 0, 2, 3).reshape(local_tokens * tp, all_heads // tp, dim)[:num_tokens]


def _install_dsa_kv_budget() -> None:
    """Count the per-token index-key buffer in SGLang's KV pool budget (as for DeepSeek-V3.2)."""
    try:
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    except ImportError:
        logger.warning("DSA: pool_configurator not found; index-key buffer is not budgeted.")
        return
    original = DefaultPoolConfigurator._compute_cell_size
    if getattr(original, "_youtu_dsa_budget", False):
        return

    def _compute_cell_size(self, kvc, num_layers, _original=original):
        cell_size = _original(self, kvc, num_layers)
        hf_config = kvc.model_config.hf_config
        configs = (hf_config, getattr(hf_config, "text_config", None))
        if all(getattr(c, "index_topk", None) is None for c in configs):
            return cell_size
        head_dim = next(
            (c.index_head_dim for c in configs if getattr(c, "index_head_dim", None)), 128
        )
        per_layer = head_dim + 4 if _DSA_INDEX_DTYPE == "fp8" else head_dim * 2
        logger.info(
            "DSA: adding %d B/token (%d layers x %d B) of index keys to the KV budget",
            per_layer * num_layers, num_layers, per_layer,
        )
        return cell_size + per_layer * num_layers

    _compute_cell_size._youtu_dsa_budget = True
    DefaultPoolConfigurator._compute_cell_size = _compute_cell_size


class YoutuVLIndexer(nn.Module):
    """DSA lightning indexer, replicated on every attention-TP rank.

    Checkpoint heads are rope-first (``[rope, nope]``).  Logits are
    ``sum_h w[t, h] * relu(q[t, h] . k[s])`` with
    ``w = weights_proj(x) * n_heads**-0.5 * head_dim**-0.5`` (Megatron DSA, bf16,
    no Hadamard rotation).
    """

    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        # NoPE (the 32B stack): no rotary channels, so the rope split is skipped
        # entirely, matching MCore's DSALightningIndexer (dsa_mla.py:554).
        self.rope_dim = 0 if config.mla_rope_type == "nope" else config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.weight_scale = self.n_heads**-0.5 * self.head_dim**-0.5
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            config.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wk", prefix),
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=config.rms_norm_eps)
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("weights_proj", prefix),
        )

    def _rope(self, positions, q, k, rotary_emb):
        q_rot, q_pass = torch.split(q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
        k_rot, k_pass = torch.split(k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
        q_rot, k_rot = rotary_emb(positions, q_rot, k_rot)
        return torch.cat([q_rot, q_pass], dim=-1), torch.cat([k_rot, k_pass], dim=-1)

    def _fused_mrope(self, positions, rotary_emb):
        """SGLang rotary when ``dsa_kernels.indexer_rope`` reproduces it exactly, else None."""
        base = rotary_emb.base_rotary_emb
        method = getattr(getattr(base, "_forward_method", None), "__func__", None)
        if (
            positions.ndim == 2
            and method is MRotaryEmbedding.forward_cuda
            and type(base).forward_triton is MRotaryEmbedding.forward_triton
            and getattr(base, "mrope_section", None)
            and getattr(base, "mrope_interleaved", False)
            and not getattr(base, "mrope_interleaved_glm", False)
            and base.is_neox_style
            and base.rotary_dim == base.head_size == self.rope_dim
        ):
            return base
        return None

    def forward(self, positions, hidden_states, q_latent, rotary_emb, k_out, loc=None):
        """Write keys [T, D] to ``k_out`` (rows ``loc`` if given).  With
        ``q_latent``, also return q [T, H, D] and fp32 head weights [T, H].

        Keys and q are roped only when the stack has rotary channels; under NoPE
        they are written through unchanged.
        """
        k, _ = self.wk(hidden_states)
        k = self.k_norm(k)
        q = None
        if q_latent is not None:
            q, _ = self.wq_b(q_latent)
            q = q.view(-1, self.n_heads, self.head_dim)
        if self.rope_dim == 0:
            k = k.to(k_out.dtype)
            if loc is None:
                k_out.copy_(k)
            else:
                k_out[loc] = k
            if q_latent is None:
                return None
            weights, _ = self.weights_proj(hidden_states)
            return q, weights.float() * self.weight_scale
        mrope = self._fused_mrope(positions, rotary_emb)
        if mrope is not None:
            q = dsa_kernels.indexer_rope(q, k, positions, mrope, k_out, loc)
        else:
            k = k.unsqueeze(1)
            q, k = self._rope(positions, k if q is None else q, k, rotary_emb)
            k = k.squeeze(1).to(k_out.dtype)
            if loc is None:
                k_out.copy_(k)
            else:
                k_out[loc] = k
        if q_latent is None:
            return None
        weights, _ = self.weights_proj(hidden_states)
        return q, weights.float() * self.weight_scale



class _RealDsaMLA:
    @staticmethod
    def _dense_loc(pool, loc: torch.Tensor) -> torch.Tensor:
        translate = getattr(pool, "_full_translate", None)
        return translate(loc) if translate is not None else loc

    def _get_index_key_buffer(self, pool) -> torch.Tensor:
        if self._index_key_buffer is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("DSA index-key buffer must be allocated before CUDA graph capture.")
            full_pool = getattr(pool, "full_kv_pool", pool)
            page_size = int(getattr(full_pool, "page_size", 1))
            if page_size != 1:
                # indices_to_slots builds a per-token slot table and sparse_mla
                # indexes the KV buffer with it directly. Under a larger page
                # the slots address pages, not tokens, and the sparse path would
                # read the wrong KV without failing.
                raise NotImplementedError(
                    f"DSA MLA requires --page-size 1; got {page_size}."
                )
            rows = int(full_pool.size) + page_size
            weight = self.indexer.wk.weight
            probe = torch.arange(8, device=weight.device)
            if not torch.equal(self._dense_loc(pool, probe), probe):
                raise NotImplementedError("DSA MLA needs an identity full-KV loc mapping.")
            fp8 = _DSA_INDEX_DTYPE == "fp8"
            self._index_key_buffer = torch.zeros(
                (rows, self.indexer.head_dim),
                dtype=torch.float8_e4m3fn if fp8 else weight.dtype,
                device=weight.device,
            )
            if fp8:
                self._index_key_scale = torch.zeros(rows, dtype=torch.float32, device=weight.device)
            if self.layer_id == 3 or logger.isEnabledFor(logging.DEBUG):
                nbytes = self._index_key_buffer.numel() * self._index_key_buffer.element_size()
                if fp8:
                    nbytes += self._index_key_scale.numel() * 4
                logger.info(
                    "DSA layer %d (index=%s): index-key buffer %d x %d (%.2f GiB per layer)",
                    self.layer_id, _DSA_INDEX_DTYPE, rows, self.indexer.head_dim,
                    nbytes / 2**30,
                )
        return self._index_key_buffer

    def _run_indexer(self, positions, hidden_states, forward_batch, q_latent=None):
        """Store this step's roped indexer keys; with ``q_latent`` also return
        (q, head weights)."""
        pool = get_token_to_kv_pool()
        buffer = self._get_index_key_buffer(pool)
        loc = self._dense_loc(pool, forward_batch.out_cache_loc)
        if self._index_key_scale is None:
            return self.indexer(positions, hidden_states, q_latent, self.rotary_emb, buffer, loc)
        index_k = hidden_states.new_empty(hidden_states.shape[0], self.indexer.head_dim)
        out = self.indexer(positions, hidden_states, q_latent, self.rotary_emb, index_k)
        index_k_fp8, scale = dsa_kernels.quantize_fp8(index_k)
        self._index_key_scale[loc] = scale
        buffer[loc] = index_k_fp8
        return out

    def _dsa_write_or_sparse(self, positions, hidden_states, forward_batch) -> bool:
        """Return True when the sparse path must run; otherwise store this step's
        indexer keys for the dense path."""
        mode = forward_batch.forward_mode
        if mode.is_target_verify() or mode.is_draft_extend_v2():
            raise NotImplementedError("DSA MLA does not support speculative decoding.")
        if get_parallel().dcp_enabled:
            raise NotImplementedError("DSA MLA does not support decode context parallelism.")
        if mode.is_decode():
            return True
        if (
            not torch.cuda.is_current_stream_capturing()
            and getattr(forward_batch, "utu_dsa_sparse_prefill", True)
            and _max_seq_len(forward_batch) > self.indexer.index_topk
        ):
            return True
        self._run_indexer(positions, hidden_states, forward_batch)
        return False

    def _dsa_sparse_forward(self, positions, hidden_states, forward_batch) -> torch.Tensor:
        pool = get_token_to_kv_pool()
        num_tokens = hidden_states.shape[0]

        q_latent, _ = self.q_a_proj(hidden_states)
        q_latent = self.q_a_layernorm(q_latent)
        q, _ = self.q_b_proj(q_latent)
        q = q.view(num_tokens, self.num_local_heads, self.qk_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        kv, _ = self.kv_a_proj_with_mqa(hidden_states)
        kv_a, k_pe = kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_a = self.kv_a_layernorm(kv_a.contiguous())
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
        pool.set_mla_kv_buffer(self.attn_mqa, forward_batch.out_cache_loc, kv_a.unsqueeze(1), k_pe)

        # Absorbed MLA: q . k = (W_UK^T q_nope) . c_kv + q_pe . k_pe
        q_absorbed = torch.bmm(q_nope.transpose(0, 1), self.w_kc).transpose(0, 1)

        index_q, index_w = self._run_indexer(positions, hidden_states, forward_batch, q_latent)
        index_keys = self._get_index_key_buffer(pool)

        latent = self._dsa_select_attend(
            pool, forward_batch, q_absorbed, q_pe.to(q_absorbed.dtype),
            index_q, index_w, index_keys,
        )
        attn_output = torch.bmm(latent.transpose(0, 1), self.w_vc).transpose(0, 1)
        output, _ = self.o_proj(attn_output.flatten(1))
        return output

    def _dsa_select_attend(
        self, pool, forward_batch, q_absorbed, q_pe, index_q, index_w, index_keys,
    ) -> torch.Tensor:
        """Top-k selection + FA3 sparse MLA -> latent output [T, H, kv_lora_rank]."""
        topk = self.indexer.index_topk
        key_scale = self._index_key_scale
        if key_scale is not None:
            index_q, q_scale = dsa_kernels.quantize_fp8(index_q)
            index_w = index_w * q_scale
        req_to_token = get_req_to_token_pool().req_to_token
        kv_buffer = pool.get_key_buffer(self.attn_mqa.layer_id)

        if forward_batch.forward_mode.is_decode():
            # Static shapes only: this path is captured in decode CUDA graphs.
            lengths = forward_batch.seq_lens.to(torch.int32)
            req_idx = forward_batch.req_pool_indices
            logits = dsa_kernels.decode_logits(
                index_q, index_w, index_keys, key_scale, req_to_token, req_idx, lengths,
                req_to_token.shape[1],
            )
            idx = dsa_kernels.topk_indices(logits, lengths, topk)
            slots = dsa_kernels.indices_to_slots(idx, req_to_token, req_idx.long())
            return dsa_kernels.sparse_mla(
                q_absorbed, q_pe, kv_buffer, slots, lengths, topk, self.scaling, self.kv_lora_rank
            )

        # Extend: the indexer is replicated and MLA heads are TP-sharded, so each
        # rank scores only tokens t with t % tp == rank, then all-to-all swaps
        # (all tokens, local heads) <-> (local tokens, all heads) around FA3.
        group = get_parallel().attn_tp_group
        tp, rank = get_parallel().attn_tp_size, get_parallel().attn_tp_rank
        num_tokens = q_absorbed.shape[0]
        local_tokens = -(-num_tokens // tp)
        seq_lens_cpu = forward_batch.seq_lens_cpu
        seq_lens = (seq_lens_cpu if seq_lens_cpu is not None else forward_batch.seq_lens).tolist()
        extend_lens = list(forward_batch.extend_seq_lens_cpu)
        slot_chunks, length_chunks = [], []
        offset = 0
        for req, seq_len, ext_len in zip(
            forward_batch.req_pool_indices.tolist(), seq_lens, extend_lens
        ):
            prefix = seq_len - ext_len
            end = offset + ext_len
            t_first = offset + (rank - offset) % tp
            offset = end
            if t_first >= end:
                continue
            req_slots = req_to_token[req, :seq_len]
            n_local = -(-(end - t_first) // tp)
            first_len = prefix + (t_first - (end - ext_len)) + 1
            rows = max(1, min(n_local, _DSA_CHUNK_ELEMS // seq_len))
            for r0 in range(0, n_local, rows):
                r1 = min(r0 + rows, n_local)
                t0, t1 = t_first + r0 * tp, t_first + (r1 - 1) * tp + 1
                chunk_len = first_len + r0 * tp
                s_end = first_len + (r1 - 1) * tp
                lengths = torch.arange(
                    chunk_len, s_end + 1, tp, dtype=torch.int32, device=q_pe.device
                )
                if key_scale is not None:
                    chunk_slots = req_slots[:s_end].long()
                    logits = dsa_kernels.extend_logits_deepgemm(
                        index_q[t0:t1:tp].contiguous(), index_w[t0:t1:tp].contiguous(),
                        index_keys[chunk_slots], key_scale[chunk_slots], lengths,
                    )
                else:
                    logits = dsa_kernels.extend_logits(
                        index_q[t0:t1:tp], index_w[t0:t1:tp], index_keys, None,
                        req_slots[:s_end], chunk_len, tp,
                    )
                idx = dsa_kernels.topk_indices(logits, lengths, topk)
                del logits
                slot_chunks.append(dsa_kernels.indices_to_slots(idx, req_slots))
                length_chunks.append(lengths)
        pad_rows = local_tokens - sum(chunk.shape[0] for chunk in length_chunks)
        if pad_rows:
            pad_slots = torch.full((pad_rows, topk), -1, dtype=torch.int32, device=q_pe.device)
            pad_slots[:, 0] = 0
            slot_chunks.append(pad_slots)
            length_chunks.append(torch.ones(pad_rows, dtype=torch.int32, device=q_pe.device))
        slots = torch.cat(slot_chunks) if len(slot_chunks) > 1 else slot_chunks[0]
        lengths = torch.cat(length_chunks) if len(length_chunks) > 1 else length_chunks[0]

        if tp == 1:
            return dsa_kernels.sparse_mla(
                q_absorbed, q_pe, kv_buffer, slots, lengths, topk, self.scaling, self.kv_lora_rank
            )
        q_local = _tokens_to_heads(group, tp, (q_absorbed, q_pe), local_tokens)
        latent = dsa_kernels.sparse_mla(
            q_local[..., : self.kv_lora_rank], q_local[..., self.kv_lora_rank:], kv_buffer,
            slots, lengths, topk, self.scaling, self.kv_lora_rank,
        )
        return _heads_to_tokens(group, tp, latent, num_tokens)


def attach_indexer(attn, config, quant_config, prefix: str) -> None:
    """Build the trained indexer on an opti MLA layer when index_topk is set."""
    attn.indexer = None
    attn._index_key_buffer = None
    attn._index_key_scale = None
    if getattr(config, "index_topk", None) is None:
        return
    if _DSA_INDEX_DTYPE not in ("bf16", "fp8"):
        raise ValueError(
            f"YOUTU_DSA_INDEX_DTYPE must be bf16 or fp8, got {_DSA_INDEX_DTYPE!r}"
        )
    attn.indexer = YoutuVLIndexer(
        config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)
    )
    for name, val in _RealDsaMLA.__dict__.items():
        if callable(val) and not name.startswith("__"):
            if name not in type(attn).__dict__:
                setattr(type(attn), name, val)
    _install_dsa_kv_budget()
