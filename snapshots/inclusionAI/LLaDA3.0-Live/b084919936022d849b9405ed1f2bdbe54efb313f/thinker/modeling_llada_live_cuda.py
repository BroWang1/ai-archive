"""Single-GPU BF16 kernels using the public LLaDA3 Live checkpoint layout."""

import torch
from torch.nn import functional as F

from .causal_llada_live import causal_block, publish_verified
from .experts_llada_live import Dense, Experts, pack_rows
from .gates_llada_live import gated_rows, mla_gate, residual_norm
from .preview_llada_live import bidir_conv4, llada_hybrid_bidir_kda_preview
from .topk_llada_live import accept_and_correct, can_select_top32, top32


class LLaDA3LiveCudaCache:
    """Only [0, length) is committed. Verification may write stale KV beyond it."""

    def __init__(self, device, capacity):
        self.capacity = capacity
        self.slots = torch.zeros(1, device=device, dtype=torch.int32)
        self.offset = torch.zeros(1, device=device, dtype=torch.long)
        # A final draft can extend beyond the caller's remaining token budget.
        # Only accepted inputs may advance the logical length up to capacity.
        scratch = capacity + 32
        self.axis = torch.arange(scratch, device=device)
        self.kv = torch.zeros(6, scratch, 576, device=device, dtype=torch.bfloat16)
        self.state = torch.zeros(18, 1, 16, 128, 128, device=device, dtype=torch.float32)
        self.conv = torch.zeros(18, 1, 3, 6144, device=device, dtype=torch.bfloat16)
        self.length = 0

    @torch.inference_mode()
    def reset(self):
        self.offset.zero_()
        self.length = 0
        self.state.zero_()
        self.conv.zero_()
        self.kv.zero_()

    def advance(self, n):
        if not 0 <= n <= self.capacity - self.length:
            raise ValueError("Cache capacity exceeded")
        self.length += n
        self.offset.fill_(self.length)

    def get_seq_length(self, layer_idx=0):
        return self.length

    def publish(self, records, index):
        # index 0 commits the anchor. It is not a count of all inputs.
        for history, windows, state, states in records:
            publish_verified(history, windows, state, states, self.slots, index)


class _KDA:
    def __init__(self, index, attention):
        self.i = index - index // 4
        self.qkvbfg = pack_rows(getattr(attention, name + "_proj").weight for name in "qkvbfg")
        self.conv = torch.cat([getattr(attention, name + "_conv1d").weight[:, 0] for name in "qkv"]).float()
        self.conv_right = pack_rows(
            getattr(attention, name + "_conv1d_right").weight for name in "qkv"
        ).squeeze(1)
        self.A_log = attention.A_log.float()
        self.dt_bias = attention.dt_bias.float()
        self.o_norm = attention.o_norm
        self.o_proj = attention.o_proj

    def __call__(self, x, cache, mode, records, context):
        proj = F.linear(x, self.qkvbfg)
        mixed, beta, forget, gate = proj.split([6144, 16, 2048, 2048], -1)
        history, state = cache.conv[self.i], cache.state[self.i]
        if mode == "preview":
            qkv = bidir_conv4(mixed[None], history, cache.slots, self.conv, self.conv_right)
            q, k, v = qkv.view(1, -1, 3, 16, 128).unbind(2)
            out = llada_hybrid_bidir_kda_preview(
                q,
                k,
                v,
                forget[None],
                beta[None],
                state,
                cache.slots,
                self.A_log,
                self.dt_bias.view(16, 128),
                -5.0,
                fast_scan=True,
                return_parts=True,
            )
        else:
            verify = mode == "verify"
            single = not verify and x.size(0) == 1
            speculative = verify or single
            out, windows, states = causal_block(
                mixed,
                forget,
                beta,
                self.conv,
                history,
                state,
                cache.slots,
                self.A_log,
                self.dt_bias,
                -5.0,
                save_all=speculative,
                commit=not speculative,
                compact=speculative,
            )
            if single:
                publish_verified(history, windows, state, states, cache.slots, cache.slots)
            if verify:
                records.append((history, windows, state, states))
        return self.o_proj(gated_rows(out, gate, self.o_norm.weight, 1e-6, pair=mode == "preview"))


def rotate(x, cos, sin):
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)


def _half_split_projection(weight):
    """Move all 32 even rotary rows before all 32 odd rows in each MLA head."""
    plain, rotary = weight.split([weight.size(-2) - 64, 64], dim=-2)
    return torch.cat((plain, rotary[..., ::2, :], rotary[..., 1::2, :]), dim=-2)


class _MLA:
    def __init__(self, index, attention):
        self.i = index // 4
        # Both projections store interleaved pairs in the checkpoint. Keep
        # reordered copies local so the portable model still sees that order.
        self.qkv_a = torch.cat(
            (
                attention.q_a_proj.weight,
                _half_split_projection(attention.kv_a_proj_with_mqa.weight),
            )
        )
        self.q_b_proj = _half_split_projection(attention.q_b_proj.weight.view(16, 192, 256)).flatten(0, 1)
        self.q_norm = attention.q_a_layernorm.weight
        self.kv_norm = attention.kv_a_layernorm.weight
        # Batched matmul accepts strided heads, including transposed values.
        kv = attention.kv_b_proj.weight.view(16, 256, 512)
        self.wk = kv[:, :128]
        self.wv = kv[:, 128:].transpose(1, 2)
        self.g_proj = attention.g_proj
        self.dense = attention.dense

    @staticmethod
    def _attend(query, memory, mask):
        t = query.shape[0]
        score = (query.view(-1, 576) @ memory.T).view(t, 16, -1).float()
        score.mul_(192**-0.5).masked_fill_(mask, -torch.inf)
        prob = score.softmax(-1).to(query.dtype)
        return (prob.view(t * 16, -1) @ memory[:, :512]).view(t, 16, 512)

    def __call__(self, x, cache, mode, records, context):
        slots, cos, sin, mask = context
        t = x.shape[0]
        qa, lat, kr = F.linear(x, self.qkv_a).split([256, 512, 64], -1)
        q = F.linear(F.rms_norm(qa, (256,), self.q_norm, 1e-6), self.q_b_proj).view(t, 16, 192)
        qn, qr = q.split([128, 64], -1)
        qn = torch.bmm(qn.transpose(0, 1), self.wk).transpose(0, 1)
        query = torch.cat((qn, rotate(qr, cos, sin)), -1)
        kv = torch.cat(
            (
                F.rms_norm(lat, (512,), self.kv_norm, 1e-6),
                rotate(kr[:, None], cos, sin).squeeze(1),
            ),
            -1,
        )
        # Absorb W_k into query and W_v into output. Store only latent + RoPE.
        memory = cache.kv[self.i, : mask.shape[-1]]
        if mode == "preview":
            memory = memory.index_copy(0, slots, kv)
        else:
            memory.index_copy_(0, slots, kv)
        if mode == "clean" and t == 256 and memory.size(0) > 4096:
            # Bound score/softmax temporaries to the original 128-row footprint.
            # The first half has no visible keys in the last 128 rows.
            vals = torch.cat(
                (
                    self._attend(query[:128], memory[:-128], mask[:128, :, :-128]),
                    self._attend(query[128:], memory, mask[128:]),
                )
            )
        else:
            vals = self._attend(query, memory, mask)
        value = torch.bmm(vals.transpose(0, 1), self.wv).transpose(0, 1).contiguous()
        return self.dense(mla_gate(value, self.g_proj(x)).flatten(1))


class _Layer:
    def __init__(self, index, layer):
        self.attention = (_MLA if index % 4 == 3 else _KDA)(index, layer.attention)
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.mlp = (Experts if index else Dense)(layer.mlp)

    def __call__(self, x, residual, *args):
        y, residual = residual_norm(x, residual, self.input_layernorm.weight)
        z = self.attention(y, *args)
        return self.finish(z, residual)

    def finish(self, z, residual):
        h, residual = residual_norm(z, residual, self.post_attention_layernorm.weight)
        return self.mlp(h), residual


class PrefillGraphs:
    """Capture the fixed work between consecutive variable-length MLA calls.

    Using a padded attention span here changes the BF16 result. Keep MLA eager
    and graph the rest of the tile once, independent of prefix length.
    """

    def __init__(self, model, cache):
        self.stages = []
        self.buf = torch.zeros((256, 1536), device=model.device, dtype=model.dtype)
        layers = model.layers
        stream = model._generation_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            cache.reset()
            residual = None
            # These stages always replay serially and in capture order.
            pool = torch.cuda.graph_pool_handle()
            for i in range(0, len(layers), 4):

                def stage(x, r):
                    if i:
                        x, r = layers[i - 1].finish(x, r)
                    for j in range(i, i + 3):
                        x, r = layers[j](x, r, cache, "clean", None, None)
                    return residual_norm(x, r, layers[i + 3].input_layernorm.weight)

                for _ in range(2):
                    stage(self.buf, residual)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream, pool=pool):
                    normalized, residual = stage(self.buf, residual)
                self.stages.append((graph, normalized, layers[i + 3].attention))
            # Every graph after the first updates this allocation in place.
            self.residual = residual
        torch.cuda.current_stream().wait_stream(stream)

    def run(self, x, cache, context):
        for graph, normalized, attention in self.stages:
            self.buf.copy_(x)
            graph.replay()
            x = attention(normalized, cache, "clean", None, context)
        # No logits are needed here. The last MLP has no cache side effects.


def _check_config(config):
    # The Triton kernels have fixed tile shapes and routing semantics. Check
    # them before rebinding any source parameters to fused storage.
    required = dict(
        num_hidden_layers=24,
        hidden_size=1536,
        num_attention_heads=16,
        head_dim=128,
        layer_group_size=4,
        q_lora_rank=256,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        qk_head_dim=192,
        v_head_dim=128,
        rope_interleave=True,
        short_conv_kernel_size=4,
        kda_lower_bound=-5,
        no_kda_lora=True,
        kda_safe_gate=True,
        first_k_dense_replace=1,
        intermediate_size=4608,
        num_shared_experts=1,
        moe_intermediate_size=512,
        moe_shared_expert_intermediate_size=512,
        num_experts=128,
        num_experts_per_tok=8,
        n_group=8,
        topk_group=4,
        score_function="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    for name, expected in required.items():
        if getattr(config, name, None) != expected:
            raise ValueError(f"The CUDA backend requires {name}={expected}")
    spec = getattr(config, "self_spec_config", None) or {}
    if not spec.get("bidirectional_preview") or spec.get("block_size") not in (
        8,
        16,
        32,
    ):
        raise ValueError("The CUDA backend requires bidirectional self-spec blocks of 8, 16 or 32")


class LLaDA3LiveCudaBackend:
    """Inference-only packed views. This object is not part of the HF module tree."""

    sampling_kernels = (top32, can_select_top32, accept_and_correct)

    @torch.inference_mode()
    def __init__(self, language_model):
        self.config = language_model.config
        _check_config(self.config)
        self.word_embeddings = language_model.model.word_embeddings
        self.device = self.word_embeddings.weight.device
        self.dtype = self.word_embeddings.weight.dtype
        if self.device.type != "cuda" or self.dtype != torch.bfloat16:
            raise ValueError("The CUDA backend requires BF16 weights on a single CUDA GPU")
        for name, tensor in language_model.state_dict().items():
            if tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError(f"Expected contiguous weights on {self.device} for {name}")
            if name.endswith("_conv1d_right.weight"):
                if tensor.dtype != torch.float32:
                    raise ValueError("Preserve FP32 right convolutions by loading with dtype='auto'")
            elif tensor.dtype != torch.bfloat16 and not (
                tensor.dtype == torch.float32
                and name.endswith(
                    (
                        ".gate.weight",
                        ".gate.expert_bias",
                        ".A_log",
                        ".dt_bias",
                        "_conv1d.weight",
                    )
                )
            ):
                raise ValueError(f"Expected BF16 weights for {name}")
        self.layers = [_Layer(i, layer) for i, layer in enumerate(language_model.model.layers)]
        self.norm = language_model.model.norm
        self.lm_head = language_model.lm_head
        self._session = None
        self._capture_stream = None

    def new_cache(self, capacity):
        if type(capacity) is not int or not 1 <= capacity <= self.config.max_position_embeddings:
            raise ValueError("Invalid cache capacity")
        return LLaDA3LiveCudaCache(self.device, capacity)

    def _capture_prefill(self, cache):
        return PrefillGraphs(self, cache)

    def _generation_stream(self):
        # The BLAS workspace is per stream. Keep it bounded when length
        # buckets or generation modes change. The Thinker serializes capture.
        if self._capture_stream is None or self._capture_stream.device != self.device:
            self._capture_stream = torch.cuda.Stream(device=self.device)
        return self._capture_stream

    def _run(
        self,
        ids,
        cache,
        mode="clean",
        *,
        embeds=None,
        position_ids=None,
        rows=None,
        span=None,
        prefill=None,
    ):
        x = self.word_embeddings(ids) if embeds is None else embeds
        width = x.shape[0]
        slots = cache.axis[:width] + cache.offset
        pos = slots if position_ids is None else position_ids
        freq = self.config.rope_theta ** (-torch.arange(0, 64, 2, device=x.device, dtype=torch.float32) / 64)
        angle = pos[:, None, None].float() * freq
        end = slots[-1:] if mode == "preview" else slots
        mask = cache.axis[:span][None, None, :] > end[:, None, None]
        context = (slots, angle.cos(), angle.sin(), mask)
        if prefill is not None:
            assert mode == "clean" and rows is None and width == 256
            prefill.run(x, cache, context)
            return None, []
        records = []
        residual = None
        for layer in self.layers:
            x, residual = layer(x, residual, cache, mode, records, context)
        if rows is None:
            return None, records
        x, _ = residual_norm(x, residual, self.norm.weight)
        logits = self.lm_head(x[rows]).float()
        return logits, records
