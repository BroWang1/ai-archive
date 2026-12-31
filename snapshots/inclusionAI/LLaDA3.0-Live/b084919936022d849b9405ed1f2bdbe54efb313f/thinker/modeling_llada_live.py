"""LLaDA3 Live self-speculative Thinker, with PyTorch and fused CUDA inference."""

import math
import threading
from contextlib import contextmanager
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_llada_live import LLaDA3LiveConfig, LLaDA3LiveThinkerConfig
from .decoding_llada_live import Generation, Sampler, generate_tokens, prefill_chunks

# Transformers 5.2 stages direct dependencies only. Keep the Triton modules
# discoverable for offline HF loading without importing them on a CPU.
if TYPE_CHECKING:
    from .causal_llada_live import causal_block  # noqa: F401
    from .experts_llada_live import Experts  # noqa: F401
    from .gates_llada_live import gated_rows  # noqa: F401
    from .duplex_protocol import DelegationStream  # noqa: F401
    from .preview_llada_live import bidir_conv4  # noqa: F401
    from .processing_llada_live import role_header_ids  # noqa: F401
    from .system_prompt import session_prompt  # noqa: F401
    from .topk_llada_live import top32  # noqa: F401


class LLaDA3LiveRMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x, gate=None):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        if gate is not None:
            y = y * gate.float().sigmoid()
        return (y * self.weight.float()).to(x.dtype)


class LLaDA3LiveMLP(nn.Module):
    def __init__(self, config, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LLaDA3LiveGate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.zeros(config.num_experts, config.hidden_size))
        self.register_buffer("expert_bias", torch.zeros(config.num_experts))

    def forward(self, x, verify=False):
        c = self.config
        # Expert bias affects selection only. Mixture weights use the original probabilities.
        inputs, weight = x.float(), self.weight.float()
        # Matrix-vector and matrix-matrix routing use different FP32 reductions.
        # Match a one-token call for each row in a verification tile.
        if verify:
            scores = torch.cat([F.linear(row, weight) for row in inputs.split(1)]).sigmoid()
        else:
            scores = F.linear(inputs, weight).sigmoid()
        grouped = (scores + self.expert_bias.float()).view(len(x), c.n_group, -1)
        best = grouped.topk(2).values.sum(-1).topk(c.topk_group).indices
        mask = grouped.new_zeros(grouped.shape[:2], dtype=torch.bool).scatter_(1, best, True)
        ranked = grouped.masked_fill(~mask.unsqueeze(-1), -torch.inf).flatten(1)
        indices = ranked.topk(c.num_experts_per_tok).indices
        weights = scores.gather(1, indices)
        if c.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        return indices, weights * c.routed_scaling_factor


class LLaDA3LiveMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = LLaDA3LiveGate(config)
        self.experts = nn.ModuleList(
            LLaDA3LiveMLP(config, config.moe_intermediate_size) for _ in range(config.num_experts)
        )
        self.shared_experts = LLaDA3LiveMLP(config, config.moe_shared_expert_intermediate_size)

    def forward(self, x, verify=False):
        indices, weights = self.gate(x, verify=verify)
        # Sort assignments once and only run active experts.
        expert_ids, order = indices.flatten().sort()
        active, sizes = expert_ids.unique_consecutive(return_counts=True)
        routed = x.index_select(0, order // indices.size(-1))
        parts = routed.split(sizes.tolist())
        values = torch.cat([self.experts[i](part) for i, part in zip(active.tolist(), parts)])
        values = torch.empty_like(values).index_copy_(0, order, values).view(*indices.shape, -1)
        result = (values.float() * weights.unsqueeze(-1)).sum(1)
        return self.shared_experts(x) + result.to(x.dtype)


def _rotate(x, positions, theta):
    # Even/odd pairs are interleaved in both MLA projections.
    dim = x.size(-1)
    freq = theta ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
    phase = positions[:, None, None].float() * freq
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = phase.cos(), phase.sin()
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class LLaDA3LiveMLA(nn.Module):
    """Multi-head latent attention. Draft queries see the entire proposed block."""

    def __init__(self, config):
        super().__init__()
        c = self.config = config
        self.q_a_proj = nn.Linear(c.hidden_size, c.q_lora_rank, bias=False)
        self.q_a_layernorm = LLaDA3LiveRMSNorm(c.q_lora_rank, c.rms_norm_eps)
        self.q_b_proj = nn.Linear(c.q_lora_rank, c.num_attention_heads * c.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(c.hidden_size, c.kv_lora_rank + c.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = LLaDA3LiveRMSNorm(c.kv_lora_rank, c.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            c.kv_lora_rank, c.num_attention_heads * (c.qk_nope_head_dim + c.v_head_dim), bias=False
        )
        self.g_proj = nn.Linear(c.hidden_size, c.num_attention_heads, bias=False)
        self.dense = nn.Linear(c.num_attention_heads * c.v_head_dim, c.hidden_size, bias=False)

    def forward(self, x, positions, past, preview, verify):
        c = self.config
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x))).view(len(x), c.num_attention_heads, -1)
        q, qr = q.split([c.qk_nope_head_dim, c.qk_rope_head_dim], -1)
        latent, kr = self.kv_a_proj_with_mqa(x).split([c.kv_lora_rank, c.qk_rope_head_dim], -1)
        kv = self.kv_b_proj(self.kv_a_layernorm(latent)).view(len(x), c.num_attention_heads, -1)
        k, v = kv.split([c.qk_nope_head_dim, c.v_head_dim], -1)
        q = torch.cat((q, _rotate(qr, positions, c.rope_theta)), -1)
        kr = _rotate(kr.unsqueeze(1), positions, c.rope_theta)
        k = torch.cat((k, kr.expand_as(qr)), -1)
        if past is not None:
            k = torch.cat((past[0], k))
            v = torch.cat((past[1], v))

        def attend(queries, keys, values, mask=None, causal=False):
            return (
                F.scaled_dot_product_attention(
                    queries.transpose(0, 1).unsqueeze(0),
                    keys.transpose(0, 1).unsqueeze(0),
                    values.transpose(0, 1).unsqueeze(0),
                    attn_mask=mask,
                    is_causal=causal,
                )
                .squeeze(0)
                .transpose(0, 1)
            )

        if verify:
            # Use the exact visible prefix for every query. A masked longer
            # BF16 SDPA reduction can break AR parity on near-tied logits.
            first = len(k) - len(x) + 1
            out = torch.cat([attend(q[i : i + 1], k[: first + i], v[: first + i]) for i in range(len(x))])
        else:
            mask = None
            if not preview and past is not None and len(x) > 1:
                mask = torch.arange(len(k), device=x.device) <= positions[:, None]
            out = attend(q, k, v, mask=mask, causal=not preview and past is None)
        out = out * self.g_proj(x).float().sigmoid().to(x.dtype).unsqueeze(-1)
        lengths = range(len(k) - len(x) + 1, len(k) + 1) if verify else [len(k)]
        return self.dense(out.flatten(1)), [(k[:i], v[:i]) for i in lengths]


class LLaDA3LiveKDA(nn.Module):
    """Gated delta recurrence with a second, strictly future read for self-spec drafts."""

    def __init__(self, config):
        super().__init__()
        c = self.config = config
        width = c.num_attention_heads * c.head_dim
        for name in "qkv":
            setattr(self, name + "_proj", nn.Linear(c.hidden_size, width, bias=False))
            for suffix, size in (("", c.short_conv_kernel_size), ("_right", c.short_conv_kernel_size - 1)):
                conv = nn.Conv1d(width, width, size, groups=width, bias=False)
                setattr(self, name + "_conv1d" + suffix, conv)
        self.A_log = nn.Parameter(torch.zeros(c.num_attention_heads))
        self.dt_bias = nn.Parameter(torch.zeros(width))
        self.f_proj = nn.Linear(c.hidden_size, width, bias=False)
        self.b_proj = nn.Linear(c.hidden_size, c.num_attention_heads, bias=False)
        self.g_proj = nn.Linear(c.hidden_size, width, bias=False)
        self.o_norm = LLaDA3LiveRMSNorm(c.head_dim, c.rms_norm_eps)
        self.o_proj = nn.Linear(width, c.hidden_size, bias=False)

    def _convolve(self, x, past, preview):
        width = self.config.short_conv_kernel_size - 1
        raw = torch.stack([getattr(self, n + "_proj")(x) for n in "qkv"])
        prefix = raw.new_zeros(3, width, raw.size(-1)) if past is None else past[1]
        history = torch.cat((prefix, raw), dim=1)
        weight = torch.stack([getattr(self, n + "_conv1d").weight[:, 0] for n in "qkv"])
        values = (history.unfold(1, width + 1, 1).float() * weight[:, None].float()).sum(-1)
        if preview:
            right = torch.stack([getattr(self, n + "_conv1d_right").weight[:, 0] for n in "qkv"])
            future = F.pad(raw, (0, 0, 0, width))[:, 1:].unfold(1, width, 1)
            values = values + (future.float() * right[:, None].float()).sum(-1)
        return F.silu(values).unflatten(-1, (-1, self.config.head_dim)), history

    def forward(self, x, positions, past, preview, verify):
        c = self.config
        qkv, history = self._convolve(x, past, preview)
        q, k, v = qkv.to(x.dtype).float().unbind(0)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / math.sqrt(c.head_dim)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        logits = (self.f_proj(x).float() + self.dt_bias.float()).view_as(q)
        decay = (c.kda_lower_bound * (self.A_log.float().exp()[:, None] * logits).sigmoid()).exp()
        beta = self.b_proj(x).float().sigmoid()
        state = q.new_zeros(c.num_attention_heads, c.head_dim, c.head_dim) if past is None else past[0]

        def read(s, vector):
            return torch.bmm(vector.unsqueeze(1), s).squeeze(1)

        def update(s, i):
            s = s * decay[i, :, :, None]
            delta = (v[i] - read(s, k[i])) * beta[i, :, None]
            return s + k[i].unsqueeze(-1) * delta.unsqueeze(1)

        outputs, snapshots = [], []
        width = c.short_conv_kernel_size - 1
        for i in range(len(x)):
            state = update(state, i)
            outputs.append(read(state, q[i]))
            if verify or i == len(x) - 1:
                snapshots.append((state, history[:, i + 1 : i + 1 + width].clone()))
        if preview:
            # Prefix state participates only in the forward scan. Read before
            # writing so that a token never contributes twice to its own output.
            reverse = torch.zeros_like(state)
            for i in reversed(range(len(x))):
                outputs[i] = outputs[i] + read(reverse, q[i])
                reverse = update(reverse, i)

        out = self.o_norm(torch.stack(outputs).to(x.dtype), self.g_proj(x).view_as(q))
        return self.o_proj(out.flatten(1)), snapshots


class LLaDA3LiveDecoderLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        attention = LLaDA3LiveKDA if (index + 1) % config.layer_group_size else LLaDA3LiveMLA
        self.attention = attention(config)
        self.input_layernorm = LLaDA3LiveRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = LLaDA3LiveRMSNorm(config.hidden_size, config.rms_norm_eps)
        if index < config.first_k_dense_replace:
            self.mlp = LLaDA3LiveMLP(config, config.intermediate_size)
        else:
            self.mlp = LLaDA3LiveMoE(config)

    def forward(self, x, positions, past, preview, verify):
        out, snapshots = self.attention(self.input_layernorm(x), positions, past, preview, verify)
        x = x + out
        h = self.post_attention_layernorm(x)
        out = self.mlp(h, verify=verify) if isinstance(self.mlp, LLaDA3LiveMoE) else self.mlp(h)
        return x + out, snapshots


class LLaDA3LiveTextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            LLaDA3LiveDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = LLaDA3LiveRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, offset=0, past=None, preview=False, verify=False):
        positions = torch.arange(offset, offset + len(x), device=x.device)
        states = []
        for i, layer in enumerate(self.layers):
            x, snapshots = layer(x, positions, None if past is None else past[i], preview, verify)
            if not preview:
                states.append(snapshots)
        return self.norm(x), states


class LLaDA3LiveForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = LLaDA3LiveTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def new_cache(self, capacity):
        return LLaDA3LiveCache(capacity)

    def forward(self, x, *, logits_to_keep=0, **kwargs):
        hidden, states = self.model(x, **kwargs)
        logits = self.lm_head(hidden[-logits_to_keep:])
        logits[..., self.config.mask_token_id] = -torch.inf
        logits[..., self.config.self_spec_config["valid_vocab_size"] :] = -torch.inf
        return logits, states

    def _run(self, ids, cache, mode="clean", *, embeds=None, rows=None, span=None, prefill=None):
        x = self.model.word_embeddings(ids) if embeds is None else embeds
        hidden, records = self.model(
            x, offset=cache.length, past=cache.layers, preview=mode == "preview", verify=mode == "verify"
        )
        if mode == "clean":
            cache.publish(records, -1)
        logits = self.lm_head(hidden[rows]).float() if rows is not None else None
        return logits, records


class LLaDA3LiveCache:
    """Committed PyTorch KDA states, convolution histories and MLA keys/values."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.reset()

    def reset(self):
        self.layers = None
        self.length = 0

    def advance(self, n):
        if not 0 <= n <= self.capacity - self.length:
            raise ValueError("Cache capacity exceeded")
        self.length += n

    def get_seq_length(self, layer_idx=0):
        return self.length

    def publish(self, records, index):
        index = int(index)
        self.layers = [layer[index] for layer in records]


class LLaDA3LiveAudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.encoder_attention_heads
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(self, name, nn.Linear(config.d_model, config.d_model))

    def forward(self, x, window):
        projections = [
            layer(x).view(len(x), self.heads, -1).transpose(0, 1).unsqueeze(0).split(window, dim=2)
            for layer in (self.q_proj, self.k_proj, self.v_proj)
        ]
        parts = [F.scaled_dot_product_attention(q, k, v) for q, k, v in zip(*projections)]
        out = torch.cat(parts, dim=2).squeeze(0).transpose(0, 1)
        return self.out_proj(out.reshape_as(x))


class LLaDA3LiveAudioEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.self_attn = LLaDA3LiveAudioAttention(config)
        self.final_layer_norm = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, config.d_model)

    def forward(self, x, window):
        x = x + self.self_attn(self.self_attn_layer_norm(x), window)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class LLaDA3LiveAudioEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        channels = config.downsample_hidden_size
        self.conv1 = nn.Conv2d(1, channels, 3, 2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 2, padding=1)
        self.conv3 = nn.Conv2d(channels, channels, 3, 2, padding=1)
        self.conv_out = nn.Linear(channels * ((config.num_mel_bins + 7) // 8), config.d_model, bias=False)
        self.layers = nn.ModuleList(
            LLaDA3LiveAudioEncoderLayer(config) for _ in range(config.encoder_layers)
        )
        self.layer_norm = nn.LayerNorm(config.d_model)

    def cnn(self, mel):
        """Encode padded mel chunks, restarting sinusoidal positions in each chunk."""
        x = mel.unsqueeze(1)
        x = F.gelu(self.conv3(F.gelu(self.conv2(F.gelu(self.conv1(x))))))
        x = self.conv_out(x.permute(0, 3, 1, 2).flatten(2))
        steps, half = x.size(1), self.config.d_model // 2
        freq = torch.exp(
            torch.arange(half, dtype=torch.float32, device=x.device) * (-math.log(10000) / (half - 1))
        )
        pos = torch.arange(steps, device=x.device)[:, None] * freq
        return x + torch.cat([pos.sin(), pos.cos()], -1).to(x.dtype)

    def window(self, x, window):
        for layer in self.layers:
            x = layer(x, window)
        return self.layer_norm(x)

    def forward(self, mel, length):
        c = self.config
        chunk = c.n_window * 2
        if not 0 < length <= mel.size(-1) or mel.size(0) != c.num_mel_bins:
            raise ValueError("Invalid audio feature dimensions or length")
        mel = F.pad(mel[:, :length], (0, -length % chunk)).to(self.conv1.weight)
        x = self.cnn(mel.reshape(c.num_mel_bins, -1, chunk).transpose(0, 1))
        steps = x.size(1)
        count = (length // chunk) * steps + (length % chunk + 7) // 8
        return self.window(x.flatten(0, 1)[:count], steps * (c.n_window_infer // chunk))


class LLaDA3LiveMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(config.d_model, config.adapter_hidden_dim),
            nn.GELU(),
            nn.Linear(config.adapter_hidden_dim, config.adapter_output_dim),
        )

    def forward(self, features):
        return self.projector(features)


class LLaDA3LivePreTrainedModel(PreTrainedModel):
    config_class = LLaDA3LiveConfig
    _no_split_modules = ["LLaDA3LiveDecoderLayer", "LLaDA3LiveAudioEncoderLayer"]
    # The duplex exports also store recurrent parameters and router bias in FP32.
    _keep_in_fp32_modules_strict = [
        "q_conv1d_right", "k_conv1d_right", "v_conv1d_right", "A_log", "dt_bias", "expert_bias"
    ]
    _supports_sdpa = True


class LLaDA3LiveThinkerForConditionalGeneration(LLaDA3LivePreTrainedModel, GenerationMixin):
    config_class = LLaDA3LiveThinkerConfig

    def __init__(self, config):
        super().__init__(config)
        self.audio_encoder = LLaDA3LiveAudioEncoder(config.audio_config)
        self.multi_modal_projector = LLaDA3LiveMultiModalProjector(config.audio_config)
        self.language_model = LLaDA3LiveForCausalLM(config.text_config)
        self._cuda_backend = None
        self._duplex_audio_graphs = None
        self._generation_lock = threading.Lock()
        self._cache_owner = object()
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.model.word_embeddings

    def get_output_embeddings(self):
        return self.language_model.lm_head

    def _apply(self, fn, recurse=True):
        # Moving a model invalidates packed views, captured graphs and old caches.
        self._cuda_backend = None
        self._duplex_audio_graphs = None
        self._cache_owner = object()
        return super()._apply(fn, recurse=recurse)

    @contextmanager
    def _engine(self, graph=False):
        weight = self.get_input_embeddings().weight
        if weight.is_cuda and weight.dtype == torch.bfloat16 and find_spec("triton") is not None:
            from .modeling_llada_live_cuda import LLaDA3LiveCudaBackend

            # The packed weights and the graph workspace belong to this model.
            with self._generation_lock, torch.cuda.device(weight.device):
                if self._cuda_backend is None:
                    self._cuda_backend = LLaDA3LiveCudaBackend(self.language_model)
                try:
                    yield self._cuda_backend
                finally:
                    if graph:
                        torch.cuda.current_stream().synchronize()
        elif graph:
            raise ValueError("CUDA graphs require a single BF16 CUDA device and Triton")
        else:
            yield self.language_model

    def clear_generation_cache(self):
        """Release captured CUDA graphs without resetting caller-owned conversations."""
        with self._generation_lock:
            self._duplex_audio_graphs = None
            if self._cuda_backend is not None:
                self._cuda_backend._session = None

    def new_cache(self, capacity):
        """Create one caller-owned conversation, measured in prompt and completion tokens."""
        if (
            type(capacity) is not int
            or not 1 <= capacity <= self.config.text_config.max_position_embeddings
        ):
            raise ValueError("Invalid cache capacity")
        with self._engine() as engine:
            cache = engine.new_cache(capacity)
            cache._owner = self._cache_owner
            return cache

    @torch.inference_mode()
    def audio_embeddings(
        self,
        input_ids,
        audio_input_features=None,
        audio_input_feature_lengths=None,
        audio_input_mask=None,
    ):
        """Substitute projected audio at the processor's exact placeholder positions."""
        if input_ids is None or input_ids.ndim != 2:
            raise ValueError("Audio requires [batch, sequence] input_ids")
        device = self.get_input_embeddings().weight.device
        input_ids = input_ids.to(device)
        mask = input_ids.eq(self.config.audio_token_id)
        if audio_input_mask is not None and not torch.equal(mask, audio_input_mask.to(device, torch.bool)):
            raise ValueError("Audio mask must match the audio placeholder tokens")
        if audio_input_features is None:
            if mask.any() or audio_input_feature_lengths is not None:
                raise ValueError("Missing audio features for audio placeholders")
            return None
        c = self.config.audio_config
        features, lengths = audio_input_features, audio_input_feature_lengths
        if features.ndim != 3 or features.size(1) != c.num_mel_bins or not len(features):
            raise ValueError("Expected [audio segments, mel bins, padded frames]")
        if (
            lengths is None
            or lengths.shape != (len(features),)
            or lengths.dtype not in (torch.int32, torch.long)
        ):
            raise ValueError("Each recording requires one integer feature length")
        if (
            features.size(-1) % (2 * c.n_window)
            or (lengths <= 0).any()
            or (lengths > features.size(-1)).any()
        ):
            raise ValueError("Invalid audio padding or feature lengths")
        features = features.to(self.audio_encoder.conv1.weight)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite mel input")
        chunks = [
            self.multi_modal_projector(self.audio_encoder(mel, length))
            for mel, length in zip(features, lengths.tolist())
        ]
        if sum(map(len, chunks)) != int(mask.sum()):
            raise ValueError("Audio feature and placeholder counts do not match")
        embeds = self.get_input_embeddings()(input_ids)
        embeds[mask] = torch.cat(chunks).to(embeds)
        return embeds

    def _inputs(
        self,
        input_ids,
        inputs_embeds,
        attention_mask,
        position_ids,
        past_key_values,
        audio_input_mask,
        audio_input_features,
        audio_input_feature_lengths,
        budget=0,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide either input_ids or inputs_embeds")
        weight = self.get_input_embeddings().weight
        c = self.config.text_config
        data = input_ids if input_ids is not None else inputs_embeds
        if data.ndim != (2 if input_ids is not None else 3) or not data.numel():
            raise ValueError(
                "Expected nonempty [batch, sequence] IDs or [batch, sequence, hidden] embeddings"
            )
        batch, n = data.shape[:2]
        prefix, capacity = 0, c.max_position_embeddings
        if past_key_values is not None:
            if batch != 1 or getattr(past_key_values, "_owner", None) is not self._cache_owner:
                raise ValueError("Use model.new_cache(capacity) for one request on this model and device")
            prefix, capacity = past_key_values.length, past_key_values.capacity
        valid = torch.ones((batch, n), dtype=torch.bool, device=weight.device)
        if attention_mask is not None:
            valid = attention_mask.to(weight.device, torch.bool)
            if prefix and valid.shape == (batch, prefix + n) and valid[:, :prefix].all():
                valid = valid[:, prefix:]
            if valid.shape != (batch, n) or not valid.any(-1).all():
                raise ValueError("Each row needs at least one unmasked input token")
        if prefix + int(valid.sum(-1).max()) + budget > capacity:
            raise ValueError("Prompt, prefix and output budget exceed cache capacity")
        if position_ids is not None:
            expected = valid.long().cumsum(-1) - 1 + prefix
            if position_ids.shape != valid.shape or not torch.equal(
                position_ids.to(weight.device)[valid], expected[valid]
            ):
                raise ValueError("Expected contiguous position_ids starting at the cached prefix length")
        if input_ids is None:
            if any(
                arg is not None
                for arg in (audio_input_mask, audio_input_features, audio_input_feature_lengths)
            ):
                raise ValueError("Use audio features or inputs_embeds, not both")
            if data.size(-1) != c.hidden_size or data.dtype != weight.dtype or data.device != weight.device:
                raise ValueError("inputs_embeds must match the embedding weight's width, dtype and device")
            return inputs_embeds, valid

        ids = input_ids.to(weight.device)
        if (
            ids.dtype not in (torch.long, torch.int32)
            or not ((ids >= 0) & (ids < c.self_spec_config["valid_vocab_size"])).all()
        ):
            raise ValueError("Invalid input tokens")
        if (ids.eq(self.config.audio_token_id) & ~valid).any():
            raise ValueError("Audio positions must be unpadded")
        embeds = self.audio_embeddings(
            ids, audio_input_features, audio_input_feature_lengths, audio_input_mask
        )
        if embeds is None:
            embeds = self.get_input_embeddings()(ids)
        return embeds, valid

    @torch.inference_mode()
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        audio_input_mask=None,
        audio_input_features=None,
        audio_input_feature_lengths=None,
        logits_to_keep=0,
        return_dict=True,
        *,
        inputs_embeds=None,
        position_ids=None,
        past_key_values=None,
        use_cache=True,
    ):
        """Causal scores for the new input. A single request may retain its prefix."""
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a nonnegative integer")
        x, valid = self._inputs(
            input_ids,
            inputs_embeds,
            attention_mask,
            position_ids,
            past_key_values,
            audio_input_mask,
            audio_input_features,
            audio_input_feature_lengths,
        )
        if use_cache and past_key_values is None and len(x) == 1:
            past_key_values = self.new_cache(
                min(self.config.text_config.max_position_embeddings, max(4096, x.size(1)))
            )
        logits = []
        with self._engine() as engine:
            for row, mask in zip(x, valid):
                prompt = row[mask]
                cache = past_key_values if past_key_values is not None else engine.new_cache(len(prompt))
                kept = mask[-logits_to_keep:]
                start = len(prompt) - int(kept.sum())
                parts = []
                for i, j in prefill_chunks(len(prompt)):
                    rows = slice(max(0, start - i), None) if j > start else None
                    scores, _ = engine._run(
                        None, cache, embeds=prompt[i:j], rows=rows, span=cache.length + j - i
                    )
                    cache.advance(j - i)
                    if scores is not None:
                        parts.append(scores)
                padded = row.new_zeros((len(kept), self.config.text_config.vocab_size), dtype=torch.float32)
                if parts:
                    padded[kept] = torch.cat(parts)
                logits.append(padded)
        output = CausalLMOutputWithPast(
            logits=torch.stack(logits), past_key_values=past_key_values if use_cache else None
        )
        return output if return_dict else output.to_tuple()

    def generate_self_spec(self, input_ids=None, *, block_size=None, verify_width=None, **kwargs):
        """Draft in parallel, then verify with the same model's causal pass."""
        if verify_width is None:
            verify_width = self.config.text_config.self_spec_config["block_size"]
        return self.generate(input_ids, block_size=block_size, verify_width=verify_width, **kwargs)

    @torch.inference_mode()
    def generate(
        self,
        input_ids=None,
        attention_mask=None,
        audio_input_mask=None,
        audio_input_features=None,
        audio_input_feature_lengths=None,
        *,
        inputs_embeds=None,
        position_ids=None,
        past_key_values=None,
        max_new_tokens=None,
        block_size=None,
        verify_width=None,
        eos_token_id=None,
        pad_token_id=None,
        do_sample=False,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        generator=None,
        use_cuda_graph=False,
        return_stats=False,
        streamer=None,
        speech_policy=None,
    ):
        """AR by default. An explicit verify_width > 1 retains the earlier self-spec API."""
        c = self.config.text_config
        if past_key_values is not None and use_cuda_graph:
            raise ValueError("Retained HF caches require eager execution with use_cuda_graph=False")
        b = c.self_spec_config["block_size"] if block_size is None else block_size
        if type(b) is not int or b not in (8, 16, 32):
            raise ValueError("Expected block_size in 8, 16, 32")
        w = 1 if verify_width is None else verify_width
        if type(w) is not int or not 1 <= w <= b:
            raise ValueError(f"verify_width must be in [1, {b}]")
        if max_new_tokens is None:
            max_new_tokens = self.generation_config.max_new_tokens or 256
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        eos = c.eos_token_id if eos_token_id is None else eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos or ())
        pad = c.pad_token_id if pad_token_id is None else pad_token_id
        sampler = Sampler(c, do_sample, temperature, top_k, top_p, generator)
        x, valid = self._inputs(
            input_ids,
            inputs_embeds,
            attention_mask,
            position_ids,
            past_key_values,
            audio_input_mask,
            audio_input_features,
            audio_input_feature_lengths,
            budget=max_new_tokens,
        )
        if (streamer is not None or return_stats) and len(x) != 1:
            raise ValueError("streamer and return_stats require one request")
        if speech_policy is not None and len(x) != 1:
            raise ValueError("A duplex speech policy belongs to one session")
        ids = input_ids.to(x.device) if input_ids is not None else None
        replies = []
        with self._engine(use_cuda_graph) as engine:
            sampler.kernels = getattr(engine, "sampling_kernels", None)
            for i, mask in enumerate(valid):
                tokens, stats = generate_tokens(
                    engine,
                    ids[i] if ids is not None else None,
                    x[i, mask],
                    sampler,
                    max_new_tokens=max_new_tokens,
                    stops=stops,
                    block_size=b,
                    verify_width=w,
                    past_key_values=past_key_values,
                    use_cuda_graph=use_cuda_graph,
                    streamer=streamer,
                    speech_policy=speech_policy,
                )
                replies.append(tokens)
        sequences = nn.utils.rnn.pad_sequence(replies, batch_first=True, padding_value=pad)
        if ids is not None:
            sequences = torch.cat((ids, sequences), dim=1)
        return Generation(sequences, stats) if return_stats else sequences


class LLaDA3LiveForConditionalGeneration(LLaDA3LivePreTrainedModel, GenerationMixin):
    """Unified LLaDA3 Live entry point. This checkpoint contains the self-spec Thinker."""

    def __init__(self, config):
        super().__init__(config)
        self.thinker = LLaDA3LiveThinkerForConditionalGeneration(config.thinker_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.thinker.get_input_embeddings()

    def get_output_embeddings(self):
        return self.thinker.get_output_embeddings()

    def new_cache(self, capacity):
        return self.thinker.new_cache(capacity)

    def _require_duplex(self):
        if not self.config.duplex:
            raise ValueError("This checkpoint has no duplex protocol. Use a duplex-trained Thinker export.")

    def prepare_duplex_audio(self):
        """Optionally capture the audio windows once before opening any sessions."""
        self._require_duplex()
        from .duplex_llada_live import prepare_duplex_audio

        return prepare_duplex_audio(self)

    def new_duplex_session(
        self, tokenizer=None, *, system_prompt=None, mode="ar", capacity=32768,
        sampling="greedy", **sampling_options,
    ):
        """Open one ordered, stateful stream of 400 ms audio chunks."""
        self._require_duplex()
        from .duplex_llada_live import LLaDA3LiveDuplexSession

        if tokenizer is None:
            if not hasattr(self, "_duplex_tokenizer"):
                self._duplex_tokenizer = AutoTokenizer.from_pretrained(
                    self.name_or_path, local_files_only=True, trust_remote_code=True
                )
            tokenizer = self._duplex_tokenizer
        return LLaDA3LiveDuplexSession(
            self, tokenizer, system_prompt=system_prompt, mode=mode, capacity=capacity,
            sampling=sampling, **sampling_options,
        )

    def clear_generation_cache(self):
        self.thinker.clear_generation_cache()

    def audio_embeddings(self, input_ids, *args, **kwargs):
        return self.thinker.audio_embeddings(input_ids, *args, **kwargs)

    def forward(self, input_ids=None, **kwargs):
        return self.thinker(input_ids, **kwargs)

    def generate(self, input_ids=None, **kwargs):
        if kwargs.get("max_new_tokens") is None:
            kwargs["max_new_tokens"] = self.generation_config.max_new_tokens
        return self.thinker.generate(input_ids, **kwargs)

    def generate_self_spec(self, input_ids=None, **kwargs):
        if kwargs.get("max_new_tokens") is None:
            kwargs["max_new_tokens"] = self.generation_config.max_new_tokens
        return self.thinker.generate_self_spec(input_ids, **kwargs)
