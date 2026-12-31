# coding=utf-8
"""Standalone HuggingFace PreTrainedModel for LLaDA3LiveTalkerForConditionalGeneration.

Load cleanly via:
    from transformers import AutoModel
    model = AutoModel.from_pretrained(
        "/path/to/LLaDA3LiveTalker",
        trust_remote_code=True,
        dtype="bfloat16",
    ).to("cuda").eval()
    out = model.generate_audio("你好，我是 Live Talker。")
    out.save("demo.wav")
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast, PreTrainedModel
from transformers.activations import ACT2FN

try:
    from .configuration_llada3_live_talker import LLaDA3LiveTalkerConfig
    from .modeling_code2wav_decoder import (
        LLaDA3LiveCode2WavDecoder,
        LLaDA3LiveCode2WavDecoderConfig,
        decode_code2wav_step,
        init_code2wav_stream_state,
    )
    from .text_processing import (
        count_spoken_units,
        normalize_text_optional_zh,
        resolve_language,
        split_en_chunks,
        split_zh_chunks,
    )
except ImportError:
    from configuration_llada3_live_talker import LLaDA3LiveTalkerConfig
    from modeling_code2wav_decoder import (
        LLaDA3LiveCode2WavDecoder,
        LLaDA3LiveCode2WavDecoderConfig,
        decode_code2wav_step,
        init_code2wav_stream_state,
    )
    from text_processing import (
        count_spoken_units,
        normalize_text_optional_zh,
        resolve_language,
        split_en_chunks,
        split_zh_chunks,
    )


# =============================================================================
# 1. Shared Primitives & FP32 RoPE (matches External-RoPE precision)
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        normed = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _apply_rope_half_fp32(x: Tensor, positions: Tensor, head_dim: int, rope_theta: float) -> Tensor:
    """Half-split FP32 RoPE for 1D text and audio positions."""
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq  # [B, T, head_dim//2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [B, T, head_dim]
    cos = emb.cos().unsqueeze(1)  # [B, 1, T, head_dim]
    sin = emb.sin().unsqueeze(1)
    xf = x.float()
    half = head_dim // 2
    rot = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cos + rot * sin).to(x.dtype)


def _rotate_keys_half_delta_fp32(k: Tensor, delta: Tensor, head_dim: int, rope_theta: float) -> Tensor:
    """Rotate cached Talker keys by integer position delta (KV Reindex) in FP32."""
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=k.device, dtype=torch.float32) / head_dim))
    ang = delta.float()[:, None] * inv_freq[None, :]  # [S, head_dim//2]
    cos = ang.cos()[None, None, :, :]
    sin = ang.sin()[None, None, :, :]
    kf = k.float()
    half = head_dim // 2
    x1, x2 = kf[..., :half], kf[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(k.dtype)


def _apply_rope_interleaved_fp32(x: Tensor, positions: Tensor, head_dim: int, rope_theta: float) -> Tensor:
    """Interleaved FP32 RoPE matching TemporalCodebookMTP."""
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim))
    ang = positions.float().unsqueeze(-1) * inv_freq  # [B, T, head_dim//2]
    cos = ang.cos().unsqueeze(1)
    sin = ang.sin().unsqueeze(1)
    xf = x.float()
    even, odd = xf[..., 0::2], xf[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2).to(x.dtype)


def _rotate_keys_interleaved_delta_fp32(k: Tensor, delta: Tensor, head_dim: int, rope_theta: float) -> Tensor:
    """Rotate cached MTP keys by integer position delta (KV Reindex) in FP32."""
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=k.device, dtype=torch.float32) / head_dim))
    ang = delta.float()[:, None] * inv_freq[None, :]  # [S, head_dim//2]
    cos = ang.cos()[None, None, :, :]
    sin = ang.sin()[None, None, :, :]
    kf = k.float()
    even, odd = kf[..., 0::2], kf[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2).to(k.dtype)


# =============================================================================
# 2. Talker 28-Layer Backbone (Exact weight layout matching tts_model.talker.*)
# =============================================================================

class TalkerResizeMLP(nn.Module):
    def __init__(self, input_size: int, intermediate_size: int, output_size: int, act: str = "silu", bias: bool = True):
        super().__init__()
        self.linear_fc1 = nn.Linear(input_size, intermediate_size, bias=bias)
        self.linear_fc2 = nn.Linear(intermediate_size, output_size, bias=bias)
        self.act_fn = ACT2FN[act]

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class TalkerMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str = "silu"):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TalkerAttention(nn.Module):
    def __init__(self, tc: Dict[str, Any]):
        super().__init__()
        self.hidden_size = int(tc["hidden_size"])
        self.num_heads = int(tc["num_attention_heads"])
        self.num_kv_heads = int(tc["num_key_value_heads"])
        self.head_dim = int(tc.get("head_dim", self.hidden_size // self.num_heads))
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rope_theta = float(tc.get("rope_theta", 1000000.0))
        bias = bool(tc.get("attention_bias", False))
        eps = float(tc.get("rms_norm_eps", 1e-6))

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        past_kv: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        B, T, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope_half_fp32(q, positions, self.head_dim, self.rope_theta)
        k = _apply_rope_half_fp32(k, positions, self.head_dim, self.rope_theta)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present = (k, v)

        if self.num_kv_groups > 1:
            k_eff = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_eff = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_eff, v_eff = k, v

        out = F.scaled_dot_product_attention(q, k_eff, v_eff, is_causal=(T > 1 and past_kv is None))
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out), present


class TalkerDecoderLayer(nn.Module):
    def __init__(self, tc: Dict[str, Any]):
        super().__init__()
        h = int(tc["hidden_size"])
        eps = float(tc.get("rms_norm_eps", 1e-6))
        self.input_layernorm = RMSNorm(h, eps=eps)
        self.self_attn = TalkerAttention(tc)
        self.post_attention_layernorm = RMSNorm(h, eps=eps)
        self.mlp = TalkerMLP(h, int(tc["intermediate_size"]), str(tc.get("hidden_act", "silu")))

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        past_kv: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        attn_out, present = self.self_attn(self.input_layernorm(hidden_states), positions, past_kv)
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present


class TalkerInnerModel(nn.Module):
    def __init__(self, tc: Dict[str, Any]):
        super().__init__()
        h = int(tc["hidden_size"])
        self.codec_embedding = nn.Embedding(int(tc["vocab_size"]), h)
        self.text_embedding = nn.Embedding(int(tc["text_vocab_size"]), int(tc.get("text_hidden_size", h)))
        self.layers = nn.ModuleList([TalkerDecoderLayer(tc) for _ in range(int(tc["num_hidden_layers"]))])
        self.norm = RMSNorm(h, eps=float(tc.get("rms_norm_eps", 1e-6)))

    def forward(
        self,
        inputs_embeds: Tensor,
        positions: Tensor,
        past_key_values: Optional[List[Tuple[Tensor, Tensor]]] = None,
    ) -> Tuple[Tensor, List[Tuple[Tensor, Tensor]]]:
        hidden = inputs_embeds
        presents: List[Tuple[Tensor, Tensor]] = []
        for idx, layer in enumerate(self.layers):
            past = past_key_values[idx] if past_key_values is not None else None
            hidden, present = layer(hidden, positions, past)
            presents.append(present)
        return self.norm(hidden), presents


class TalkerBackbone(nn.Module):
    def __init__(self, tc: Dict[str, Any]):
        super().__init__()
        h = int(tc["hidden_size"])
        th = int(tc.get("text_hidden_size", h))
        self.model = TalkerInnerModel(tc)
        self.text_projection = TalkerResizeMLP(th, th, h, str(tc.get("hidden_act", "silu")), bias=True)
        self.codec_head = nn.Linear(h, int(tc["vocab_size"]), bias=False)

    def embed_text(self, text_ids: Tensor) -> Tensor:
        return self.text_projection(self.model.text_embedding(text_ids))

    def embed_codec(self, codec_ids: Tensor) -> Tensor:
        return self.model.codec_embedding(codec_ids)

    def forward(
        self,
        inputs_embeds: Tensor,
        positions: Tensor,
        past_key_values: Optional[List[Tuple[Tensor, Tensor]]] = None,
    ) -> Tuple[Tensor, Tensor, List[Tuple[Tensor, Tensor]]]:
        hidden, presents = self.model(inputs_embeds, positions, past_key_values)
        logits = self.codec_head(hidden)
        return hidden, logits, presents


# =============================================================================
# 3. 19-Layer Temporal MTP & Feedback Router (Exact weight layout: mtp.*, feedback.*)
# =============================================================================

class MTPTimeAttention(nn.Module):
    def __init__(self, mc: Dict[str, Any]):
        super().__init__()
        self.dim = int(mc["dim"])
        self.num_heads = int(mc["num_heads"])
        self.num_kv_heads = int(mc["num_kv_heads"])
        self.head_dim = int(mc["head_dim"])
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rope_theta = float(mc.get("rope_theta", 1000000.0))
        self.attention_gate = bool(mc.get("attention_gate", True))
        eps = float(mc.get("norm_eps", 1e-6))

        q_w = self.num_heads * self.head_dim
        kv_w = self.num_kv_heads * self.head_dim
        self.q_width, self.kv_width = q_w, kv_w
        self.qkvg = nn.Linear(self.dim, q_w + 2 * kv_w + (q_w if self.attention_gate else 0), bias=False)
        self.out = nn.Linear(q_w, self.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        past_kv: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        B, T, _ = x.shape
        widths = [self.q_width, self.kv_width, self.kv_width]
        if self.attention_gate:
            widths.append(self.q_width)
        parts = self.qkvg(x).split(widths, dim=-1)
        q, k, v = parts[:3]
        q = self.q_norm(q.view(B, T, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope_interleaved_fp32(q, positions, self.head_dim, self.rope_theta)
        k = _apply_rope_interleaved_fp32(k, positions, self.head_dim, self.rope_theta)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present = (k, v)

        if self.num_kv_groups > 1:
            k_eff = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_eff = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_eff, v_eff = k, v

        res = F.scaled_dot_product_attention(q, k_eff, v_eff, is_causal=(T > 1 and past_kv is None))
        res = res.transpose(1, 2).contiguous().view(B, T, self.q_width)
        if self.attention_gate:
            res = res * parts[3].sigmoid()
        return self.out(res), present


class MTPCodebookLayer(nn.Module):
    def __init__(self, mc: Dict[str, Any], has_final_norm: bool = True):
        super().__init__()
        dim = int(mc["dim"])
        inter = int(mc["intermediate_size"])
        eps = float(mc.get("norm_eps", 1e-6))
        self.residual_stream = bool(mc.get("residual_stream", True))

        self.embedding = nn.Embedding(int(mc["vocab_size"]), dim)
        self.e_norm = RMSNorm(dim, eps=eps)
        self.h_norm = RMSNorm(dim, eps=eps)
        self.merge = nn.Linear(2 * dim, dim, bias=False)
        self.attn_norm = RMSNorm(dim, eps=eps)
        self.attn = MTPTimeAttention(mc)
        self.ffn_norm = RMSNorm(dim, eps=eps)
        self.gate = nn.Linear(dim, inter, bias=False)
        self.up = nn.Linear(dim, inter, bias=False)
        self.down = nn.Linear(inter, dim, bias=False)
        self.final_norm = RMSNorm(dim, eps=eps) if has_final_norm else None

    def forward(
        self,
        hidden: Tensor,
        codes: Tensor,
        has_audio: bool,
        positions: Tensor,
        extra: Optional[Tensor] = None,
        past_kv: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        if has_audio:
            e = self.embedding(codes)
        else:
            e = hidden.new_zeros(hidden.shape)
        if extra is not None:
            e = e + extra
        merged = self.merge(torch.cat((self.e_norm(e), self.h_norm(hidden)), dim=-1))
        h = (hidden + merged) if self.residual_stream else merged
        attn_out, present = self.attn(self.attn_norm(h), positions, past_kv)
        h = h + attn_out
        ffn_in = self.ffn_norm(h)
        h = h + self.down(F.silu(self.gate(ffn_in)) * self.up(ffn_in))
        if (not self.residual_stream) and self.final_norm is not None:
            h = self.final_norm(h)
        return h, present


class TemporalCodebookMTP(nn.Module):
    def __init__(self, mc: Dict[str, Any]):
        super().__init__()
        self.cfg = mc
        backbone_dim = int(mc["backbone_dim"])
        dim = int(mc["dim"])
        vocab = int(mc["vocab_size"])
        shared_n = int(mc["shared_layers"])
        res_n = int(mc["num_codebooks"]) - 1
        self.residual_stream = bool(mc.get("residual_stream", True))

        self.hidden_projection = nn.Linear(backbone_dim, dim, bias=False)
        self.detail_projection = nn.Linear(backbone_dim, dim, bias=False)
        self.shared = nn.ModuleList([MTPCodebookLayer(mc, has_final_norm=False) for _ in range(shared_n)])
        self.residual = nn.ModuleList([MTPCodebookLayer(mc, has_final_norm=True) for _ in range(res_n)])
        self.heads = nn.ModuleList([nn.Linear(dim, vocab, bias=False) for _ in range(res_n)])

    def prefill_prefix(self, hidden: Tensor, positions: Tensor) -> List[Tuple[Tensor, Tensor]]:
        zeros = torch.zeros(hidden.shape[:2], device=hidden.device, dtype=torch.long)
        h = self.hidden_projection(hidden)
        extra = self.detail_projection(torch.zeros_like(hidden))
        caches: List[Tuple[Tensor, Tensor]] = []
        for i, layer in enumerate(self.shared):
            h, kv = layer(h, zeros, False, positions, extra if i == 0 else None, None)
            caches.append(kv)
        for layer in self.residual:
            h, kv = layer(h, zeros, False, positions, None, None)
            caches.append(kv)
        return caches

    def decode_frame(
        self,
        hidden: Tensor,
        codec0: Tensor,
        detail: Tensor,
        positions: Tensor,
        past_kvs: List[Tuple[Tensor, Tensor]],
        *,
        temperature: float = 0.70,
        top_k: int = 50,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, List[Tuple[Tensor, Tensor]]]:
        h = self.hidden_projection(hidden)
        extra = self.detail_projection(detail)
        caches: List[Tuple[Tensor, Tensor]] = []
        codes = [codec0]
        idx = 0
        for j, layer in enumerate(self.shared):
            h, kv = layer(h, codec0, True, positions, extra if j == 0 else None, past_kvs[idx])
            caches.append(kv)
            idx += 1
        for layer, head in zip(self.residual, self.heads):
            h, kv = layer(h, codes[-1], True, positions, None, past_kvs[idx])
            caches.append(kv)
            idx += 1
            head_in = layer.final_norm(h) if self.residual_stream else h
            logits = head(head_in).float()  # [B, 1, 2048]
            if temperature <= 0.0:
                chosen = logits.argmax(dim=-1)
            else:
                vals, top_idx = torch.topk(logits, min(int(top_k), logits.shape[-1]), dim=-1)
                probs = F.softmax(vals / float(temperature), dim=-1)
                pick = torch.multinomial(probs.squeeze(1), 1, generator=generator)  # [B, 1]
                chosen = top_idx.squeeze(1).gather(-1, pick)  # [B, 1]
            codes.append(chosen)
        return torch.stack(codes, dim=-1), caches  # [B, 1, 16]


class FeedbackRouter(nn.Module):
    def __init__(self, vocab_size: int = 2048, hidden_size: int = 2048, num_residual: int = 15, feedback_codebooks: int = 16):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(vocab_size, hidden_size) for _ in range(num_residual)])
        self.feedback_codebooks = int(feedback_codebooks)

    def forward(self, codes: Tensor) -> Tuple[Tensor, Tensor]:
        main = self.embeddings[0].weight.new_zeros((*codes.shape[:2], self.embeddings[0].embedding_dim))
        detail = torch.zeros_like(main)
        for k, emb in enumerate(self.embeddings, 1):
            e = emb(codes[..., k])
            if k < self.feedback_codebooks:
                main = main + e
            else:
                detail = detail + e
        return main, detail


# =============================================================================
# 4. Sampling Helper & Output Container
# =============================================================================

def _sample_codec0_with_seg(
    logits: Tensor,
    seen_mask: Optional[Tensor],
    *,
    allow_eos: bool,
    allow_seg_eos: bool,
    vocab_size: int,
    eos_id: int,
    seg_eos_id: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generator: Optional[torch.Generator],
) -> Tensor:
    x = logits[:, -1, :].float().clone()
    if seen_mask is not None and repetition_penalty != 1.0:
        penalized = torch.where(x < 0, x * repetition_penalty, x / repetition_penalty)
        x = torch.where(seen_mask.unsqueeze(0), penalized, x)

    allowed = torch.zeros(x.shape[-1], device=x.device, dtype=torch.bool)
    allowed[:vocab_size] = True
    if allow_eos:
        allowed[eos_id] = True
    if allow_seg_eos:
        allowed[seg_eos_id] = True
    x = x.masked_fill(~allowed.unsqueeze(0), float("-inf"))

    if temperature <= 0.0:
        return x.argmax(dim=-1, keepdim=True)
    x = x / float(temperature)
    if 0 < top_k < x.shape[-1]:
        vals, idx = torch.topk(x, top_k, dim=-1)
        probs = F.softmax(vals, dim=-1)
        if top_p < 1.0:
            cum = probs.cumsum(-1) - probs
            probs = probs.masked_fill(cum > top_p, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.multinomial(probs, 1, generator=generator)
        return idx.gather(-1, pick)
    probs = F.softmax(x, dim=-1)
    return torch.multinomial(probs, 1, generator=generator)


@dataclass
class TalkerOutput:
    """Return value of LLaDA3LiveTalkerForConditionalGeneration.generate_audio().

    Supports both attribute access (`out.audio`, `out.sample_rate`, `out.stats`, `out.save(...)`)
    and tuple unpacking (`audio, sr, stats = model.generate_audio(...)`).
    """

    audio: np.ndarray
    sample_rate: int
    stats: Dict[str, Any]

    def __iter__(self):
        yield self.audio
        yield self.sample_rate
        yield self.stats

    def save(self, path: Union[str, Path], subtype: str = "PCM_16") -> Path:
        import soundfile as sf
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), self.audio, self.sample_rate, subtype=subtype)
        return p


# =============================================================================
# 5. Main Standalone HuggingFace Model: LLaDA3LiveTalkerForConditionalGeneration
# =============================================================================

class LLaDA3LiveTalkerForConditionalGeneration(PreTrainedModel):
    """Standalone HuggingFace model for Live Talker (Temporal MTP + Scheme-2 KV Reindex + Code2Wav).

    Supports:
    - Standard `AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype="bfloat16", device_map="cuda")`
    - Chinese, English, and auto language detection
    - Style / prosody `instruct` control (Pitch / Speed / Volume / Emotion / natural language)
    - Inline paralinguistic tags (`[laugh]`, `[cry]`, `[sigh]`, `[cough]`, etc.)
    - Long-form multi-chunk synthesis with Scheme-2 dual EOS (`151690` / `2158`) + FP32 KV Reindex
    - True 80ms frame-by-frame streaming (`stream_audio`) and single-call synthesis (`generate_audio`)
    """

    config_class = LLaDA3LiveTalkerConfig
    base_model_prefix = "talker"
    _keep_in_fp32_modules = ["speech_decoder"]
    _keep_in_fp32_modules_strict = ["speech_decoder"]
    supports_gradient_checkpointing = False

    def __init__(self, config: LLaDA3LiveTalkerConfig):
        super().__init__(config)
        tc = config.talker_config
        mc = config.mtp_config
        dc = config.decoder_config

        self.talker = TalkerBackbone(tc)
        self.mtp = TemporalCodebookMTP(mc)
        self.feedback = FeedbackRouter(
            vocab_size=int(mc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_residual=int(mc["num_codebooks"]) - 1,
            feedback_codebooks=int(config.feedback_codebooks),
        )
        self.speech_decoder = LLaDA3LiveCode2WavDecoder(LLaDA3LiveCode2WavDecoderConfig(**dc))

        self._tokenizer = None
        self._prefix_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self.post_init()

    @property
    def talker_device(self) -> torch.device:
        return self.talker.model.codec_embedding.weight.device

    @property
    def talker_dtype(self) -> torch.dtype:
        return self.talker.model.codec_embedding.weight.dtype

    def get_tokenizer(self, tokenizer=None):
        if tokenizer is not None:
            return tokenizer
        if self._tokenizer is None:
            src = getattr(self, "name_or_path", "") or getattr(self.config, "_name_or_path", "")
            if not src:
                raise RuntimeError("Tokenizer not initialized. Pass `tokenizer=...` or load via `from_pretrained()`.")
            self._tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(Path(src) / "tokenizer.json"))
        return self._tokenizer

    def clear_prefix_cache(self) -> None:
        self._prefix_cache.clear()

    def list_speakers(self) -> List[str]:
        return sorted(self.config.speakers.keys())

    @staticmethod
    def list_instruct_presets() -> Dict[str, List[str]]:
        """Built-in style and prosody control instructions supported via `instruct=...`."""
        return {
            "pitch": ["语调高", "语调低", "语调正常"],
            "speed": ["语速非常快", "语速非常慢", "语速正常"],
            "volume": ["音量大", "音量小", "音量正常"],
            "emotion": ["喜悦", "悲伤", "愤怒", "恐惧", "安慰", "委屈", "撒娇"],
        }

    @staticmethod
    def list_paralinguistic_tags() -> List[str]:
        """Inline paralinguistic event tags supported directly inside input `text`."""
        return [
            "[laugh]",
            "[cry]",
            "[sigh]",
            "[cough]",
            "[throat_clean]",
            "[exhale]",
            "[awkward_smile]",
            "[sneeze]",
            "[burp]",
            "[break]",
            "[prolong]",
        ]

    def _resolve_speaker_id(self, speaker: str) -> int:
        spks = self.config.speakers
        if speaker in spks:
            spec = spks[speaker]
            return int(spec["id"]) if isinstance(spec, dict) else int(spec)
        if speaker.isdigit():
            return int(speaker)
        raise ValueError(f"Unknown speaker={speaker!r}. Available: {list(spks.keys())}")

    def _build_prefix(
        self,
        speaker: str,
        canonical_lang: str,
        instruct: str,
        tokenizer,
        use_cache: bool = True,
    ) -> Tuple[Dict[str, Any], bool]:
        ins = (instruct or "").strip()
        key = (speaker, canonical_lang, ins)
        if use_cache and key in self._prefix_cache:
            return self._prefix_cache[key], True

        dev = self.talker_device
        tc = self.config.talker_config

        bos, eos, pad = self.talker.embed_text(
            torch.tensor(
                [[self.config.tts_bos_token_id, self.config.tts_eos_token_id, self.config.tts_pad_token_id]],
                device=dev,
                dtype=torch.long,
            )
        ).split(1, dim=1)
        role_ids = tokenizer("<|im_start|>assistant\n", return_tensors="pt")["input_ids"].to(device=dev, dtype=torch.long)
        role = self.talker.embed_text(role_ids)

        spk_id = self._resolve_speaker_id(speaker)
        spk_emb = self.talker.embed_codec(torch.tensor([[spk_id]], device=dev, dtype=torch.long))
        cp = self.talker.embed_codec(torch.tensor([[int(tc["codec_pad_id"])]], device=dev, dtype=torch.long))

        lang_map = tc.get("codec_language_id", {})
        if canonical_lang in lang_map:
            ctrls = [int(tc["codec_think_id"]), int(tc["codec_think_bos_id"]), int(lang_map[canonical_lang]), int(tc["codec_think_eos_id"])]
        else:
            ctrls = [int(tc["codec_nothink_id"]), int(tc["codec_think_bos_id"]), int(tc["codec_think_eos_id"])]
        ctrl_emb = self.talker.embed_codec(torch.tensor([ctrls], device=dev, dtype=torch.long))

        header = torch.cat((role, ctrl_emb + pad, spk_emb + pad, cp + bos), dim=1)
        if ins:
            ins_ids = tokenizer(f"<|im_start|>user\n{ins}<|im_end|>\n", return_tensors="pt")["input_ids"].to(device=dev, dtype=torch.long)
            ins_emb = self.talker.embed_text(ins_ids)
            header = torch.cat((ins_emb, header), dim=1)

        plen = header.shape[1]
        pos = torch.arange(plen, device=dev, dtype=torch.long).unsqueeze(0)
        hidden, _, t_kvs = self.talker(header, pos, None)
        m_kvs = self.mtp.prefill_prefix(hidden, pos)

        state = {
            "talker": [(k.clone(), v.clone()) for k, v in t_kvs],
            "mtp": [(k.clone(), v.clone()) for k, v in m_kvs],
            "prefix_len": plen,
        }
        if use_cache:
            self._prefix_cache[key] = state
        return state, False

    def _tokenize_chunk_embeds(
        self,
        text: str,
        tokenizer,
        *,
        pad_after: int = 4,
        carry_trailing_space: bool = True,
    ) -> Tensor:
        dev = self.talker_device
        unit = text.replace("#3", "，").replace("#4", "。")
        if carry_trailing_space:
            unit = unit.rstrip(" ")
        raw = f"<|im_start|>assistant\n{unit}<|im_end|>\n<|im_start|>assistant\n"
        ids = tokenizer(raw, return_tensors="pt")["input_ids"][:, 3:-5].to(device=dev, dtype=torch.long)
        if pad_after > 0 and 0 < pad_after <= ids.shape[1]:
            pad_tok = ids.new_full((ids.shape[0], 1), int(self.config.tts_pad_token_id))
            ids = torch.cat((ids[:, :pad_after], pad_tok, ids[:, pad_after:]), dim=1)
        return self.talker.embed_text(ids)

    def _apply_kv_reindex(
        self,
        t_kvs: List[Tuple[Tensor, Tensor]],
        m_kvs: List[Tuple[Tensor, Tensor]],
        plen: int,
        anchor_end: int,
        chunk_start_kv: int,
        kv_len: int,
        *,
        keep_recent_frames: int,
        mtp_keep_recent_frames: int,
    ) -> Tuple[List[Tuple[Tensor, Tensor]], List[Tuple[Tensor, Tensor]], int, bool]:
        recent_start = max(anchor_end, max(chunk_start_kv, kv_len - keep_recent_frames))
        if recent_start <= anchor_end:
            return t_kvs, m_kvs, kv_len, False

        dev = self.talker_device
        tc = self.config.talker_config
        mc = self.config.mtp_config

        sel = torch.cat((
            torch.arange(anchor_end, device=dev, dtype=torch.long),
            torch.arange(recent_start, kv_len, device=dev, dtype=torch.long),
        ))
        delta = torch.arange(sel.shape[0], device=dev, dtype=torch.long) - sel
        t_head_dim = int(tc.get("head_dim", 128))
        t_theta = float(tc.get("rope_theta", 1000000.0))

        new_t: List[Tuple[Tensor, Tensor]] = []
        for k, v in t_kvs:
            ks = k.index_select(2, sel).contiguous()
            vs = v.index_select(2, sel).contiguous()
            ks = _rotate_keys_half_delta_fp32(ks, delta, t_head_dim, t_theta)
            new_t.append((ks, vs))

        m_len = m_kvs[0][0].shape[2]
        m_head_dim = int(mc.get("head_dim", 128))
        m_theta = float(mc.get("rope_theta", 1000000.0))
        if m_len > plen + mtp_keep_recent_frames:
            m_sel = torch.cat((
                torch.arange(plen, device=dev, dtype=torch.long),
                torch.arange(m_len - mtp_keep_recent_frames, m_len, device=dev, dtype=torch.long),
            ))
            m_delta = torch.arange(m_sel.shape[0], device=dev, dtype=torch.long) - m_sel
            new_m: List[Tuple[Tensor, Tensor]] = []
            for k, v in m_kvs:
                ks = k.index_select(2, m_sel).contiguous()
                vs = v.index_select(2, m_sel).contiguous()
                ks = _rotate_keys_interleaved_delta_fp32(ks, m_delta, m_head_dim, m_theta)
                new_m.append((ks, vs))
        else:
            new_m = m_kvs

        return new_t, new_m, int(sel.shape[0]), True

    @torch.inference_mode()
    def decode_codes(self, codes: Tensor) -> np.ndarray:
        """Decode acoustic codec tokens `[16, T]` or `[B, 16, T]` into 24kHz float32 waveform."""
        if codes.ndim == 2:
            codes = codes.unsqueeze(0)
        dec_dev = next(self.speech_decoder.parameters()).device
        wav = self.speech_decoder(codes.to(device=dec_dev, dtype=torch.long))
        wav = wav.squeeze(0).squeeze(0).clamp(-1.0, 1.0).float().cpu().numpy()
        return wav

    @torch.inference_mode()
    def stream_audio(
        self,
        text: str,
        *,
        language: Optional[Union[str, int]] = "auto",
        speaker: Optional[str] = None,
        instruct: str = "",
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        mtp_top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        sliding_seen: Optional[int] = None,
        pad_after: Optional[int] = None,
        carry_trailing_space: Optional[bool] = None,
        do_reindex: Optional[bool] = None,
        silence_early_stop_frames: Optional[int] = None,
        silence_rms_threshold: Optional[float] = None,
        advance_on_chunk_limit: Optional[bool] = None,
        target_chars: Optional[int] = None,
        max_frames: Optional[int] = None,
        enable_tn: bool = False,
        use_prefix_cache: bool = True,
        tokenizer=None,
        stats_out: Optional[Dict[str, Any]] = None,
    ) -> Iterator[np.ndarray]:
        """True 80ms frame-by-frame streaming TTS generator.

        Yields:
            `np.ndarray` of shape `(1920,)`, dtype `float32`, sample rate `24000 Hz` (80ms per frame).
        """
        t0 = time.perf_counter()
        tok = self.get_tokenizer(tokenizer)
        cfg = self.config
        tc = cfg.talker_config
        dev = self.talker_device

        speaker = speaker or cfg.default_speaker
        seed = cfg.default_seed if seed is None else int(seed)
        temperature = cfg.default_temperature if temperature is None else float(temperature)
        top_k = cfg.default_top_k if top_k is None else int(top_k)
        top_p = cfg.default_top_p if top_p is None else float(top_p)
        mtp_top_k = cfg.default_mtp_top_k if mtp_top_k is None else int(mtp_top_k)
        repetition_penalty = cfg.default_repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        sliding_seen = cfg.default_sliding_seen if sliding_seen is None else int(sliding_seen)
        pad_after = cfg.default_pad_after if pad_after is None else int(pad_after)
        carry_trailing_space = cfg.default_carry_trailing_space if carry_trailing_space is None else bool(carry_trailing_space)
        do_reindex = cfg.default_do_reindex if do_reindex is None else bool(do_reindex)
        silence_early_stop_frames = cfg.default_silence_early_stop_frames if silence_early_stop_frames is None else int(silence_early_stop_frames)
        silence_rms_threshold = cfg.default_silence_rms_threshold if silence_rms_threshold is None else float(silence_rms_threshold)
        advance_on_chunk_limit = cfg.default_advance_on_chunk_limit if advance_on_chunk_limit is None else bool(advance_on_chunk_limit)

        lang = resolve_language(language, text)
        tn_applied = False
        if enable_tn and lang.canonical_lang == "chinese":
            text, tn_applied = normalize_text_optional_zh(text, enabled=True)

        t_chars = target_chars or lang.target_chars
        total_max_frames = max_frames or lang.max_frames
        if lang.canonical_lang == "english":
            seg_texts = split_en_chunks(text, target_chars=t_chars, max_chars=lang.max_chars, max_weighted_words=lang.max_weighted_units)
        else:
            seg_texts = split_zh_chunks(text, target_chars=t_chars)
        if not seg_texts:
            raise ValueError("Input text is empty.")

        prefix, prefix_hit = self._build_prefix(speaker, lang.canonical_lang, instruct, tok, use_cache=use_prefix_cache)
        plen = int(prefix["prefix_len"])
        t_kvs = [(k.clone(), v.clone()) for k, v in prefix["talker"]]
        m_kvs = [(k.clone(), v.clone()) for k, v in prefix["mtp"]]

        dec_param = next(self.speech_decoder.parameters())
        c2w_state = init_code2wav_stream_state(self.speech_decoder, dec_param.device, dec_param.dtype, batch_size=1)

        pad_emb = self.talker.embed_text(torch.tensor([[cfg.tts_pad_token_id]], device=dev, dtype=torch.long))
        eos_emb = self.talker.embed_text(torch.tensor([[cfg.tts_eos_token_id]], device=dev, dtype=torch.long))
        seg_text_eos_emb = self.talker.embed_text(torch.tensor([[cfg.seg_text_eos_token_id]], device=dev, dtype=torch.long))
        codec_bos_emb = self.talker.embed_codec(torch.tensor([[int(tc["codec_bos_id"])]], device=dev, dtype=torch.long))
        codec_seg_eos_emb = self.talker.embed_codec(torch.tensor([[int(tc["codec_seg_eos_id"])]], device=dev, dtype=torch.long))

        feedback = codec_bos_emb
        detail = torch.zeros(1, 1, int(tc["hidden_size"]), device=dev, dtype=self.talker_dtype)

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

        eos_id = int(tc["codec_eos_token_id"])
        seg_eos_id = int(tc["codec_seg_eos_id"])
        acoustic_vocab = int(cfg.mtp_config["vocab_size"])
        codec_vocab = int(tc["vocab_size"])

        kv_len = plen
        anchor_end = plen
        global_frame = 0
        max_pos = plen
        evictions = 0
        seg_eos_hits = 0
        silence_early_stops = 0
        forced_chunk_advances = 0
        ttfa_ms: Optional[float] = None
        status = "frame_limit"

        total_chunks = len(seg_texts)
        for k, stext in enumerate(seg_texts):
            is_last = (k == total_chunks - 1)
            tok_embeds = self._tokenize_chunk_embeds(
                stext, tok, pad_after=pad_after, carry_trailing_space=carry_trailing_space
            )
            n_tok = tok_embeds.shape[1]
            n_units = count_spoken_units(stext, lang.canonical_lang)

            seen_mask = torch.zeros(codec_vocab, device=dev, dtype=torch.bool)
            seen_win = deque(maxlen=sliding_seen) if sliding_seen > 0 else None
            chunk_start_kv = kv_len
            budget_basis = n_units if lang.canonical_lang == "english" else len(stext)
            chunk_max_frames = min(
                total_max_frames - global_frame,
                max(lang.chunk_max_frames_min, int(budget_basis * lang.chunk_max_frames_mult)),
            )
            consec_silence = 0
            chunk_done = False

            for cf in range(chunk_max_frames):
                if kv_len >= cfg.max_past - 2:
                    status = "kv_limit"
                    break

                if cf < n_tok:
                    text_add = tok_embeds[:, cf : cf + 1, :]
                    text_done = False
                elif cf == n_tok:
                    text_add = eos_emb if is_last else seg_text_eos_emb
                    text_done = True
                else:
                    text_add = pad_emb
                    text_done = True

                max_pos = max(max_pos, kv_len)
                pos_t = torch.tensor([[kv_len]], device=dev, dtype=torch.long)
                hidden, logits, t_new = self.talker(feedback + text_add, pos_t, t_kvs)

                allow_e = (cf >= 2) and text_done and is_last
                allow_se = (cf >= 2) and text_done and (not is_last)
                if sliding_seen > 0:
                    seen_mask.zero_()
                    if seen_win:
                        seen_mask[list(seen_win)] = True

                codec0 = _sample_codec0_with_seg(
                    logits,
                    seen_mask if cf > 0 else None,
                    allow_eos=allow_e,
                    allow_seg_eos=allow_se,
                    vocab_size=acoustic_vocab,
                    eos_id=eos_id,
                    seg_eos_id=seg_eos_id,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    generator=gen,
                )
                selected = int(codec0.item())

                if selected == eos_id:
                    status = "eos"
                    chunk_done = True
                    break

                if selected == seg_eos_id:
                    seg_eos_hits += 1
                    chunk_done = True
                    t_kvs = t_new
                    kv_len += 1
                    if k == 0:
                        anchor_end = min(kv_len, plen + cfg.default_anchor_frames)
                    if do_reindex and k >= 1:
                        t_kvs, m_kvs, kv_len, evicted = self._apply_kv_reindex(
                            t_kvs,
                            m_kvs,
                            plen,
                            anchor_end,
                            chunk_start_kv,
                            kv_len,
                            keep_recent_frames=cfg.default_keep_recent_frames,
                            mtp_keep_recent_frames=cfg.default_mtp_keep_recent_frames,
                        )
                        if evicted:
                            evictions += 1
                    feedback = codec_seg_eos_emb
                    break

                if sliding_seen > 0:
                    seen_win.append(selected)
                else:
                    seen_mask[selected] = True

                m_len = m_kvs[0][0].shape[2]
                m_pos = torch.tensor([[m_len]], device=dev, dtype=torch.long)
                full_codes, m_new = self.mtp.decode_frame(
                    hidden,
                    codec0,
                    detail,
                    m_pos,
                    m_kvs,
                    temperature=temperature,
                    top_k=mtp_top_k,
                    generator=gen,
                )
                main_fb, next_detail = self.feedback(full_codes)
                next_feedback = self.talker.embed_codec(codec0) + main_fb

                wav_step, c2w_state = decode_code2wav_step(
                    self.speech_decoder, full_codes.transpose(1, 2), c2w_state
                )
                frame_pcm = wav_step[0].detach().cpu().numpy().copy()
                if ttfa_ms is None:
                    ttfa_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                yield frame_pcm

                t_kvs = t_new
                m_kvs = m_new
                feedback = next_feedback
                detail = next_detail
                kv_len += 1
                global_frame += 1

                if silence_early_stop_frames > 0 and text_done:
                    rms = float(np.sqrt(np.mean(frame_pcm * frame_pcm)))
                    if rms < silence_rms_threshold:
                        consec_silence += 1
                        if consec_silence >= silence_early_stop_frames:
                            silence_early_stops += 1
                            chunk_done = True
                            if is_last:
                                status = "eos"
                            else:
                                seg_eos_hits += 1
                                if k == 0:
                                    anchor_end = min(kv_len, plen + cfg.default_anchor_frames)
                                if do_reindex and k >= 1:
                                    t_kvs, m_kvs, kv_len, evicted = self._apply_kv_reindex(
                                        t_kvs,
                                        m_kvs,
                                        plen,
                                        anchor_end,
                                        chunk_start_kv,
                                        kv_len,
                                        keep_recent_frames=cfg.default_keep_recent_frames,
                                        mtp_keep_recent_frames=cfg.default_mtp_keep_recent_frames,
                                    )
                                    if evicted:
                                        evictions += 1
                                feedback = codec_seg_eos_emb
                            break
                    else:
                        consec_silence = 0

            if (not chunk_done) and status not in ("eos", "kv_limit"):
                if (not is_last) and advance_on_chunk_limit and global_frame < total_max_frames:
                    forced_chunk_advances += 1
                    if k == 0:
                        anchor_end = min(kv_len, plen + cfg.default_anchor_frames)
                    if do_reindex and k >= 1:
                        t_kvs, m_kvs, kv_len, evicted = self._apply_kv_reindex(
                            t_kvs,
                            m_kvs,
                            plen,
                            anchor_end,
                            chunk_start_kv,
                            kv_len,
                            keep_recent_frames=cfg.default_keep_recent_frames,
                            mtp_keep_recent_frames=cfg.default_mtp_keep_recent_frames,
                        )
                        if evicted:
                            evictions += 1
                    feedback = codec_seg_eos_emb
                else:
                    status = "chunk_frame_limit"
                    break

            if status in ("eos", "kv_limit") or global_frame >= total_max_frames:
                break

        if stats_out is not None:
            stats_out.update(
                language=lang.canonical_lang,
                codec_language_id=lang.codec_language_id,
                speaker=speaker,
                instruct=instruct,
                prefix_cache_hit=prefix_hit,
                status=status,
                eos=(status == "eos"),
                frames=global_frame,
                duration_seconds=round(global_frame * (cfg.samples_per_frame / cfg.sample_rate), 2),
                sample_rate=cfg.sample_rate,
                ttfa_ms=ttfa_ms,
                max_pos=max_pos,
                evictions=evictions,
                seg_eos_hits=seg_eos_hits,
                total_chunks=total_chunks,
                silence_early_stops=silence_early_stops,
                forced_chunk_advances=forced_chunk_advances,
                tn_enabled=bool(enable_tn),
                tn_applied=bool(tn_applied),
                wall_s=round(time.perf_counter() - t0, 2),
            )

    @torch.inference_mode()
    def generate_audio(self, text: str, **kwargs) -> TalkerOutput:
        """Synthesize full utterance and return `TalkerOutput(audio, sample_rate, stats)`."""
        stats: Dict[str, Any] = {}
        frames = list(self.stream_audio(text, stats_out=stats, **kwargs))
        audio = np.concatenate(frames) if frames else np.zeros(self.config.samples_per_frame, dtype=np.float32)
        return TalkerOutput(audio=audio, sample_rate=int(self.config.sample_rate), stats=stats)

    @torch.inference_mode()
    def synthesize_to_file(self, text: str, out_path: Union[str, Path], **kwargs) -> TalkerOutput:
        """Convenience wrapper: synthesize and save 24kHz WAV directly to disk."""
        out = self.generate_audio(text, **kwargs)
        out.save(out_path)
        return out


__all__ = ["LLaDA3LiveTalkerForConditionalGeneration", "TalkerOutput"]
