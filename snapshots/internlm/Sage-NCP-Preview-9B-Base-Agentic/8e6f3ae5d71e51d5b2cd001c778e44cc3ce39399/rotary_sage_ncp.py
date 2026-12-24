"""Rotary position embeddings for Sage-NCP multi-head latent attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .configuration_sage_ncp import SageNCPConfig, validate_yarn


def _apply_partial_rope(
    x: Tensor, positions: Tensor, config: SageNCPConfig
) -> Tensor:
    width = int(config.qk_pos_emb_head_dim * config.mla_rotary_percent)
    if width <= 0 or width % 2:
        raise ValueError("MLA rotary width must be positive and even")
    inv_freq = 1.0 / (
        config.rotary_base
        ** (torch.arange(0, width, 2, device=x.device).float() / width)
    )
    phase = positions.float().unsqueeze(-1) * inv_freq
    phase = torch.cat((phase, phase), dim=-1).unsqueeze(-2)
    part = x[..., :width]
    part = torch.cat((part[..., 0::2], part[..., 1::2]), dim=-1)
    first, second = part.chunk(2, dim=-1)
    rotated = part * phase.cos().to(x.dtype) + torch.cat(
        (-second, first), dim=-1
    ) * phase.sin().to(x.dtype)
    return torch.cat((rotated, x[..., width:]), dim=-1)


def yarn_frequencies(config, device):
    s = validate_yarn(config.rope_scaling)
    width = int(config.qk_pos_emb_head_dim * config.mla_rotary_percent)
    base = float(config.rotary_base)
    if width <= 0 or width % 2 or not math.isfinite(base) or base <= 1:
        raise ValueError('invalid YaRN rotary dimension/base')
    power = base ** (torch.arange(0, width, 2, dtype=torch.float32, device=device) / width)
    extra, inter = 1.0 / power, 1.0 / (s['factor'] * power)
    correction = lambda rotations: width * math.log(s['original_max_position_embeddings'] / (rotations * 2 * math.pi)) / (2 * math.log(base))
    low, high = correction(s['beta_fast']), correction(s['beta_slow'])
    if s.get('truncate', True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, width - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(width // 2, dtype=torch.float32, device=device) - low) / (high - low)).clamp(0, 1)
    # Preserve the operation order, including the double
    # subtraction in FP32. Algebraic simplification can alter a rounding edge.
    extrapolation_weight = 1 - ramp
    inv_freq = extra if s['factor'] == 1.0 else inter * (1 - extrapolation_weight) + extra * extrapolation_weight
    return inv_freq, float(s['attention_factor'])


class YaRNRotary(nn.Module):
    """Apply YaRN directly or use cached trigonometric tables."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        scaling = validate_yarn(config.rope_scaling)
        self.attention_scale_multiplier = 1.0
        self.amplitude = scaling['attention_factor']
        self.register_buffer('_inv_freq', None, persistent=False)
        self.register_buffer('_cos', None, persistent=False)
        self.register_buffer('_sin', None, persistent=False)

    def _apply(self, fn, recurse=True):
        # nn.Module.to(bfloat16) must not silently quantize the FP32 frequency
        # grid. Invalidate derived tables; prepare them again on the final
        # device/dtype (the serving loader does so after loading the weights).
        self._inv_freq = self._cos = self._sin = None
        return super()._apply(fn, recurse=recurse)

    def _angles(self, positions, dtype):
        if self._inv_freq is None or self._inv_freq.device != positions.device:
            self._inv_freq, _ = yarn_frequencies(self.config, positions.device)
        phase = positions.float().unsqueeze(-1) * self._inv_freq
        phase = torch.cat((phase, phase), dim=-1)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    def prepare_cache(self, max_tokens, *, device, dtype):
        if max_tokens <= 0 or max_tokens > self.config.max_position_embeddings:
            raise ValueError('YaRN cache exceeds configured context')
        self._cos, self._sin = self._angles(torch.arange(max_tokens, device=device), dtype)

    def forward(self, x, positions):
        width = int(self.config.qk_pos_emb_head_dim * self.config.mla_rotary_percent)
        if self._cos is not None:
            if self._cos.device != x.device or self._cos.dtype != x.dtype:
                raise ValueError('prepare the YaRN cache after moving/casting the model')
            cos, sin = self._cos[positions], self._sin[positions]
        else:
            cos, sin = self._angles(positions, x.dtype)
        part = x[..., :width]
        part = torch.cat((part[..., 0::2], part[..., 1::2]), dim=-1)
        first, second = part.chunk(2, dim=-1)
        rotated = (part * cos.unsqueeze(-2) + torch.cat((-second, first), dim=-1) * sin.unsqueeze(-2)) * self.amplitude
        return torch.cat((rotated, x[..., width:]), dim=-1)
