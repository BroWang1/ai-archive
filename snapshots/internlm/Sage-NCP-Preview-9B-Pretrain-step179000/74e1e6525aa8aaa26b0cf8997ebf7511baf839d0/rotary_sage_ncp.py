"""Rotary position embeddings for Sage-NCP multi-head latent attention."""

from __future__ import annotations

import torch
from torch import Tensor

from .configuration_sage_ncp import SageNCPConfig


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
