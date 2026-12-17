"""3D contact geometry → per-action, per-channel gated residual."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

Mode = Literal["off", "add", "gated"]


@dataclass(frozen=True)
class Touch:
    """One aligned tactile frame per example. Use fixed sensor coordinates.

    xyz: [B,N,3], calibrated and scaled with a fixed sensor-specific scale.
    mask: [B,N] valid points. An empty sample normally means missing input.
    valid: [B] sensor online, frame received, calibration valid.
    age_ms: [B] decision timestamp minus acquisition timestamp, in ms.
    no_contact: [B] optional explicit, valid negative contact observation.
    """

    xyz: Tensor
    mask: Tensor
    valid: Tensor
    age_ms: Tensor
    no_contact: Tensor | None = None

    def usable(self, max_age_ms: float) -> Tensor:
        return self.masks(max_age_ms)[2]

    def masks(self, max_age_ms: float):
        xyz, mask, valid, age = self.xyz, self.mask, self.valid, self.age_ms
        neg = self.no_contact
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or not xyz.is_floating_point():
            raise ValueError("xyz must be floating point [B,N,3]")
        b, n, _ = xyz.shape
        if mask.shape != (b, n) or valid.shape != (b,) or age.shape != (b,):
            raise ValueError("Expected mask [B,N], valid [B], age_ms [B]")
        if neg is None:
            neg = torch.zeros_like(valid)
        if neg.shape != (b,) or any(x.dtype != torch.bool for x in (mask, valid, neg)):
            raise ValueError("mask, valid and no_contact must be boolean with matching batch")
        if any(x.device != xyz.device for x in (mask, valid, age, neg)):
            raise ValueError("All tactile fields must share a device")

        live = valid & torch.isfinite(age) & (age >= 0) & (age <= max_age_ms)
        keep = mask & xyz.isfinite().all(-1) & live[:, None] & ~neg[:, None]
        return keep, neg, live & (neg | keep.any(1))


@dataclass(frozen=True)
class Encoded:
    z: Tensor  # [B,D]
    valid: Tensor  # [B]


class PointEncoder(nn.Module):
    """Shared point MLP and masked mean/max. Preserve absolute contact location."""

    def __init__(self, width: int, hidden: int = 64):
        super().__init__()
        self.point = nn.Sequential(
            nn.Linear(3, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.project = nn.Sequential(nn.Linear(2 * hidden, width), nn.LayerNorm(width))
        self.no_contact = nn.Parameter(torch.zeros(width))

    def forward(self, frame: Touch, max_age_ms: float) -> Encoded:
        keep, neg, usable = frame.masks(max_age_ms)
        xyz = frame.xyz
        b, n, _ = xyz.shape
        # N=0 is supported. Never send NaN/Inf padding through a learnable layer.
        if n == 0:
            xyz = xyz.new_zeros(b, 1, 3)
            keep = keep.new_zeros(b, 1)
        xyz = xyz.to(self.point[0].weight.dtype)
        clean = torch.where(keep[..., None], xyz, 0.0)
        feat = self.point(clean)
        count = keep.sum(1, keepdim=True)
        mean = feat.masked_fill(~keep[..., None], 0).float().sum(1) / count.clamp_min(1)
        peak = feat.masked_fill(~keep[..., None], torch.finfo(feat.dtype).min).amax(1)
        peak = torch.where(count > 0, peak, 0.0)
        z = self.project(torch.cat((mean.to(feat.dtype), peak), dim=-1))
        z = torch.where(neg[:, None], self.no_contact.to(z.dtype), z)
        return Encoded(torch.where(usable[:, None], z, 0.0), usable)


class TactileFusion(nn.Module):
    """Encode once per observation, then call forward at each flow step."""

    def __init__(self, width: int, max_age_ms: float = 100.0):
        super().__init__()
        if width < 2 or not math.isfinite(max_age_ms) or max_age_ms < 0:
            raise ValueError("Invalid expert width or frame age threshold")
        self.width = width
        self.max_age_ms = max_age_ms
        self.encoder = PointEncoder(width)
        self.gate = nn.Linear(2 * width, width)
        # A small initial gate reduces perturbations without blocking gradients.
        nn.init.constant_(self.gate.bias, -3.0)

    def encode(self, touch: Touch) -> Encoded:
        return self.encoder(touch, self.max_age_ms)

    def forward(
        self,
        h: Tensor,
        encoded: Encoded | None,
        mode: Mode = "gated",
        *,
        return_gate: bool = False,
    ):
        """h [B,H,D] holds the last H expert tokens before action_out_proj."""
        if h.ndim != 3 or h.shape[-1] != self.width or not h.is_floating_point():
            raise ValueError("Expected floating hidden states [B,H,expert_width]")
        if mode not in ("off", "add", "gated"):
            raise ValueError(f"Unknown fusion mode {mode}")
        if encoded is None or mode == "off":
            return (h, torch.zeros_like(h)) if return_gate else h

        z, valid = encoded.z, encoded.valid
        if z.shape != (h.shape[0], self.width) or valid.shape != (h.shape[0],):
            raise ValueError("Touch and actions must have identical batch sizes and widths")
        z = z[:, None, :].expand(-1, h.shape[1], -1)
        if mode == "gated":
            pair = torch.cat((h, z), dim=-1).to(self.gate.weight.dtype)
            g = torch.sigmoid(self.gate(pair))
        else:
            g = torch.ones_like(z)
        enabled = valid[:, None, None]
        g = torch.where(enabled, g, 0.0)
        fused = torch.where(enabled, h + (g * z).to(h.dtype), h)
        return (fused, g) if return_gate else fused
