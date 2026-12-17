"""Native raw-patch visual embedder for encoder-free VLM training.

One module, two forward paths selected by ``use_fine_patch``:

* v1 (``use_fine_patch=False``), coarse patches:
      patch_ln1 -> patch_proj -> patch_ln2 -> +posemb -> pos_norm

* v2/v3 (``use_fine_patch=True``), fine patches with an in-model 2x2 merge:
      sub_ln -> sub_proj -> GELU -> [pre_conv] -> [rope2d]
      -> 2x2 merge -> merge_ln -> [coarse_pos_emb]
      -> conv_blocks -> RMSNorm -> out_proj

  Bracketed stages are optional. v2 enables rope2d only; v3 enables pre_conv
  and coarse_pos_emb with ``position_encoding_type='none'``. Fine grid
  ``(h, w)`` always yields ``(h//2)*(w//2)`` output tokens, matching cached
  ``<|image_pad|>`` spans.

v1 and v2/v3 build disjoint parameter sets and are not checkpoint-compatible.
"""

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _grid_rows(grid_thw: torch.Tensor) -> List[Tuple[int, int, int]]:
    """Materialise a ``[N, 3]`` grid as python ints."""
    rows = grid_thw.detach().reshape(-1, 3).cpu().tolist()
    return [(int(t), int(h), int(w)) for t, h, w in rows]


def build_rope_cache(
    positions_xy: torch.Tensor,
    dim: int,
    theta: float,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin)`` for a rotate-half 2D RoPE.

    Channels are four contiguous quarters ``[y0 | y1 | x0 | x1]``. Phases are
    accumulated in fp32; ``positions_xy`` is ``[N, 2]`` in ``(x, y)`` order.
    """
    if dim % 4:
        raise ValueError(f"2D RoPE needs dim divisible by 4, got {dim}")
    quarter = dim // 4
    idx = torch.arange(quarter, dtype=torch.float32, device=positions_xy.device)
    inv_freq = theta ** (-idx / quarter)

    xy = positions_xy.to(torch.float32)
    angle_y = xy[:, 1:2] * inv_freq
    angle_x = xy[:, 0:1] * inv_freq
    angle = torch.cat((angle_y, angle_y, angle_x, angle_x), dim=-1)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def apply_2d_rope(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate ``[N, dim]`` states in rotate-half form, in the input dtype."""
    quarter = hidden_states.shape[-1] // 4
    y0, y1, x0, x1 = hidden_states.split(quarter, dim=-1)
    rotated = torch.cat((-y1, y0, -x1, x0), dim=-1)
    dtype = hidden_states.dtype
    return hidden_states * cos.to(dtype) + rotated * sin.to(dtype)


def _depthwise_conv(dim: int, kernel_size: int) -> nn.Conv2d:
    return nn.Conv2d(
        dim,
        dim,
        kernel_size=kernel_size,
        padding=kernel_size // 2,
        groups=dim,
        padding_mode="replicate",
    )


def _grid_conv(
    conv: nn.Conv2d,
    hidden_states: torch.Tensor,
    grids: Sequence[Tuple[int, int, int]],
) -> torch.Tensor:
    """Apply ``conv`` per image, treating each grid as an NHWC feature map."""
    dim = hidden_states.shape[-1]
    outputs: List[torch.Tensor] = []
    offset = 0
    for _, h, w in grids:
        count = h * w
        grid = hidden_states[offset : offset + count]
        grid = grid.reshape(1, h, w, dim).permute(0, 3, 1, 2)
        grid = conv(grid)
        outputs.append(grid.permute(0, 2, 3, 1).reshape(count, dim))
        offset += count
    if offset != hidden_states.shape[0]:
        raise ValueError(
            f"grids cover {offset} tokens but got {hidden_states.shape[0]}"
        )
    return torch.cat(outputs, dim=0)


class NativeRMSNorm(nn.Module):
    """RMSNorm matching ``Gemma4UnifiedRMSNorm``, computed in fp32."""

    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states.float()
        h = h * torch.pow(h.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        if self.with_scale:
            h = h * self.weight.float()
        return h.type_as(hidden_states)


class SpatialMerger(nn.Module):
    """Fold each 2x2 block of fine tokens into one coarse token."""

    def __init__(self, sub_dim: int, out_dim: int, merge: int = 2):
        super().__init__()
        self.sub_dim = sub_dim
        self.merge = merge
        self.proj = nn.Linear(sub_dim * merge * merge, out_dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        fine_grids: Sequence[Tuple[int, int, int]],
    ) -> torch.Tensor:
        m = self.merge
        blocks: List[torch.Tensor] = []
        offset = 0
        for t, h, w in fine_grids:
            if t != 1 or h % m or w % m:
                raise ValueError(
                    f"spatial merge needs T=1 and even spatial dims, "
                    f"got grid ({t}, {h}, {w})"
                )
            count = h * w
            chunk = hidden_states[offset : offset + count]
            chunk = chunk.reshape(h // m, m, w // m, m, self.sub_dim)
            blocks.append(
                chunk.permute(0, 2, 1, 3, 4).reshape(-1, m * m * self.sub_dim)
            )
            offset += count
        if offset != hidden_states.shape[0]:
            raise ValueError(
                f"fine grids cover {offset} tokens but got "
                f"{hidden_states.shape[0]}"
            )
        return self.proj(torch.cat(blocks, dim=0))


class DepthwiseSpatialMixer(nn.Module):
    """Depthwise conv over a per-image grid."""

    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        self.dim = dim
        self.conv = _depthwise_conv(dim, kernel_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        grids: Sequence[Tuple[int, int, int]],
    ) -> torch.Tensor:
        return _grid_conv(self.conv, hidden_states, grids)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, ratio: float = 1.5):
        super().__init__()
        hidden = int(round(dim * ratio))
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class NativeConvBlock(nn.Module):
    """MetaFormer block: independently gated spatial and channel residuals."""

    def __init__(self, dim: int, kernel_size: int, mlp_ratio: float = 1.5):
        super().__init__()
        self.spatial_norm = nn.LayerNorm(dim)
        self.spatial_mixer = DepthwiseSpatialMixer(dim, kernel_size)
        self.spatial_gate = nn.Parameter(torch.zeros(dim))
        self.channel_norm = nn.LayerNorm(dim)
        self.channel_mixer = SwiGLU(dim, mlp_ratio)
        self.channel_gate = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        coarse_grids: Sequence[Tuple[int, int, int]],
    ) -> torch.Tensor:
        mixed = self.spatial_mixer(self.spatial_norm(hidden_states), coarse_grids)
        hidden_states = hidden_states + self.spatial_gate * mixed
        mixed = self.channel_mixer(self.channel_norm(hidden_states))
        return hidden_states + self.channel_gate * mixed


class FinePreConv(nn.Module):
    """Depthwise spatial mixing on the fine grid with a residual."""

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = _depthwise_conv(dim, kernel_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        fine_grids: Sequence[Tuple[int, int, int]],
    ) -> torch.Tensor:
        return hidden_states + _grid_conv(
            self.conv, self.norm(hidden_states), fine_grids
        )


class CoarsePositionEmbedding(nn.Module):
    """Additive factorized XY position embedding on the coarse grid."""

    def __init__(self, dim: int, pos_emb_size: int):
        super().__init__()
        self.pos_emb_size = pos_emb_size
        self.weight = nn.Parameter(torch.empty(pos_emb_size, 2, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        coarse_grids: Sequence[Tuple[int, int, int]],
    ) -> torch.Tensor:
        device = hidden_states.device
        xs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []
        for t, h, w in coarse_grids:
            y, x = torch.meshgrid(
                torch.arange(h, dtype=torch.long, device=device),
                torch.arange(w, dtype=torch.long, device=device),
                indexing="ij",
            )
            x = x.reshape(-1)
            y = y.reshape(-1)
            if t > 1:
                x = x.repeat(t)
                y = y.repeat(t)
            xs.append(x)
            ys.append(y)
        if not xs:
            return self.norm(hidden_states)
        x_idx = torch.cat(xs, dim=0)
        y_idx = torch.cat(ys, dim=0)
        if x_idx.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                f"coarse grids cover {x_idx.shape[0]} tokens but got "
                f"{hidden_states.shape[0]}"
            )
        max_pos = int(torch.maximum(x_idx.max(), y_idx.max()).item())
        if max_pos >= self.pos_emb_size:
            raise ValueError(
                f"coarse position id {max_pos} exceeds "
                f"coarse_pos_emb_size={self.pos_emb_size}"
            )
        pos = self.weight[:, 0, :][x_idx] + self.weight[:, 1, :][y_idx]
        return self.norm(hidden_states + pos.to(hidden_states.dtype))


class NativeMultimodalEmbedder(nn.Module):
    """Project ``mm_embed_dim`` visual features into the text hidden size."""

    def __init__(self, mm_embed_dim: int, text_hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.embedding_pre_projection_norm = NativeRMSNorm(
            mm_embed_dim, eps=eps, with_scale=False
        )
        self.embedding_projection = nn.Linear(
            mm_embed_dim, text_hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.embedding_projection(
            self.embedding_pre_projection_norm(hidden_states)
        )


class NativeVisualEmbedder(nn.Module):
    """Project raw RGB patches directly into the LLM hidden space."""

    def __init__(
        self,
        patch_size: int,
        hidden_size: int,
        pos_emb_size: int = 2048,
        init_std: float = 0.02,
        dtype: torch.dtype = torch.bfloat16,
        position_encoding_type: str = "legacy_abs",
        # --- v2 options ---
        use_fine_patch: bool = False,
        sub_dim: int = 768,
        mm_embed_dim: Optional[int] = None,
        conv_kernel_sizes: Sequence[int] = (3, 5),
        mlp_ratio: float = 1.5,
        rope_theta: float = 100.0,
        rms_norm_eps: float = 1e-6,
        # --- v3 options ---
        use_pre_conv: bool = False,
        pre_conv_kernel_size: int = 3,
        use_coarse_pos_emb: bool = False,
        coarse_pos_emb_size: int = 512,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.raw_patch_dim = patch_size * patch_size * 3
        self.hidden_size = hidden_size
        self.pos_emb_size = pos_emb_size
        self.use_fine_patch = use_fine_patch

        if use_fine_patch:
            if position_encoding_type not in {"rope2d", "none"}:
                raise ValueError(
                    "use_fine_patch requires position_encoding_type 'rope2d' or "
                    f"'none', got {position_encoding_type!r}"
                )
            if position_encoding_type == "rope2d" and sub_dim % 4:
                raise ValueError(f"sub_dim must be divisible by 4, got {sub_dim}")
            if position_encoding_type == "none" and not use_coarse_pos_emb:
                raise ValueError(
                    "position_encoding_type='none' drops the pre-merge RoPE, so "
                    "use_coarse_pos_emb must be set to keep positional signal"
                )
            if pre_conv_kernel_size % 2 == 0:
                raise ValueError(
                    f"pre_conv_kernel_size must be odd, got {pre_conv_kernel_size}"
                )
        elif position_encoding_type not in {"legacy_abs", "dynamic"}:
            raise ValueError(
                f"Unsupported native position encoding: {position_encoding_type}"
            )
        self.position_encoding_type = position_encoding_type
        self.use_pre_conv = use_pre_conv
        self.use_coarse_pos_emb = use_coarse_pos_emb

        if use_fine_patch:
            self.sub_dim = sub_dim
            self.mm_embed_dim = mm_embed_dim or hidden_size
            self.rope_theta = float(rope_theta)

            self.sub_ln = nn.LayerNorm(self.raw_patch_dim)
            self.sub_proj = nn.Linear(self.raw_patch_dim, sub_dim, bias=True)
            self.pre_conv = (
                FinePreConv(sub_dim, pre_conv_kernel_size) if use_pre_conv else None
            )
            self.merger = SpatialMerger(sub_dim, self.mm_embed_dim, merge=2)
            self.merge_ln = nn.LayerNorm(self.mm_embed_dim)
            self.coarse_pos_emb = (
                CoarsePositionEmbedding(self.mm_embed_dim, coarse_pos_emb_size)
                if use_coarse_pos_emb
                else None
            )
            self.conv_blocks = nn.ModuleList(
                NativeConvBlock(self.mm_embed_dim, int(k), mlp_ratio)
                for k in conv_kernel_sizes
            )
            self.multimodal_embedder = NativeMultimodalEmbedder(
                self.mm_embed_dim, hidden_size, eps=rms_norm_eps
            )
        else:
            self.patch_ln1 = nn.LayerNorm(self.raw_patch_dim)
            self.patch_proj = nn.Linear(self.raw_patch_dim, hidden_size, bias=True)
            self.patch_ln2 = nn.LayerNorm(hidden_size)
            self.pos_embedding = nn.Parameter(
                torch.empty(pos_emb_size, 2, hidden_size)
            )
            self.pos_norm = nn.LayerNorm(hidden_size)

        self.reset_parameters(init_std)
        self.to(dtype=dtype)

    # -- init ---------------------------------------------------------------

    def reset_parameters(self, init_std: float):
        def linear(module: nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        def norm(module: nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

        if not self.use_fine_patch:
            linear(self.patch_proj)
            nn.init.normal_(self.pos_embedding, mean=0.0, std=init_std)
            for module in (self.patch_ln1, self.patch_ln2, self.pos_norm):
                norm(module)
            return

        norm(self.sub_ln)
        linear(self.sub_proj)
        if self.pre_conv is not None:
            norm(self.pre_conv.norm)
            nn.init.normal_(self.pre_conv.conv.weight, mean=0.0, std=init_std)
            nn.init.zeros_(self.pre_conv.conv.bias)
        linear(self.merger.proj)
        norm(self.merge_ln)
        if self.coarse_pos_emb is not None:
            nn.init.normal_(self.coarse_pos_emb.weight, mean=0.0, std=init_std)
            norm(self.coarse_pos_emb.norm)
        for block in self.conv_blocks:
            norm(block.spatial_norm)
            norm(block.channel_norm)
            conv = block.spatial_mixer.conv
            fan_in = conv.kernel_size[0] * conv.kernel_size[1]
            nn.init.normal_(conv.weight, mean=0.0, std=fan_in ** -0.5)
            nn.init.zeros_(conv.bias)
            for proj in (
                block.channel_mixer.gate_proj,
                block.channel_mixer.up_proj,
                block.channel_mixer.down_proj,
            ):
                linear(proj)
            nn.init.zeros_(block.spatial_gate)
            nn.init.zeros_(block.channel_gate)
        linear(self.multimodal_embedder.embedding_projection)

    # -- forward ------------------------------------------------------------

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        image_grid_thw: torch.Tensor = None,
        pixel_fine_grid_thw: torch.Tensor = None,
    ) -> torch.Tensor:
        if pixel_values.numel() == 0:
            return pixel_values.new_empty((0, self.hidden_size))
        if pixel_values.shape[-1] != self.raw_patch_dim:
            raise ValueError(
                f"Native embedder expected raw patch dim {self.raw_patch_dim}, "
                f"got {pixel_values.shape[-1]}"
            )
        if pixel_position_ids is None:
            raise ValueError("Native embedder requires pixel_position_ids")

        if self.use_fine_patch:
            return self._forward_fine(
                pixel_values, pixel_position_ids, pixel_fine_grid_thw
            )
        return self._forward_coarse(
            pixel_values, pixel_position_ids, image_grid_thw
        )

    def _forward_coarse(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor],
    ) -> torch.Tensor:
        positions = pixel_position_ids.to(pixel_values.device).long()
        if self.position_encoding_type == "legacy_abs":
            if positions.numel():
                max_pos = int(positions.clamp_min(0).max().item())
                if max_pos >= self.pos_emb_size:
                    raise ValueError(
                        f"Native embedder position id {max_pos} exceeds "
                        f"pos_emb_size={self.pos_emb_size}"
                    )
            position_embeds = self._factorized_posemb(positions)
        else:
            if image_grid_thw is None:
                raise ValueError("dynamic requires image_grid_thw")
            position_embeds = self._dynamic_posemb(
                positions, image_grid_thw.to(pixel_values.device)
            )

        hidden_states = self.patch_ln1(pixel_values.to(self.patch_ln1.weight.dtype))
        hidden_states = self.patch_proj(hidden_states)
        hidden_states = self.patch_ln2(hidden_states)
        hidden_states = hidden_states + position_embeds.to(hidden_states.dtype)
        return self.pos_norm(hidden_states)

    def _forward_fine(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        pixel_fine_grid_thw: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if pixel_fine_grid_thw is None:
            raise ValueError("use_fine_patch requires pixel_fine_grid_thw")
        fine_grids = _grid_rows(pixel_fine_grid_thw)
        coarse_grids = [(t, h // 2, w // 2) for t, h, w in fine_grids]

        hidden_states = self.sub_ln(pixel_values.to(self.sub_ln.weight.dtype))
        hidden_states = F.gelu(self.sub_proj(hidden_states))

        if self.pre_conv is not None:
            hidden_states = self.pre_conv(hidden_states, fine_grids)

        if self.position_encoding_type == "rope2d":
            cos, sin = build_rope_cache(
                pixel_position_ids.to(pixel_values.device),
                self.sub_dim,
                self.rope_theta,
                dtype=hidden_states.dtype,
            )
            hidden_states = apply_2d_rope(hidden_states, cos, sin)

        hidden_states = self.merge_ln(self.merger(hidden_states, fine_grids))
        if self.coarse_pos_emb is not None:
            hidden_states = self.coarse_pos_emb(hidden_states, coarse_grids)
        for block in self.conv_blocks:
            hidden_states = block(hidden_states, coarse_grids)
        return self.multimodal_embedder(hidden_states)

    # -- coarse-path positional encodings ----------------------------------

    def _factorized_posemb(self, positions_xy: torch.Tensor) -> torch.Tensor:
        valid = positions_xy >= 0
        positions_xy = positions_xy.clamp_min(0)
        x_emb = self.pos_embedding[:, 0, :][positions_xy[:, 0]] * valid[:, 0].unsqueeze(-1)
        y_emb = self.pos_embedding[:, 1, :][positions_xy[:, 1]] * valid[:, 1].unsqueeze(-1)
        return x_emb + y_emb

    def _dynamic_posemb(
        self,
        positions_xy: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        grids = image_grid_thw.reshape(-1, 3).long()
        counts = grids.prod(dim=-1)
        if int(counts.sum().item()) != positions_xy.shape[0]:
            raise ValueError(
                "Native position/grid mismatch: "
                f"grid tokens={int(counts.sum().item())}, "
                f"positions={positions_xy.shape[0]}"
            )
        grid_hw = grids[:, 1:3].repeat_interleave(counts, dim=0)
        grid_h = grid_hw[:, 0].to(torch.float32)
        grid_w = grid_hw[:, 1].to(torch.float32)
        long_side = torch.maximum(grid_h, grid_w)

        valid = positions_xy >= 0
        xy = positions_xy.clamp_min(0).to(torch.float32)
        center = (self.pos_emb_size - 1) / 2.0
        scale = (self.pos_emb_size - 1) / (long_side - 1).clamp_min(1.0)
        coord_x = center + (xy[:, 0] - (grid_w - 1) / 2.0) * scale
        coord_y = center + (xy[:, 1] - (grid_h - 1) / 2.0) * scale
        coord_x = coord_x.clamp(0, self.pos_emb_size - 1)
        coord_y = coord_y.clamp(0, self.pos_emb_size - 1)

        x_emb = self._interpolate_axis(self.pos_embedding[:, 0, :], coord_x)
        y_emb = self._interpolate_axis(self.pos_embedding[:, 1, :], coord_y)
        x_emb = x_emb * valid[:, 0].unsqueeze(-1)
        y_emb = y_emb * valid[:, 1].unsqueeze(-1)
        return x_emb + y_emb

    @staticmethod
    def _interpolate_axis(table: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        lower = coordinates.floor().long()
        upper = (lower + 1).clamp_max(table.shape[0] - 1)
        weight = (coordinates - lower.to(coordinates.dtype)).to(table.dtype).unsqueeze(-1)
        return table[lower] * (1 - weight) + table[upper] * weight

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device
