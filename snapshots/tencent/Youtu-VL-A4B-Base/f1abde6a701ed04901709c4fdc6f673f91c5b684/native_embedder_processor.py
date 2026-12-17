"""Native embedder image patchification for VLM training."""

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class RawPatchifyConfig:
    patch_size: int = 16
    rescale_factor: float = 1.0 / 255.0
    legacy_spatial_merge_size: int = 2
    # Emit fine-grained patches on the original Qwen3-VL grid and let the model
    # do the 2x2 merge. Output token count is unchanged either way.
    use_fine_patch: bool = False

    @property
    def raw_patch_dim(self) -> int:
        return self.patch_size * self.patch_size * 3


class NativeEmbedderImageProcessor:
    """Generate raw RGB patches for the native embedder path.

    The cached Qwen3-VL ``image_grid_thw`` is the source of truth for how many
    ``<|image_pad|>`` tokens already exist in ``input_ids``.

    * legacy (``use_fine_patch=False``): downscale by 2x, then slice, giving
      ``(H//2) * (W//2)`` tokens that each carry a quarter of their region's
      pixels.
    * fine (``use_fine_patch=True``): slice on the original ``[1, H, W]`` grid
      for ``H * W`` tokens at full resolution; the model folds each 2x2 block
      into one token, so the LLM still sees ``(H//2) * (W//2)``.

    ``image_grid_thw`` is always the coarse grid (the collator needs it for
    MRoPE) and ``pixel_fine_grid_thw`` always the fine one (the model needs it
    for the merge). They are separate fields because the two consumers have
    opposite requirements; sharing one silently corrupts either the token count
    or the MRoPE positions.
    """

    def __init__(self, config: Optional[RawPatchifyConfig] = None):
        self.config = config or RawPatchifyConfig()

    def __call__(self, images: Sequence, qwen_grid_thw: torch.Tensor) -> dict:
        if len(images) != len(qwen_grid_thw):
            raise ValueError(
                f"Number of images ({len(images)}) does not match image_grid_thw "
                f"entries ({len(qwen_grid_thw)})"
            )

        merge = self.config.legacy_spatial_merge_size
        fine = self.config.use_fine_patch

        all_patches: List[torch.Tensor] = []
        all_positions: List[torch.Tensor] = []
        coarse_grids: List[List[int]] = []
        fine_grids: List[List[int]] = []

        for image, grid in zip(images, qwen_grid_thw):
            t, h, w = (int(x) for x in grid.tolist())
            if t != 1:
                raise ValueError(
                    "Raw-patch image processor expects image grids with T=1; "
                    f"got image_grid_thw={grid.tolist()}"
                )

            coarse_h = h // merge
            coarse_w = w // merge
            if coarse_h <= 0 or coarse_w <= 0:
                raise ValueError(
                    f"Invalid target grid from image_grid_thw={grid.tolist()} and "
                    f"legacy_spatial_merge_size={merge}"
                )

            if fine:
                # smart_resize normally makes H/W multiples of
                # patch_size*merge_size, but cached data from a different
                # processor version may not -- fail loudly rather than truncate.
                if h % merge or w % merge:
                    raise ValueError(
                        f"use_fine_patch requires image_grid_thw divisible by "
                        f"{merge} on both spatial axes; got {grid.tolist()}"
                    )
                grid_h, grid_w = h, w
            else:
                grid_h, grid_w = coarse_h, coarse_w

            patches = self._patchify_image(image, grid_h, grid_w)
            positions = self._position_ids(grid_h, grid_w)

            all_patches.append(patches)
            all_positions.append(positions)
            coarse_grids.append([1, coarse_h, coarse_w])
            fine_grids.append([1, grid_h, grid_w])

        if not all_patches:
            return {
                "pixel_values": torch.empty(
                    0, self.config.raw_patch_dim, dtype=torch.float16
                ),
                "pixel_position_ids": torch.empty(0, 2, dtype=torch.long),
                "image_grid_thw": torch.empty(0, 3, dtype=torch.long),
                "pixel_fine_grid_thw": torch.empty(0, 3, dtype=torch.long),
            }

        return {
            "pixel_values": torch.cat(all_patches, dim=0),
            "pixel_position_ids": torch.cat(all_positions, dim=0),
            "image_grid_thw": torch.tensor(coarse_grids, dtype=torch.long),
            "pixel_fine_grid_thw": torch.tensor(fine_grids, dtype=torch.long),
        }

    def _patchify_image(self, image, grid_h: int, grid_w: int) -> torch.Tensor:
        from PIL import Image

        if image.mode != "RGB":
            image = image.convert("RGB")

        patch = self.config.patch_size
        target_size = (grid_w * patch, grid_h * patch)
        resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
        image = image.resize(target_size, resample=resample)

        arr = np.asarray(image, dtype=np.float32) * self.config.rescale_factor
        arr = arr.reshape(grid_h, patch, grid_w, patch, 3)
        arr = arr.transpose(0, 2, 1, 3, 4).reshape(grid_h * grid_w, -1)
        return torch.from_numpy(arr).to(torch.float16)

    @staticmethod
    def _position_ids(grid_h: int, grid_w: int) -> torch.Tensor:
        y, x = torch.meshgrid(
            torch.arange(grid_h, dtype=torch.long),
            torch.arange(grid_w, dtype=torch.long),
            indexing="ij",
        )
        return torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)
