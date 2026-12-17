# SPDX-License-Identifier: Apache-2.0
"""SGLang multimodal processor for Youtu-VL-A4B-Base (native embedder or Qwen3-VL ViT)."""

import copy
import ctypes
import logging
import os

import torch

from sglang.srt.managers.schedule_batch import Modality
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

from .youtu_vl_moe import YoutuVLMoEForConditionalGeneration


def _gpu_mm_hash_enabled() -> bool:
    """Read UTU_OPT_GPU_MM_HASH without importing utu_opt/triton in tokenizer processes."""
    if os.environ.get("UTU_OPT", "1").strip().lower() in ("0", "false", "off", ""):
        return False
    return os.environ.get("UTU_OPT_GPU_MM_HASH", "0").strip().lower() not in ("0", "false", "off", "")

logger = logging.getLogger(__name__)

_M_TRIM_THRESHOLD = -1
_M_MMAP_THRESHOLD = -3
_heap_retained = False


def _retain_staging_heap():
    """Keep per-image CPU staging chunks on a reusable, never-trimmed heap.

    The GPU-hash path copies each image's features to the CPU separately on
    the tokenizer's main thread. glibc places these chunks on the brk heap
    and returns the whole freed range to the OS when the request's last small
    allocation above it dies, i.e. right before the final streamed token
    (~40 ms at 64K, ~270 ms at 512K). Called only from the tokenizer process;
    schedulers also build this processor for M-RoPE fallback.
    """
    global _heap_retained
    if _heap_retained:
        return
    _heap_retained = True
    try:
        libc = ctypes.CDLL("libc.so.6")
        # 32 MiB is glibc's 64-bit ceiling; larger chunks stay on mmap.
        ok = libc.mallopt(_M_MMAP_THRESHOLD, 32 << 20) and libc.mallopt(_M_TRIM_THRESHOLD, -1)
    except OSError:
        ok = False
    if not ok:
        logger.warning("mallopt failed; the final streamed token may stall on heap trimming")


class YoutuVLImageProcessor(QwenVLImageProcessor):
    """Native: build raw-patch features via the artifact's HF processor.
    qwen3_vit: plain Qwen3-VL image preprocessing (merge 2)."""

    models = [YoutuVLMoEForConditionalGeneration]
    gpu_image_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        self.native = (
            getattr(hf_config, "vision_embedder_type", "native_embedder")
            == "native_embedder"
        )
        if not self.native:
            # The custom model_type misses QwenVLImageProcessor's automatic
            # 16-thread I/O setting. Match its PNG loading parallelism before
            # BaseMultimodalProcessor constructs the executor. Explicit server
            # arguments / SGLANG_IO_WORKERS continue to override this default.
            self.auto_mm_io_worker_num = 16
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        # SGLang's rope-index helper dispatches by model_type.
        self.model_type = "qwen3_vl"
        if not self.native:
            # UTU_OPT_GPU_MM_HASH: hash each image's pixel_values on the GPU
            # before the CPU transfer. Otherwise every TP rank SHA-256es the
            # per-image fp32 features on the CPU before the first prefill.
            self.precompute_hash_before_cpu_transfer = _gpu_mm_hash_enabled()
            return
        # The custom HF processor returns these tensors in addition to the raw
        # patch feature. Register them as image-owned model-specific data.
        self.ATTR_NAME_TO_MODALITY["pixel_position_ids"] = Modality.IMAGE
        self.ATTR_NAME_TO_MODALITY["pixel_fine_grid_thw"] = Modality.IMAGE
        # The Qwen artifact fast path calls image_processor directly and would
        # bypass YoutuVLMoEProcessor.__call__, yielding normalized ViT patches.
        self.uses_media_artifacts_without_cache = False
        # MRoPE consumes the processor's coarse [1,H/2,W/2] grid directly.
        self._spatial_merge_size = 1

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        if not self.native:
            if self.precompute_hash_before_cpu_transfer:
                _retain_staging_heap()
            output = await super().process_mm_data_async(
                image_data, input_text, request_obj, *args, **kwargs
            )
            if self.precompute_hash_before_cpu_transfer:
                # The GPU hash bypasses SGLang's per-request fast-processor
                # MemPool; release the cached temporaries on the base GPU.
                device = self._fast_image_processor_device(self._processor)
                if device is not None and torch.device(device).type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
            return output
        if request_obj.video_data:
            raise ValueError(
                "The formal native_embedder training recipe has no video data; "
                "native video inference is not implemented."
            )
        # Always take the full processor path so raw patchification is applied,
        # even when the global multimodal artifact cache is enabled.
        return await self._process_mm_data_uncached(
            image_data, input_text, request_obj, *args, **kwargs
        )

    def _postprocess_mm_items_before_transport(self, mm_items, *, images):
        """Split bundled images by fine-grid rows before hashing/IPC transport."""
        if not self.native:
            return super()._postprocess_mm_items_before_transport(mm_items, images=images)
        del images
        expanded = []
        for item in mm_items:
            if not item.is_image() or not item.offsets or len(item.offsets) <= 1:
                expanded.append(item)
                continue
            fine_grids = item.model_specific_data.get("pixel_fine_grid_thw")
            coarse_grids = item.model_specific_data.get("image_grid_thw")
            positions = item.model_specific_data.get("pixel_position_ids")
            if fine_grids is None or coarse_grids is None or positions is None:
                raise ValueError(
                    "Bundled native images require fine/coarse grids and pixel positions."
                )
            fine_grids = torch.as_tensor(fine_grids, dtype=torch.long)
            coarse_grids = torch.as_tensor(coarse_grids, dtype=torch.long)
            if fine_grids.shape[0] != len(item.offsets):
                raise ValueError(
                    "Native image item/grid mismatch: "
                    f"offsets={len(item.offsets)}, fine_grids={fine_grids.shape[0]}."
                )
            lengths = fine_grids.prod(dim=-1).tolist()
            if sum(int(length) for length in lengths) != int(item.feature.shape[0]):
                raise ValueError(
                    "Native image raw-patch rows do not match fine grids: "
                    f"rows={item.feature.shape[0]}, lengths={lengths}."
                )
            start = 0
            for index, length in enumerate(lengths):
                end = start + int(length)
                new_item = copy.copy(item)
                new_item.feature = item.feature[start:end]
                new_item.offsets = [item.offsets[index]]
                new_item.model_specific_data = {
                    "image_grid_thw": coarse_grids[index : index + 1],
                    "pixel_fine_grid_thw": fine_grids[index : index + 1],
                    "pixel_position_ids": positions[start:end],
                }
                new_item.hash = None
                new_item.pad_value = None
                expanded.append(new_item)
                start = end
        return expanded
