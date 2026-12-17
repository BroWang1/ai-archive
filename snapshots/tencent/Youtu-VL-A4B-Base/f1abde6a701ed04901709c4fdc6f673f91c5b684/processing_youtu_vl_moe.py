# coding=utf-8
"""
UTU-VL MoE 处理器。

Qwen3VLProcessor 仍负责 resize/grid、prompt placeholder 展开和 tokenizer；
正式 native_embedder 路径随后把 Qwen pixel_values 替换为训练侧一致的
未归一化 RGB 16x16 raw patches，并同时保留 fine/coarse 两套 grid。
- image_token_id = 128017 (<|image_pad|>)
- video_token_id = 128017 (<|image_pad|>, 与 Stage3 训练一致；128032 是字面量 ｜DSML｜)
"""

from transformers.image_transforms import to_pil_image
from transformers.image_utils import make_flat_list_of_images
from transformers.models.qwen3_vl import Qwen3VLProcessor
import torch

from .native_embedder_processor import NativeEmbedderImageProcessor, RawPatchifyConfig


class YoutuVLMoEProcessor(Qwen3VLProcessor):
    """
    UTU-VL MoE processor.

    Qwen preprocessing remains the source of truth for resize geometry and the
    number of image placeholders.  Native raw patches are generated from the
    same input images and Qwen fine grid, so model-internal 2x2 merging exactly
    reproduces the encoder-free training path.
    """

    image_token = "<|image_pad|>"
    video_token = "<|image_pad|>"
    vision_start_token = "<|vision_start|>"
    vision_end_token = "<|vision_end|>"

    # The exported tokenizer has only a fast implementation. A one-element
    # tuple breaks recent Transformers' default ``use_fast=True`` dispatch,
    # because ProcessorMixin interprets tuples as a slow/fast pair.
    tokenizer_class = "PreTrainedTokenizerFast"

    # Frontend options must be named parameters: ProcessorMixin.from_pretrained
    # forwards only explicit __init__ arguments from processor_config.json.
    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        video_processor=None,
        chat_template=None,
        vision_embedder_type="native_embedder",
        native_embedder_patch_size=16,
        native_embedder_use_fine_patch=True,
        legacy_spatial_merge_size=2,
        **kwargs,
    ):
        self.vision_embedder_type = vision_embedder_type
        native_patch_size = int(native_embedder_patch_size)
        native_use_fine_patch = bool(native_embedder_use_fine_patch)
        legacy_merge = int(legacy_spatial_merge_size)
        self.native_image_processor = NativeEmbedderImageProcessor(
            RawPatchifyConfig(
                patch_size=native_patch_size,
                legacy_spatial_merge_size=legacy_merge,
                use_fine_patch=native_use_fine_patch,
            )
        )
        if tokenizer is not None:
            tokenizer.image_token = self.image_token
            tokenizer.video_token = self.video_token
            tokenizer.vision_start_token = self.vision_start_token
            tokenizer.vision_end_token = self.vision_end_token
            tokenizer.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
            tokenizer.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
            tokenizer.vision_start_token_id = tokenizer.convert_tokens_to_ids(self.vision_start_token)
            tokenizer.vision_end_token_id = tokenizer.convert_tokens_to_ids(self.vision_end_token)
        super().__init__(image_processor, tokenizer, video_processor, chat_template=chat_template, **kwargs)

    def _restore_image_token_type_ids(self, outputs, *, images, videos):
        """Restore image token types when video_token aliases image_token."""
        if images is None or videos is not None:
            return outputs
        mm_types = outputs.get("mm_token_type_ids")
        input_ids = outputs.get("input_ids")
        image_token_id = getattr(self, "image_token_id", None)
        if mm_types is None or input_ids is None or image_token_id is None:
            return outputs
        if isinstance(mm_types, torch.Tensor) and isinstance(input_ids, torch.Tensor):
            mm_types = mm_types.clone()
            mm_types[input_ids == image_token_id] = 1
            outputs["mm_token_type_ids"] = mm_types
        elif hasattr(mm_types, "copy") and hasattr(input_ids, "__eq__"):
            mm_types = mm_types.copy()
            mm_types[input_ids == image_token_id] = 1
            outputs["mm_token_type_ids"] = mm_types
        elif isinstance(mm_types, list) and isinstance(input_ids, list):
            if input_ids and isinstance(input_ids[0], list):
                outputs["mm_token_type_ids"] = [
                    [1 if tok == image_token_id else t for tok, t in zip(ids_row, type_row)]
                    for ids_row, type_row in zip(input_ids, mm_types)
                ]
            else:
                outputs["mm_token_type_ids"] = [
                    1 if tok == image_token_id else t for tok, t in zip(input_ids, mm_types)
                ]
        return outputs

    def __call__(self, images=None, text=None, videos=None, **kwargs):
        if self.vision_embedder_type != "native_embedder":
            outputs = super().__call__(images=images, text=text, videos=videos, **kwargs)
            return self._restore_image_token_type_ids(outputs, images=images, videos=videos)
        if videos is not None:
            raise ValueError(
                "The formal native_embedder training recipe has no video data; "
                "native video inference is not implemented."
            )

        outputs = super().__call__(images=images, text=text, videos=None, **kwargs)
        outputs = self._restore_image_token_type_ids(outputs, images=images, videos=None)
        if images is None:
            return outputs

        fine_grid_thw = outputs.get("image_grid_thw")
        if fine_grid_thw is None:
            raise ValueError("Qwen image preprocessing did not return image_grid_thw.")
        flat_images = make_flat_list_of_images(images)
        pil_images = [
            to_pil_image(
                image.detach().cpu() if isinstance(image, torch.Tensor) else image
            ).convert("RGB")
            for image in flat_images
        ]
        native = self.native_image_processor(pil_images, fine_grid_thw.cpu())

        outputs["pixel_values"] = native["pixel_values"]
        outputs["pixel_position_ids"] = native["pixel_position_ids"]
        outputs["pixel_fine_grid_thw"] = native["pixel_fine_grid_thw"]
        # The LLM sees one token per model-internal 2x2 merge block.  This grid
        # therefore drives placeholder spans and MRoPE with spatial_merge_size=1.
        outputs["image_grid_thw"] = native["image_grid_thw"]
        return outputs


__all__ = ["YoutuVLMoEProcessor"]
