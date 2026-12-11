"""Sentence Transformers integration for WeMM-Embedding-Omni."""
import mimetypes
from pathlib import Path
from urllib.parse import urlsplit
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from sentence_transformers.models import Transformer
from torch.nn import functional as F


class WeMMTransformer(Transformer):
    forward_kwargs = {"dimension", "media_root"}

    def __init__(self, model_name_or_path, **kwargs):
        model_kwargs = dict(kwargs.get("model_kwargs") or {})
        model_kwargs.setdefault("dtype", "bfloat16")
        model_kwargs.setdefault("attn_implementation", "sdpa")
        super().__init__(model_name_or_path, **{**kwargs, "model_kwargs": model_kwargs})
        self.model_forward_params = set(self.processor.model_input_names) | {"dimension"}

    def _apply(self, fn, recurse=True):
        placements = getattr(self.model, "hf_device_map", {})
        if len(set(placements.values())) > 1:
            # encode() moves its modules to the input device even after Accelerate dispatch.
            weight = self.model.get_input_embeddings().weight
            probe = torch.empty(0, dtype=weight.dtype, device="cpu")
            moved = fn(probe)
            if weight.device.type != "cpu" and moved.device == weight.device and moved.dtype == probe.dtype:
                return self
        return super()._apply(fn, recurse=recurse)

    def get_embedding_dimension(self):
        return self.config.embedding_dimension

    def _chat(self, messages, prompt):
        roles = {"user": "human", "assistant": "gpt", "system": "system"}
        turns, media = [], []
        with TemporaryDirectory() as tmp:
            for message in messages:
                content = message["content"]
                parts = []
                for item in ([{"type": "text", "text": content}] if isinstance(content, str) else content):
                    kind = item["type"]
                    if kind == "text":
                        parts.append(item["text"])
                        continue
                    if kind not in ("image", "audio", "video", "video_audio"):
                        raise ValueError(f"Unsupported content type: {kind}")
                    value = item.get(kind, item.get("url", item.get("path")))
                    if kind == "video_audio" and value is None:
                        value = item.get("video")
                    media.append({"type": kind, "path": self.processor._local(value, "video" if kind == "video_audio" else kind, tmp)})
                    parts.append("<" + kind + ">")
                turns.append({"from": roles[message["role"]], "value": "".join(parts)})
            if prompt:
                first = next(turn for turn in turns if turn["from"] == "human")
                first["value"] = prompt + first["value"]
            return self.processor.prepare({"conversations": turns, "media": media})

    def _prepare(self, sample, prompt, media_root):
        if isinstance(sample, (str, Path)):
            value = str(sample)
            kind = "text"
            if isinstance(sample, Path) or value.startswith(("https://", "http://", "file://")) or (len(value) < 256 and "\n" not in value and Path(value).is_file()):
                mime = mimetypes.guess_type(urlsplit(value).path)[0] or ""
                if mime.split("/")[0] in {"audio", "image", "video"}:
                    kind = mime.split("/")[0]
            sample = {kind: value}
        elif isinstance(sample, Image.Image):
            sample = {"image": sample}
        elif isinstance(sample, list):
            return self._chat(sample, prompt)
        if "message" in sample:
            return self._chat(sample["message"], prompt)
        sample = dict(sample)
        if "conversations" in sample or "media" in sample:
            if prompt and "conversations" in sample:
                turns = [dict(turn) for turn in sample["conversations"]]
                turn = next(t for t in turns if t["from"] == "human")
                if isinstance(turn["value"], str):
                    turn["value"] = prompt + turn["value"]
                else:
                    turn["value"] = [{"type":"text","text":prompt}, *turn["value"]]
                sample["conversations"] = turns
            elif prompt:
                sample["instruction"] = prompt + sample.get("instruction", "")
            return self.processor.prepare(sample, media_root=media_root)
        if prompt:
            sample["instruction"] = prompt + sample.get("instruction", "")
        return self.processor(**sample)

    def preprocess(self, inputs, prompt=None, media_root=None, **kwargs):
        if kwargs.get("processing_kwargs"):
            raise ValueError("Set Omni preprocessing options with processor_kwargs at load time.")
        rows = [self._prepare(sample, prompt, media_root) for sample in inputs]
        if len(rows) > 1 and getattr(self.config, "wemm_embedding_stage3_fp8", None):
            return {"length_groups": [([i], self._batch([row])) for i, row in enumerate(rows)]}
        if self.config.architectures == ["WeMMEmbeddingOmniMoeModel"] and len(rows) > 1:
            groups = {}
            for index, row in enumerate(rows):
                has_media = any(k in row for k in ("pixel_values", "pixel_values_videos", "audio_feature"))
                group = (row["input_ids"].size(-1), index if has_media else None)
                groups.setdefault(group, []).append(index)
            if len(groups) > 1:
                return {"length_groups": [(indices, self._batch([rows[i] for i in indices]))
                                          for indices in groups.values()]}
        return self._batch(rows)

    def forward(self, features, **kwargs):
        if "length_groups" not in features:
            return super().forward(features, **kwargs)
        # Use the single-input media path to preserve BF16 MoE routing.
        outputs = {}
        for indices, batch in features["length_groups"]:
            result = super().forward(batch, **kwargs)[self.module_output_name]
            outputs.update(zip(indices, result))
        return {self.module_output_name: torch.stack([outputs[i] for i in range(len(outputs))])}

    def _batch(self, rows):
        width = max(row["input_ids"].shape[-1] for row in rows)
        batch = {}
        for key, axis, pad in (("input_ids", 0, self.tokenizer.pad_token_id),
                               ("attention_mask", 0, 0), ("position_ids", 1, 0)):
            batch[key] = torch.cat([F.pad(row[key], (0, width-row[key].shape[-1]), value=pad)
                                    for row in rows], dim=axis)
        for key in self.processor.model_input_names:
            if key not in batch:
                parts = [row[key] for row in rows if key in row]
                if parts:
                    batch[key] = torch.cat(parts, dim=0)
        return batch
