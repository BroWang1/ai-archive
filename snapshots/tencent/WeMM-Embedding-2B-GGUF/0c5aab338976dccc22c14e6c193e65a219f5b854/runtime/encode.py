"""Encode text, images and videos using the original WeMM processor and GGUF."""

import argparse
import json
from pathlib import Path
import select
import struct
import subprocess
import tempfile

import numpy as np
import torch
from torch.nn import functional as F


def processor_for(path):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(path, local_files_only=True)


def prepare(processor, messages):
    from qwen_vl_utils import process_vision_info

    for message in messages:
        content = message["content"]
        if not isinstance(content, str) and any(
            item["type"] not in {"text", "image", "video"} for item in content
        ):
            raise ValueError("Supported content types are text, image and video")
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    images, videos, kwargs = process_vision_info(
        messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True,
    )
    frames, metadata = map(list, zip(*videos)) if videos else (None, None)
    return processor(text=prompt, images=images, videos=frames, video_metadata=metadata,
                     return_tensors="pt", **kwargs)


def messages_for(text=None, image=None, video=None):
    content = [{"type": kind, kind: value} for kind, value in (
        ("image", image), ("video", video), ("text", text),
    ) if value]
    if not content:
        raise ValueError("Supply at least one text, image or video")
    return [{"role": "user", "content": content}]


def normalize(hidden, dimension=None):
    full = F.normalize(hidden.to(torch.bfloat16), dim=-1)
    return full if dimension in (None, full.shape[-1]) else F.normalize(full[..., :dimension], dim=-1)


class Frontend:
    def __init__(self, bundle, language, device):
        from gguf import GGUFReader
        from safetensors import safe_open
        from transformers import Qwen3_5Config
        from transformers.initialization import no_init_weights
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5VisionModel

        self.config = config = Qwen3_5Config.from_pretrained(bundle)
        self.device = device
        reader = GGUFReader(language)
        self.embedding_id = reader.fields["wemm.embedding_token_id"].contents()
        table = next(tensor for tensor in reader.tensors if tensor.name == "token_embd.weight")
        shape = (config.text_config.vocab_size, config.text_config.hidden_size)
        if table.tensor_type.name != "BF16" or tuple(reversed(table.shape)) != shape:
            raise ValueError("Invalid WeMM token table")
        tokens = np.memmap(language, dtype="<u2", mode="c", offset=table.data_offset, shape=shape)
        self.tokens = torch.from_numpy(tokens).view(torch.bfloat16)

        # Position IDs are computed by the same HF model class without allocating text weights.
        with torch.device("meta"):
            self.rope = Qwen3_5Model(config)
        with no_init_weights():
            self.visual = Qwen3_5VisionModel._from_config(
                config.vision_config, dtype=torch.bfloat16, attn_implementation="sdpa",
            )
        with safe_open(bundle / "vision.safetensors", framework="pt", device="cpu") as weights:
            self.visual.load_state_dict({
                name.removeprefix("model.visual."): weights.get_tensor(name)
                for name in weights.keys()
            }, strict=True, assign=True)
        self.visual.eval().to(device)

    @torch.inference_mode()
    def prepare(self, batch):
        ids = batch["input_ids"]
        if tuple(ids.shape[:1]) != (1,) or not bool(batch["attention_mask"].all()):
            raise ValueError("Expected a single unpadded input")
        if ids[0, -1].item() != self.embedding_id:
            raise ValueError("Last token must be <embedding>")
        rows = F.embedding(ids[0], self.tokens)
        if "image_grid_thw" in batch or "video_grid_thw" in batch:
            modes = (ids == self.config.image_token_id).int()
            modes[ids == self.config.video_token_id] = 2
            positions, _ = self.rope.get_rope_index(
                ids, mm_token_type_ids=modes, image_grid_thw=batch.get("image_grid_thw"),
                video_grid_thw=batch.get("video_grid_thw"), attention_mask=batch["attention_mask"],
            )
            positions = positions[:, 0]
        else:
            positions = torch.arange(ids.shape[-1]).expand(3, -1)
        for pixel_key, grid_key, token in (
            ("pixel_values", "image_grid_thw", self.config.image_token_id),
            ("pixel_values_videos", "video_grid_thw", self.config.video_token_id),
        ):
            if pixel_key in batch:
                features = self.visual(
                    batch[pixel_key].to(self.device, dtype=torch.bfloat16),
                    grid_thw=batch[grid_key].to(self.device),
                    return_dict=True,
                ).pooler_output
                mask = ids[0] == token
                if features.shape != rows[mask].shape:
                    raise ValueError(f"Placeholder count differs from {grid_key} features")
                rows[mask] = features.cpu()
        return rows, positions


class Worker:
    def __init__(self, runner, language, threads, context, batch, gpu_layers, timeout=1800):
        self.context = context
        self.timeout = timeout
        self.log = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(
                [str(Path(runner).resolve()), str(language), str(gpu_layers), str(threads),
                 str(context), str(min(batch, context))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
            )
            self.expect("READY")
        except BaseException:
            self.close()
            raise

    def expect(self, expected):
        if not select.select([self.proc.stdout], [], [], self.timeout)[0]:
            self.proc.kill()
            raise TimeoutError(f"llama.cpp did not return {expected}")
        if self.proc.stdout.readline().strip() != expected:
            self.log.seek(max(0, self.log.seek(0, 2) - 4096))
            raise RuntimeError(self.log.read().decode(errors="replace"))

    def run(self, rows, positions):
        if rows.shape[0] > self.context:
            raise ValueError(f"Request has {rows.shape[0]} tokens with context {self.context}")
        lanes = torch.cat((positions, torch.zeros_like(positions[:1])))
        with tempfile.TemporaryDirectory(prefix="wemm-embedding-") as work:
            path = Path(work)
            with (path / "input.bin").open("xb") as stream:
                stream.write(struct.pack("<8s2i", b"WEMMEMB1", *rows.shape))
                stream.write(rows.float().numpy().astype("<f4", copy=False).tobytes())
                stream.write(lanes.numpy().astype("<i4", copy=False).tobytes())
            self.proc.stdin.write(work + "\n")
            self.proc.stdin.flush()
            self.expect("OK")
            hidden = np.fromfile(path / "last.f32", dtype="<f4")
            if len(hidden) != rows.shape[-1] or not np.isfinite(hidden).all():
                raise ValueError("Invalid llama.cpp result")
            return torch.from_numpy(hidden)

    def close(self):
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                proc.stdin.close()
                proc.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
            finally:
                proc.stdout.close()
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--format", choices=("Q4_K_M", "Q6_K", "Q8_0"), default="Q6_K")
    parser.add_argument("--text")
    parser.add_argument("--image")
    parser.add_argument("--video")
    parser.add_argument("--dim", type=int)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    bundle = args.model.resolve()
    if args.dim is not None:
        dimensions = json.loads((bundle / "config.json").read_text())["matryoshka_dimensions"]
        if args.dim not in dimensions:
            parser.error(f"Supported embedding dimensions are {dimensions}")
    language = bundle / f"language-{args.format}.gguf"
    batch = prepare(processor_for(bundle), messages_for(args.text, args.image, args.video))
    rows, positions = Frontend(bundle, language, args.device).prepare(batch)
    with Worker(args.runner, language, args.threads, args.context, args.batch, args.gpu_layers) as worker:
        result = normalize(worker.run(rows, positions), args.dim)
    print(json.dumps({"dimension": result.numel(), "tokens": rows.shape[0],
                      "embedding": result.float().tolist()}))


if __name__ == "__main__":
    main()
